"""Full-model data parallelism over the six registered PT microbatches."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import copy

import torch
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors

from src.dataset.ua3m_paperfuse import pt_batch
from src.training.ua3m_paperfuse import window_objective


class ReplicatedPT:
    def __init__(self, model, *, serial=False):
        # Keep the original four logical replicas and reduction order when
        # only one card is available. Run one replica at a time on cuda:0.
        self.devices = tuple(torch.device('cuda', 0 if serial else index) for index in range(4))
        self.models = [model] + [copy.deepcopy(model).to(device) for device in self.devices[1:]]
        model.to(self.devices[0])
        self.parameters = [list(replica.parameters()) for replica in self.models]
        self.pool = None if serial else ThreadPoolExecutor(max_workers=4)
        self.last_assignment = []

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=True)

    @torch.no_grad()
    def broadcast(self):
        weights = _flatten_dense_tensors(self.parameters[0])
        for parameters, device in zip(self.parameters[1:], self.devices[1:], strict=True):
            local = weights.to(device, non_blocking=True)
            torch._foreach_copy_(parameters, _unflatten_dense_tensors(local, parameters))

    def local_micros(self, rank, assignment, micros, update, weights, totals):
        replica, device = self.models[rank], self.devices[rank]
        parameters = self.parameters[rank]
        values = []
        with torch.cuda.device(device):
            local_totals = {key: value.to(device) for key, value in totals.items()}
            for index in assignment:
                replica.zero_grad(set_to_none=True)
                replica.completed_updates = update
                replica.counters = [6*update + index]*3
                graph, labels = micros[index]
                graph = graph.to(device, non_blocking=True)
                labels = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in labels.items()}
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    result = replica.pretrain_result(pt_batch(graph, labels), labels)
                with torch.autocast('cuda', enabled=False):
                    loss = window_objective(result, weights, local_totals)
                if not torch.isfinite(loss):
                    raise FloatingPointError('nonfinite data-parallel PT objective')
                loss.backward()
                if replica.counters != [6*update + index + 1]*3:
                    raise ValueError('replica modal RNG counters')
                used = [i for i, p in enumerate(parameters) if p.grad is not None]
                gradient = _flatten_dense_tensors([parameters[i].grad for i in used])
                sums = {k: float(v.detach()) for k, v in result['sums'].items()}
                values.append((index, used, gradient, float(loss.detach()), sums, dict(getattr(replica, 'diag', {}))))
        return values

    def backward(self, micros, update, weights, totals):
        model = self.models[0]
        if len(micros) != 6 or model.counters != [6*update]*3:
            raise ValueError('data-parallel PT window start')
        self.broadcast()
        self.last_assignment = [[j for j in range(6) if (6*update+j) % 4 == rank] for rank in range(4)]
        if self.pool is None:
            groups = [self.local_micros(rank, indices, micros, update, weights, totals)
                      for rank, indices in enumerate(self.last_assignment)]
        else:
            futures = [self.pool.submit(self.local_micros, rank, indices, micros, update, weights, totals)
                       for rank, indices in enumerate(self.last_assignment)]
            groups = [future.result() for future in futures]
        records = sorted((entry for group in groups for entry in group), key=lambda entry: entry[0])
        if [entry[0] for entry in records] != list(range(6)):
            raise ValueError('PT global microbatch membership')
        parameters = self.parameters[0]
        model.zero_grad(set_to_none=True)
        losses, diagnostics = [], Counter()
        sums = {k: torch.zeros((), device=self.devices[0]) for k in weights}
        # Preserve the single-card order of FP32 gradient additions, including
        # parameters that receive no contribution from a particular microbatch.
        with torch.no_grad():
            for _, used, flat, loss, local_sums, diag in records:
                local = flat.to(self.devices[0], non_blocking=True)
                targets = [parameters[i] for i in used]
                existing, additions = [], []
                for parameter, gradient in zip(targets, _unflatten_dense_tensors(local, targets), strict=True):
                    if parameter.grad is None:
                        parameter.grad = gradient
                    else:
                        existing.append(parameter.grad)
                        additions.append(gradient)
                if existing:
                    torch._foreach_add_(existing, additions)
                losses.append(loss)
                diagnostics.update(diag)
                for key in sums:
                    sums[key] += local_sums[key]
        model.counters = [6*(update + 1)]*3
        return losses, diagnostics, sums
