"""Run one freshly initialized, four-replica ADD256 10K PT trajectory."""

import argparse
from functools import partial
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import signal
import struct
import time
import traceback

import numpy as np
import torch
from torch._utils import _flatten_dense_tensors

from scripts.opt_pt_replicas import ReplicatedPT
from scripts.pretrain_ua3d_base_scratch3_r1 import checkpoint, write
from src.dataset import ua3d_base_scratch3_r1 as data
from src.modules import ua3d_base_scratch3_r1 as base
from src.modules.add_response_pt import (
    ACCUMULATION, ARM, DENSE_FIRST, DENSE_LAST, MICRO, MICROBATCHES, POOL_SIZE, PRESENTATIONS, ROOTS,
    SCHEMA, SEED_POLICY, TRACE_STEPS, UPDATES, SeededADD256Stream, flat_digest, fresh_model, json_digest,
    seed_fields, tensor_digest, validate_ft_state,
)
from src.training.glt_dual_runtime import require_tmux
from src.training.ua2d_p10k_nofp_align import pt_learning_rate


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'results/ua3d_optimization_20261124/shared_pt/r1/pt_templates'
SOURCE_PLAN = 'UA3D-OPT-26-20261124'
PLAN = 'ADD256-RESPONSE-P5'
DEVICES = [0, 1, 2, 3]
LOADER_WORKERS = 4
PACK_ROWS = struct.Struct(f'<{MICRO}q').pack
THROUGHPUT_WINDOWS = ((1, TRACE_STEPS), (TRACE_STEPS + 1, TRACE_STEPS + 100), (UPDATES - 99, UPDATES))


def digest_path(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_line(stream, record):
    stream.write(json.dumps(record, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n')


class TracedReplicas(ReplicatedPT):
    """Attach evidence to the existing sharding, forward and reduction path."""

    def __init__(self, model):
        super().__init__(model)
        self.names = [name for name, _ in model.named_parameters()]
        self.records = [None] * len(self.devices)
        for replica in self.models:
            lookup = dict(replica.named_modules())
            for name in [f'{branch}.layers.{index}' for branch in ('o8', 'encoder3d') for index in range(6)]:
                lookup[name].register_forward_hook(partial(replica.record_layer, name))

    def local_micros(self, rank, assignment, micros, update, weights, totals):
        if update >= TRACE_STEPS:
            return super().local_micros(rank, assignment, micros, update, weights, totals)
        replica = self.models[rank]
        dense = DENSE_FIRST <= update + 1 <= DENSE_LAST
        parameters = self.parameters[rank]
        replica.trace = {}
        try:
            values = super().local_micros(rank, assignment, micros, update, weights, totals)
            records = []
            for index, used, gradient, loss, sums, _ in values:
                micro = ACCUMULATION * update + index
                forward = replica.trace[micro]
                if (set(forward['rng']) != {'2d', '3d', 'fp'} or set(forward['branches']) !=
                        {'atoms', 'bonds', '2d', '3d', 'fp'} or (dense and len(forward['layers']) != 12)):
                    raise ValueError('ADD256 trace branch inventory')
                names = [self.names[i] for i in used]
                records.append(dict(micro_index=micro, rank=rank, loss=loss, loss_sums=sums,
                                    gradient=flat_digest(gradient, names, [parameters[i] for i in used], dense=dense),
                                    **forward))
            self.records[rank] = records
            return values
        finally:
            replica.trace = None

    def traced_micros(self, update):
        entries = sorted((item for group in self.records for item in group), key=lambda item: item['micro_index'])
        start = update * ACCUMULATION
        if [item['micro_index'] for item in entries] != list(range(start, start + ACCUMULATION)):
            raise ValueError('ADD256 per-micro trace inventory')
        return entries


def parameters_digest(model, *, gradients=False, dense=False):
    values = {name: p.grad if gradients else p.detach() for name, p in model.named_parameters()}
    values = {name: value for name, value in values.items() if value is not None}
    tensors = list(values.values())
    return flat_digest(_flatten_dense_tensors(tensors), list(values), tensors, dense=dense)


def state_digest(state):
    return json_digest({name: tensor_digest(value) for name, value in state.items()})


def ready_cache():
    meta = json.loads((CACHE / 'metadata.json').read_text())
    if (meta.get('plan'), meta.get('status'), meta.get('records'), meta.get('geometry_available'),
            meta.get('geometry_missing'), meta.get('new_coordinates')) != (
            'UA3D-OPT-12-20261124', 'COMPLETE', POOL_SIZE, POOL_SIZE, 0, 0):
        raise ValueError('ADD256 item-26 cache identity')
    return {name: digest_path(CACHE / name) for name in ('metadata.json', 'keys.npy', 'source_rows.npy')}


def initial_package(model, fusion, seed, step):
    return dict(plan=PLAN, source_plan=SOURCE_PLAN, schema=SCHEMA, arm=ARM, step=step, seed=seed,
                seed_policy=SEED_POLICY, seed_fields=seed_fields(seed), stream=model.stream_state(),
                state_dict=base.clone_tree(model.state_dict()), ft_fusion_state=fusion, fp_prediction=False)


def seal_endpoint(folder, model, fusion, seed, optimizer, loader):
    endpoint = folder / 'step10000.pt'
    pending = folder / 'step10000.pending.pt'
    package = initial_package(model, fusion, seed, UPDATES)
    package.update(optimizer=base.clone_tree(optimizer.state_dict()), loader_rng=loader.generator.get_state().clone())
    package['model_sha256'] = state_digest(package['state_dict'])
    package['fusion_sha256'] = state_digest(package['ft_fusion_state'])
    checkpoint(pending, package)
    check = torch.load(pending, map_location='cpu', weights_only=True, mmap=True)
    if ((check['schema'], check['arm'], check['seed'], check['step'], check['seed_fields'], check['stream']) !=
            (SCHEMA, ARM, seed, UPDATES, seed_fields(seed), model.stream_state())
            or state_digest(check['state_dict']) != package['model_sha256']
            or state_digest(check['ft_fusion_state']) != package['fusion_sha256']):
        raise ValueError('ADD256 endpoint readback identity')
    validate_ft_state(check)
    endpoint_sha256 = digest_path(pending)
    pending.rename(endpoint)
    return dict(path=str(endpoint), sha256=endpoint_sha256, model_sha256=package['model_sha256'],
                fusion_sha256=package['fusion_sha256'], ft_schema_verified=True)


def fit(folder, model, fusion, seed, policy, state, prepared):
    from scripts.opt_io_guard import PretrainingIO

    seeds = seed_fields(seed)
    step0 = initial_package(model, fusion, seed, 0)
    step0['model_sha256'] = state_digest(step0['state_dict'])
    step0['fusion_sha256'] = state_digest(step0['ft_fusion_state'])
    checkpoint(folder / 'step0.pt', step0)
    initialization = dict(model_sha256=step0['model_sha256'], fusion_sha256=step0['fusion_sha256'],
                          historical_tensor_reads=0)
    del step0
    write(folder / 'config.json', dict(plan=PLAN, source_plan=SOURCE_PLAN, schema=SCHEMA, arm=ARM, seed=seed,
          seed_policy=SEED_POLICY, seed_fields=seeds, initialization=initialization,
          cache=str(CACHE), cache_sha256=ready_cache(), policy=policy, pt=base.PT,
          total_updates=UPDATES, batch=MICRO * ACCUMULATION, micro=MICRO, accumulation=ACCUMULATION,
          loader_workers=LOADER_WORKERS, loader_prefetch=1, precision='BF16 forward, FP32 loss and optimizer',
          pt_execution='four_device_replicas', logical_replicas=4, trace_steps=TRACE_STEPS,
          dense_trace=[DENSE_FIRST, DENSE_LAST], reduction='ascending global microbatch index',
          partition='global microbatch index modulo four'))
    replicas = TracedReplicas(model)
    try:
        random.seed(seeds['runtime'])
        np.random.seed(seeds['runtime'])
        torch.manual_seed(seeds['runtime'])
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0., betas=(.9, .999), eps=1e-8)
        dataset = SeededADD256Stream(CACHE, prepared, seed)
        loader = torch.utils.data.DataLoader(dataset, batch_size=None, num_workers=LOADER_WORKERS,
                 prefetch_factor=1, multiprocessing_context='spawn', worker_init_fn=data.pt_initializer,
                 collate_fn=data.pt_collate, pin_memory=True, generator=torch.Generator().manual_seed(seeds['loader']))
        iterator = iter(loader)
        try:
            train_windows(folder, model, optimizer, iterator, replicas, PretrainingIO(folder), state, prepared)
        finally:
            del iterator
        if ((state['attempted_updates'], state['completed_updates'], state['microbatches'], state['presentations'],
             prepared.value, model.stream_state()['counters']) !=
                (UPDATES, UPDATES, MICROBATCHES, PRESENTATIONS, PRESENTATIONS, [MICROBATCHES] * 3)):
            raise ValueError('ADD256 terminal budget or modal counter mismatch')
        state['endpoint'] = seal_endpoint(folder, model, fusion, seed, optimizer, loader)
        state['initialization'] = initialization
    finally:
        replicas.close()


def train_windows(folder, model, optimizer, iterator, replicas, io_guard, state, prepared):
    order_digest = hashlib.sha256()
    throughput = []
    window_starts = {}
    with ((folder / 'history.jsonl').open('x', buffering=1) as history,
          (folder / 'trace.jsonl').open('x', buffering=1) as traces,
          (folder / 'trace_inputs.jsonl').open('x', buffering=1) as inputs):
        for update in range(UPDATES):
            tick = time.monotonic()
            step = update + 1
            traced = step <= TRACE_STEPS
            dense = DENSE_FIRST <= step <= DENSE_LAST
            for first, _ in THROUGHPUT_WINDOWS:
                if step == first:
                    window_starts[first] = tick
            state['attempted_updates'] += 1
            write(folder / 'consumption.json', state)
            model.completed_updates = update
            weights = model.weights()
            totals = {name: torch.zeros(()) for name in weights}
            micros, targets, trace_ids = [], [], []
            for j in range(ACCUMULATION):
                index = ACCUMULATION * update + j
                io_guard.wait_for_read(index, prepared)
                packet = next(iterator)
                trace = packet.trace
                if (trace['micro_index'] != index or trace['start_position'] != MICRO * index or
                        len(trace['logical_slots']) != MICRO or len(trace['source_rows']) != MICRO):
                    raise ValueError('ADD256 PT stream order or microbatch size')
                state['microbatches'] += 1
                state['presentations'] += MICRO
                order_digest.update(PACK_ROWS(*trace['logical_slots']))
                order_digest.update(PACK_ROWS(*trace['source_rows']))
                batch = data.raw.pt_batch(packet.data, packet.labels)
                counts = model.target_counts(batch, packet.labels)
                if set(counts) != set(totals):
                    raise ValueError('ADD256 PT target inventory')
                for name, value in counts.items():
                    totals[name] += value
                if traced:
                    if len(trace['sample_keys']) != MICRO or (dense and len(trace['dense_samples']) != MICRO):
                        raise ValueError('ADD256 ordered trace input inventory')
                    write_line(inputs, trace)
                    trace_ids.append(json_digest(trace))
                    targets.append({name: int(value) for name, value in counts.items()})
                micros.append((packet.data, packet.labels))
            totals = {name: value.to('cuda:0', non_blocking=True) for name, value in totals.items()}
            lr = pt_learning_rate(update)
            for group in optimizer.param_groups:
                group['lr'] = lr
            optimizer.zero_grad(set_to_none=True)
            before = parameters_digest(model, dense=dense) if traced else None
            losses, diagnostics, sums = replicas.backward(micros, update, weights, totals)
            reduction = [[ACCUMULATION * update + index for index in indices] for indices in replicas.last_assignment]
            state['micro_indices_by_gpu'] = reduction
            reduced = parameters_digest(model, gradients=True, dense=dense) if traced else None
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            clipped = parameters_digest(model, gradients=True, dense=True) if dense else None
            optimizer.step()
            model.completed_updates = step
            state.update(completed_updates=step, prepared_presentations=prepared.value)
            if step == 1 or step % 100 == 0:
                state['gpu_peak_bytes_by_device'] = {str(index): torch.cuda.max_memory_allocated(index)
                                                     for index in DEVICES}
            write(folder / 'consumption.json', state)
            if traced:
                entries = replicas.traced_micros(update)
                for entry, input_sha256, count in zip(entries, trace_ids, targets, strict=True):
                    entry.update(input_sha256=input_sha256, target_counts=count)
                write_line(traces, dict(step=step, dense=dense, micro_indices_by_gpu=reduction,
                           reduction_order=[entry['micro_index'] for entry in entries], micros=entries,
                           counts={name: int(value) for name, value in totals.items()},
                           reduced_loss_sums={name: float(value) for name, value in sums.items()},
                           parameters_before=before, gradients_reduced=reduced, gradients_clipped=clipped,
                           parameters_after=parameters_digest(model, dense=dense)))
            write_line(history, dict(step=step, lr=lr, objective=sum(losses), grad_norm=float(norm),
                       diagnostics=dict(diagnostics), stream=model.stream_state(), seconds=time.monotonic() - tick))
            for first, last in THROUGHPUT_WINDOWS:
                if step == last:
                    seconds = time.monotonic() - window_starts[first]
                    updates = last - first + 1
                    throughput.append(dict(first_step=first, last_step=last, seconds=seconds,
                                           updates_per_second=updates / seconds,
                                           presentations_per_second=updates * MICRO * ACCUMULATION / seconds))
                    write(folder / 'throughput.json', throughput)
    state.update(source_order_sha256=order_digest.hexdigest(), throughput=throughput,
                 trace_updates=TRACE_STEPS, trace_microbatches=TRACE_STEPS * ACCUMULATION)


class InterruptedPT(Exception):
    pass


def interrupt(signum, _):
    raise InterruptedPT(signum)


def run(folder, seed):
    from scripts.periodic_opt_device import DATA_PARALLEL, initialize

    seed_fields(seed)
    require_tmux()
    if not DATA_PARALLEL:
        raise ValueError('ADD256 PT requires UNI_OPT_DATA_PARALLEL=1 and physical GPUs 0,1,2,3')
    folder = folder.resolve()
    if folder.is_relative_to((ROOT / 'data').resolve()):
        raise ValueError('ADD256 PT output overlaps the read-only data tree')
    folder.mkdir(parents=True, exist_ok=False)
    state = dict(status='RUNNING', plan=PLAN, schema=SCHEMA, arm=ARM, seed=seed, pid=os.getpid(),
                 attempted_updates=0, completed_updates=0, presentations=0, microbatches=0,
                 prepared_presentations=0, started=time.time())
    prepared = mp.get_context('spawn').Value('q', 0)
    write(folder / 'consumption.json', state)
    previous = signal.signal(signal.SIGTERM, interrupt)
    try:
        policy = initialize()
        if policy['physical_gpus'] != DEVICES or policy['parallelism'] != 'data_parallel':
            raise ValueError('ADD256 physical-to-logical mapping mismatch')
        state.update(physical_gpus=policy['physical_gpus'], gpu_uuids=policy['gpu_uuids'],
                     module_devices=policy['module_devices'])
        write(folder / 'consumption.json', state)
        model, fusion = fresh_model(seed)
        fit(folder, model, fusion, seed, policy, state, prepared)
        state['status'] = 'COMPLETE'
    except InterruptedPT as exc:
        state.update(status='INTERRUPTED', signal=exc.args[0])
        raise SystemExit(128 + exc.args[0]) from exc
    except BaseException:
        state.update(status='FAILED', error=traceback.format_exc())
        raise
    finally:
        signal.signal(signal.SIGTERM, previous)
        state.update(ended=time.time(), prepared_presentations=prepared.value)
        write(folder / 'consumption.json', state)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--seed', required=True, type=int, choices=ROOTS)
    args = parser.parse_args()
    run(args.out, args.seed)
