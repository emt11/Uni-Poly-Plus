"""CPU train-role interface checks and descriptive post-freeze attention."""
from collections import Counter
import sys

import torch

from scripts import base_modal_features as modal
from scripts.native_path_fold import config as source_config
from scripts.native_path_model import initialize as source_initialize
from scripts.path_degree_model import PathDegreeFuse, initialize
from scripts.run_ua3d_base_ptmid_r1 import read, write
from src.dataset.ua3d_base_scratch3_r1 import Data
from src.dataset.ua3m_paperfuse import collate
from src.modules import ua3d_base_ptmid_r1 as mid

OUT = modal.ROOT / 'results/ua3d_path_degree_20261124/r1'
ARMS = ('C', 'CONST', 'DEGREE')


def train_batch():
    ds = Data('egb', 0, False, modal.ROOT / modal.INPUTS['source_downstream'],
              modal.ROOT / modal.INPUTS['source_split'], OUT / 'inputs')
    try:
        present = [p for p in ds.train if ds.cache.mapping['egb'][ds.indices[p]]['available']]
        absent = [p for p in ds.train if not ds.cache.mapping['egb'][ds.indices[p]]['available']]
        chosen = present[:4] + absent[:1]
        assert len(chosen) == 5
        return collate([ds[p] for p in chosen]), [ds.indices[p] for p in chosen]
    finally:
        ds.close()


def interface():
    batch, rows = train_batch()
    cfg = source_config('C', 'egb', 0)
    pt, head = [torch.load(cfg[k], map_location='cpu', mmap=True, weights_only=False) for k in ('pt', 'head')]
    reference = source_initialize(pt, head, 'egb', 0, 'C').eval()
    with torch.no_grad():
        expected = reference.predict(batch)[0].clone()
    count = sum(p.numel() for p in reference.parameters())
    del reference
    cases = {}
    for arm, extra in zip(ARMS, (0, 48, 96)):
        model = initialize(pt, head, 'egb', 0, arm)
        params = sum(p.numel() for p in model.parameters())
        assert params - count == extra
        for stage in ('head', 'joint'):
            opt, _ = mid.base.optimizer_ft(model, stage)
            model.train()
            assert model.o8.training == (stage == 'joint')
            native_ids = {id(p) for group in opt.param_groups if group['name'] == 'native' for p in group['params']}
            for p in model.o8.parameters():
                assert p.requires_grad == (stage == 'joint') and (id(p) in native_ids) == (stage == 'joint')
        model.eval()
        pred, weights, z = model.predict(batch)
        assert torch.equal(pred, expected) and (weights[-1, 1] == 0) and not z[1][-1].count_nonzero()
        pred.sum().backward()
        grads = {}
        for name in ('extra_bias.weight', 'long_offset', 'degree_slope'):
            p = dict(model.o8.named_parameters()).get(name)
            if p is not None:
                assert p.grad is not None and p.grad.isfinite().all() and p.grad.count_nonzero() > 0
                grads[name] = int(p.grad.count_nonzero())
        cases[arm] = dict(parameters=params, nonzero_gradients=grads)
    write(OUT/'interface.json', dict(status='PASS', passed=True, task='egb', fold=0, rows=rows, role='train',
                                     missing_3d=1, exact_C_initial_predictions=True, cases=cases))


@torch.no_grad()
def verify_nonzero_bias():
    batch, rows = train_batch()
    cfg = source_config('C', 'egb', 0)
    pt, head = [torch.load(cfg[k], map_location='cpu', mmap=True, weights_only=False) for k in ('pt', 'head')]

    def biases(model):
        captured = []
        handles = [layer.register_forward_pre_hook(lambda module, args: captured.append(args[3].clone()))
                   for layer in model.o8.layers]
        try:
            model.eval().predict(batch)
        finally:
            for handle in handles:
                handle.remove()
        return captured

    base = biases(source_initialize(pt, head, 'egb', 0, 'C'))
    model = initialize(pt, head, 'egb', 0, 'DEGREE')
    offset = torch.arange(48).reshape(6, 8) / 13
    slope = torch.arange(48).reshape(6, 8).flip([1]) / 11 - 2
    model.o8.long_offset.copy_(offset)
    model.o8.degree_slope.copy_(slope)
    observed = biases(model)
    short = batch.two_d.lga_edge_index[1].tolist()
    long = batch.two_d.native_path_extra[0][1].tolist()
    short_counts, long_counts = Counter(short), Counter(long)
    import math
    u = torch.tensor([math.log((1 + long_counts[t]) / (1 + short_counts[t])) for t in long])
    assert u.unique().numel() > 1
    maximum = 0.
    for layer, (original, actual) in enumerate(zip(base, observed)):
        assert torch.equal(original[:len(short)], actual[:len(short)])
        expected = original[len(short):] + (offset[layer] + slope[layer] * u[:, None])
        torch.testing.assert_close(actual[len(short):], expected, atol=2e-6, rtol=0)
        maximum = max(maximum, (actual[len(short):] - expected).abs().max().item())
    assert len(observed) == len(base) == 6
    write(OUT/'nonzero_bias.json',dict(passed=True, rows=rows, short=len(short), long=len(long),
                                       layers=len(observed), maximum_absolute_difference=maximum))


@torch.no_grad()
def attention_after_freeze():
    batch, rows = train_batch()
    frozen = read(OUT/'frozen.json')['units']
    result = {}
    for arm in ARMS:
        key = f'{arm}/egb/0'
        pack = torch.load(frozen[key]['best'], map_location='cpu', mmap=True, weights_only=False)
        model = PathDegreeFuse(arm)
        mid.native.strict_module_state(model, pack['state_dict'])
        model.eval()
        layers = []

        def capture(module, args):
            graph = batch.two_d
            short_count = graph.lga_edge_index.size(1)
            dst = graph.native_path_extra[0][1]
            degree = torch.bincount(dst, minlength=len(graph.mips_x))
            mass = args[0].new_zeros((len(degree), 8)).index_add_(0, dst, args[0][short_count:])
            grouped = {}
            for label, mask in [('0-4', degree <= 4), ('5-8', (degree >= 5) & (degree <= 8)), ('9+', degree >= 9)]:
                grouped[label] = dict(atoms=int(mask.sum()), mean_by_head=mass[mask].mean(0).tolist() if mask.any() else None)
            layers.append(grouped)

        handles = [layer.attention.dropout.register_forward_pre_hook(capture) for layer in model.o8.layers]
        try:
            model.predict(batch)
        finally:
            for handle in handles:
                handle.remove()
        assert len(layers) == 6
        result[arm] = layers
    write(OUT/'attention.json', dict(role='train', task='egb', fold=0, rows=rows, long_attention=result))


if __name__ == '__main__':
    torch.set_num_threads(1)
    if sys.argv[1:] == ['nonzero']:
        verify_nonzero_bias()
    else:
        interface()
