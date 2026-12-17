"""CPU checks for seeded item-26 ADD256 sources and FT state compatibility."""

from threading import Lock
from types import SimpleNamespace

import pytest
import torch

from scripts.add_response_pt import CACHE, initial_package
from scripts.opt_compact import CompactPT
from scripts.opt_path_pretrain import INITIAL
from scripts.opt_pt_data import PretrainingStream
from src.dataset.ua2d_galformer_pretrain import corruption
from src.dataset.ua2d_p10k_nofp_align import split_sample_generators
from src.modules import ua3d_base_scratch3_r1 as base
from src.modules.add_response_pt import (
    ACCUMULATION, MICRO, MICROBATCHES, ROOTS, SeededADD256Stream, dropout_seeds, fresh_model,
    seed_fields, tensor_digest, validate_ft_state,
)
from src.training import seed_policy
from src.training.glt_dual_runtime import OrderedSampleStream


def equal_tensors(left, right):
    assert set(left) == set(right)
    for name, tensor in left.items():
        if torch.is_tensor(tensor):
            assert torch.equal(tensor, right[name]), name
        else:
            assert tensor == right[name], name


def test_seed42_matches_historical_init(monkeypatch):
    monkeypatch.delenv(seed_policy.ENV, raising=False)
    if not INITIAL.is_file():
        pytest.skip('item-26 historical BASE step-zero archive is unavailable')
    original = torch.load(INITIAL, map_location='cpu', weights_only=False, mmap=True)
    expected = CompactPT(original, 'ADD256')
    model, fusion = fresh_model(42)
    equal_tensors(expected.state_dict(), model.state_dict())
    equal_tensors(original['ft_fusion_state'], fusion)


def test_repeat_init_cross_seed_and_ft_schema():
    model, fusion = fresh_model(42)
    initial_rng = torch.get_rng_state().clone()
    repeat, repeat_fusion = fresh_model(42)
    assert torch.equal(torch.get_rng_state(), initial_rng)
    equal_tensors(repeat.state_dict(), model.state_dict())
    equal_tensors(repeat_fusion, fusion)
    del repeat
    representatives = ('o8.layers.0.attention.qkv.weight', 'encoder3d.layers.0.attention.qkv.weight',
                       'A2.weight', 'fp_encoder.0.weight', 'Q2.0.weight', 'atom_head.2.weight', 'line_head.2.weight')
    distinct = {name: {tensor_digest(model.state_dict()[name])['sha256']} for name in representatives}
    for seed in ROOTS[1:]:
        other, other_fusion = fresh_model(seed)
        other_state = other.state_dict()
        for name in representatives:
            distinct[name].add(tensor_digest(other_state[name])['sha256'])
        equal_tensors(fusion, other_fusion)
        del other, other_state
    assert all(len(hashes) == len(ROOTS) for hashes in distinct.values())
    validate_ft_state(initial_package(model, fusion, 42, 0))


def test_order_mask_augmentation_and_dropout_are_position_keyed():
    position = 124 * ACCUMULATION * MICRO + 7
    historical = OrderedSampleStream(910_756, 42)
    expected_rows = [historical.index_at(i) for i in range(position, position + MICRO)]
    mask_gen, geometry_gen = split_sample_generators(42, position)
    expected_mask = corruption(97, mask_gen, .4)
    expected_geometry = torch.randn(32, 3, generator=geometry_gen)
    streams = set()
    orders, mask_hashes, geometry_hashes = set(), set(), set()
    for root in ROOTS:
        fields = seed_fields(root)
        source = OrderedSampleStream(910_756, fields['order'])
        rows = tuple(source.index_at(i) for i in range(position, position + MICRO))
        mask_gen, geometry_gen = split_sample_generators(fields['sample_corruption_root'], position)
        mask = corruption(97, mask_gen, .4)
        geometry = torch.randn(32, 3, generator=geometry_gen)
        orders.add(rows)
        mask_hashes.add(tuple(tensor_digest(value)['sha256'] for value in mask))
        geometry_hashes.add(tensor_digest(geometry)['sha256'])
        branch_seeds = {value for i in range(MICROBATCHES) for value in dropout_seeds(fields['dropout_base'], i)}
        assert len(branch_seeds) == 3 * MICROBATCHES
        assert streams.isdisjoint(branch_seeds)
        streams.update(branch_seeds)
        if root == 42:
            assert list(rows) == expected_rows
            assert all(torch.equal(x, y) for x, y in zip(mask, expected_mask, strict=True))
            assert torch.equal(geometry, expected_geometry)
            for micro in (0, 6 * 124, MICROBATCHES - 1):
                assert dropout_seeds(fields['dropout_base'], micro) == tuple(
                    base.source.modal_seed(42, branch, micro) for branch in range(3))
    assert len(orders) == len(mask_hashes) == len(geometry_hashes) == len(ROOTS)


def test_seed42_real_item26_micro_is_unchanged():
    if not (CACHE / 'metadata.json').is_file():
        pytest.skip('item-26 PT input archive is unavailable')
    lock = Lock()
    prepared = SimpleNamespace(value=0, get_lock=lambda: lock)
    micro = (125 - 1) * ACCUMULATION
    old = PretrainingStream(prepared)[micro]
    new = SeededADD256Stream(CACHE, prepared, 42)[micro]
    for key in ('micro_index', 'source_rows', 'logical_slots'):
        assert old.trace[key] == new.trace[key]
    equal_tensors(old.data.to_dict(), new.data.to_dict())
    equal_tensors(old.labels, new.labels)
    assert prepared.value == 2 * MICRO
    assert len(new.trace['dense_samples']) == MICRO
    assert all(len(item['physical_pos']['sha256']) == 64 for item in new.trace['dense_samples'])
