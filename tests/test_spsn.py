import math
from pathlib import Path

import numpy as np
import pytest
import torch

from src.dataset.spsn import (DOWN, COARSE, RANK_INDICES, collate, complex_at_maximum,
                             create_carrier, persistence, read_cohort)
from src.dataset.ua3d_ph_r2 import StructureReader
from src.modules.spsn import Regressor

PROJECT = Path('/root/workspace/Uni-Poly-Plus-master')


def test_square_hole_birth_death_and_censoring():
    square = np.array([[0,0,0], [2,0,0], [2,2,0], [0,2,0]], np.float64)
    distance, edges, triangles = complex_at_maximum(square)
    betti, rank, count, censored = persistence(distance)
    assert edges.shape == (2, 6) and len(triangles) == 4
    assert count == 1 and censored == 0
    a,b = RANK_INDICES
    expected = (COARSE[a] >= 2.) & (COARSE[b] < math.sqrt(8.))
    np.testing.assert_allclose(rank[14:], expected * .25)
    distance *= 1.7
    _, rank, count, censored = persistence(distance)
    assert count == censored == 1
    assert rank[-1] == .25


@pytest.fixture(scope='module')
def examples():
    torch.set_num_threads(1)
    cohort = read_cohort(PROJECT)
    reader = StructureReader(PROJECT/DOWN)
    rows = (cohort['eea'][0], next(row for row in cohort['egb'] if not row[2]))
    try:
        return [create_carrier(reader.get(key), valid) for key, _, valid in rows]
    finally:
        reader.close()


@pytest.mark.parametrize('arm', ['R1','R2','R3','R4','A1','A2','A3','A4','A5'])
def test_finite_backward_batch_and_missing(arm, examples):
    torch.manual_seed(42)
    m = Regressor(arm).eval()
    p, aux = m(collate(examples), diagnose=True)
    assert torch.isfinite(p).all()
    torch.testing.assert_close(p[:1], m(collate(examples[:1])), atol=5e-7, rtol=5e-6)
    torch.testing.assert_close(p[1:], m(collate(examples[1:])), atol=5e-7, rtol=5e-6)
    p.square().sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    if arm == 'A5':
        assert aux['alpha'].item() == 0
        assert torch.count_nonzero(aux['ph_to_geometry_norm']).item() == 0
        assert m.alpha.grad.abs().item() > 0


@pytest.mark.parametrize('arm', ['R1','R2','R3','R4','A1','A2','A3','A4','A5'])
def test_same_seed_and_triangle_order(arm, examples):
    graph = collate(examples)
    torch.manual_seed(42)
    first = Regressor(arm).eval()
    torch.manual_seed(42)
    second = Regressor(arm).eval()
    p = first(graph)
    assert torch.equal(p, second(graph))
    graph['triangles'] = graph['triangles'][:, [2,0,1]]
    torch.testing.assert_close(p, first(graph), atol=1e-7, rtol=2e-6)


def test_matched_initialization_and_parameters():
    arms = {}
    for arm in ('A1','A2','A3','A4','A5'):
        torch.manual_seed(42)
        arms[arm] = Regressor(arm).state_dict()
    for pair in (('A1','A2'),('A3','A4')):
        left, right = (arms[a] for a in pair)
        assert left.keys() == right.keys()
        assert all(torch.equal(left[k], right[k]) for k in left)
    for k, v in arms['A4'].items():
        assert torch.equal(v, arms['A5'][k])
