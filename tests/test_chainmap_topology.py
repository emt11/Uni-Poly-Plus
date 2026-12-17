import json
from itertools import combinations, permutations

import numpy as np
import pytest

from scripts.chainmap_topology import (
    REL_DIMS,
    REL_INTERVALS,
    REL_RADII,
    WIND_DIMS,
    _components,
    _filtrations,
    _pair_counts,
    _view_counts,
    _winding_features,
    relative,
    winding,
)


def _assert_contract(result, dimensions):
    common, control, treatment, diagnostics = result
    for features, width in zip((common, control, treatment), (dimensions[0], dimensions[1], dimensions[1])):
        assert features.shape == (width,)
        assert features.dtype == np.float64
        assert np.isfinite(features).all()
    assert all(type(value) in (int, float) for value in diagnostics.values())
    json.dumps(diagnostics, allow_nan=False)


def _assert_winding_features_equal(original, modified):
    _assert_contract(original, WIND_DIMS)
    _assert_contract(modified, WIND_DIMS)
    for expected, actual in zip(original[:3], modified[:3]):
        np.testing.assert_allclose(expected, actual, rtol=0, atol=1e-14)
    for name in ('distinguishable', 'min_bottleneck', 'tau_constant', 'never_winds'):
        assert original[3][name] == modified[3][name]


def test_winding_integer_even_cycle_parallel_edges_and_nonzero_self_relation():
    parallel = [(0, 1, 0, 1), (0, 1, 2, 1)]
    assert list(_components(3, parallel)) == [([0, 1], True), ([2], False)]
    assert list(_components(1, [(0, 0, 2, 1)])) == [([0], True)]
    assert list(_components(1, [(0, 0, 0, 1)])) == [([0], False)]
    assert list(_components(2, parallel[:1])) == [([0, 1], False)]


def test_winding_gauge_edge_direction_orientation_and_supercells():
    atoms = [(6, 0, 1), (6, 0, 1), (8, 0, 2), (9, 0, 2)]
    edges = [(0, 1, 0, 1), (1, 0, 2, 2), (1, 2, 0, 3)]
    reference = _winding_features(atoms, edges, [0, 1])
    assert reference[3]['tau_2_count'] == 2
    assert reference[3]['tau_3_count'] == 1
    assert reference[3]['unattached_atom_count'] == 1
    assert reference[3]['distinguishable'] == 1
    np.testing.assert_allclose(reference[1].reshape(5, -1).sum(axis=0),
                               reference[2].reshape(5, -1).sum(axis=0))

    gauge = [4, -2, 8, 1]
    gauged = [(i, j, shift + gauge[i] - gauge[j], t) for i, j, shift, t in edges]
    variants = (
        gauged,
        [(j, i, -shift, t) for i, j, shift, t in reversed(gauged)],
        [(i, j, -shift, t) for i, j, shift, t in edges],
    )
    for variant in variants:
        _assert_winding_features_equal(reference, _winding_features(atoms, variant, [0, 1]))

    n = len(atoms)
    for copies in (2, 3):
        lifted = []
        for cell in range(copies):
            for i, j, shift, t in edges:
                wrap, target_cell = divmod(cell + shift, copies)
                lifted.append((n * cell + i, n * target_cell + j, wrap, t))
        main_chain = [n * cell + i for cell in range(copies) for i in (0, 1)]
        result = _winding_features(atoms * copies, lifted, main_chain)
        _assert_winding_features_equal(reference, result)
        assert result[3]['tau_2_count'] == copies * reference[3]['tau_2_count']


def test_winding_local_cycle_and_broken_chain_do_not_wrap():
    atoms = [(6, 1, 1)] * 3
    finite_ring = [(0, 1, 0, 1), (1, 2, 0, 1), (2, 0, 0, 1)]
    for edges in (finite_ring, finite_ring[:-1], [(0, 1, -2, 1)]):
        common, control, treatment, diagnostics = _winding_features(atoms, edges, [])
        assert diagnostics['never_winds'] == 1
        assert diagnostics['min_bottleneck'] == 5
        assert diagnostics['unattached_atom_count'] == 3
        assert diagnostics['distinguishable'] == 0
        np.testing.assert_array_equal(control, treatment)


def test_winding_psmiles_same_polymer_at_single_and_double_bond_cuts():
    reference = winding('*C=C(CO)*')
    assert reference[3]['min_bottleneck'] == 2
    assert reference[3]['tau_2_count'] == 2
    assert reference[3]['tau_4_count'] == 2
    assert reference[3]['distinguishable'] == 1
    for smiles in ('*C(CO)=C*', '*=C(CO)C=*', '*C=C(CO)C=C(CO)*',
                   '*C=C(CO)C=C(CO)C=C(CO)*'):
        _assert_winding_features_equal(reference, winding(smiles))


def test_winding_psmiles_aromatic_local_ring_and_single_atom_repeat():
    aromatic = winding('*c1ccc(*)cc1')
    assert aromatic[3]['min_bottleneck'] == 2
    assert aromatic[3]['tau_2_count'] == 6
    self_relation = winding('*C*')
    assert self_relation[3]['min_bottleneck'] == 4
    for smiles in ('*CC*', '*CCC*'):
        _assert_winding_features_equal(self_relation, winding(smiles))


def _radius_features(features, radius, comparison_radius):
    indices = REL_RADII.index(radius), REL_RADII.index(comparison_radius)
    return features.reshape(len(REL_INTERVALS), 2, 2)[REL_INTERVALS.index(indices)]


def _line(xs):
    coordinates = np.zeros((len(xs), 3), dtype=np.float64)
    coordinates[:, 0] = xs
    return coordinates


def test_relative_exchange_uses_only_triangles_present_in_real_views():
    views = np.stack((_line([1, 0, 4]), _line([3, 0, 4])))
    edges = np.array([[1, 2]], dtype=np.int64)
    offsets = np.array([0, -1, 1])
    result = relative(views, edges, offsets)
    _assert_contract(result, REL_DIMS)
    overlap = result[0][72:144].reshape(len(REL_RADII), 2, 2, 2)
    np.testing.assert_array_equal(overlap[0, 0], [[2 / 3, 0], [0, 0]])
    np.testing.assert_array_equal(overlap[2, 0], [[2 / 3, 0], [1, 0]])
    _, h0, h1, diagnostics = result
    # The union of the small-radius edge graphs closes a triangle, but the
    # triangle itself is absent in each view. At 3 Å it is actually observed.
    np.testing.assert_array_equal(_radius_features(h0, 2.5, 2.5), np.zeros((2, 2)))
    np.testing.assert_array_equal(_radius_features(h1, 2.5, 2.5), np.zeros((2, 2)))
    np.testing.assert_array_equal(_radius_features(h0, 2.5, 3.0), np.zeros((2, 2)))
    np.testing.assert_array_equal(_radius_features(h1, 2.5, 3.0), [[1 / 3, 0], [1 / 3, 0]])
    assert diagnostics['all_same_beyond_shared'] == 0
    assert diagnostics['all_cross_beyond_shared'] > 0
    assert diagnostics['central_cross_beyond_shared'] > 0
    assert diagnostics['distinguishable'] == 1

    # A crossing between two full-view images need not appear in the
    # intersection of their two central-contact-generated subspaces.
    central_changed = relative(views, edges, np.array([-1, 0, 1]))
    np.testing.assert_array_equal(_radius_features(central_changed[2], 2.5, 3.0),
                                  [[1 / 3, 0], [0, 0]])


def test_relative_same_scale_identity_applies_only_to_full_edge_spans():
    # Each central contact maps to the shared noncentral contact via a real
    # triangle. Hence the central spaces can already match at r=s.
    views = np.stack((_line([-2, 8, 0, 2]), _line([8, -2, 0, 2])))
    edges = np.array([[0, 3], [1, 3]], dtype=np.int64)
    offsets = np.array([0, 0, -1, 1])
    _, h0, h1, diagnostics = relative(views, edges, offsets)
    np.testing.assert_array_equal(_radius_features(h0, 2.5, 2.5), [[1 / 4, 0], [0, 0]])
    np.testing.assert_array_equal(_radius_features(h1, 2.5, 2.5), [[1 / 4, 0], [1 / 4, 0]])
    assert diagnostics['all_same_beyond_shared'] == 0
    assert diagnostics['central_same_beyond_shared'] > 0


def test_relative_deaths_and_single_view_denominators_are_explicit():
    view = _line([0, 5, -3, 2])
    edges = np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int64)
    offsets = np.zeros(len(view), dtype=np.int64)
    result = relative(np.stack((view, view)), edges, offsets)
    _, h0, h1, diagnostics = result
    # The 0–3 contact spans a nonzero class at 2.5 Å. Two real triangles
    # including a chord fill it by 3 Å in both maps.
    np.testing.assert_array_equal(_radius_features(h1, 2.5, 2.5), [[1 / 4, 0], [1 / 4, 0]])
    np.testing.assert_array_equal(_radius_features(h1, 2.5, 3.0), np.zeros((2, 2)))
    np.testing.assert_array_equal(h0, h1)
    assert diagnostics['all_same_both_fully_dead'] == 0
    assert diagnostics['all_cross_both_fully_dead'] > 0
    assert diagnostics['all_cross_low_lost_dimensions'] > 0
    assert diagnostics['all_cross_low_lost_dimensions'] <= diagnostics['all_cross_low_source_dimensions']
    assert diagnostics['all_cross_low_lost_dimensions'] == diagnostics['all_cross_high_lost_dimensions']
    assert diagnostics['all_cross_comparisons'] == 36

    one = relative(view[None], edges, offsets)
    _assert_contract(one, REL_DIMS)
    from scripts.chainmap_topology import SINGLE_DIMS
    np.testing.assert_array_equal(one[0][:SINGLE_DIMS], result[0][:SINGLE_DIMS])
    assert np.count_nonzero(one[0][:SINGLE_DIMS]) > 0
    assert not any(np.count_nonzero(block) for block in (one[0][SINGLE_DIMS:], *one[1:3]))
    assert one[3]['insufficient_views'] == 1
    assert one[3]['all_cross_comparisons'] == 0


def test_relative_isomorphism_and_unordered_views_are_invariant():
    views = np.stack((_line([1, 0, 4, 2.7]), _line([3, 0, 4, 4.6]), _line([5, 0, 4, 2.9])))
    edges = np.array([[1, 2], [0, 3]], dtype=np.int64)
    offsets = np.array([0, -1, 1, 0])
    expected = relative(views, edges, offsets)
    _assert_contract(expected, REL_DIMS)
    reindex = [2, 0, 3, 1]
    renumbered = np.argsort(reindex)[edges][::-1, ::-1]
    # Rotate by a coordinate permutation and reflect, preserving every distance.
    mapped = views[:, reindex][:, :, [1, 2, 0]] * [-1, 1, 1]
    for order in permutations(range(len(views))):
        actual = relative(mapped[list(order)], renumbered, offsets[reindex])
        for first, second in zip(expected[:3], actual[:3]):
            np.testing.assert_array_equal(first, second)
        assert expected[3] == actual[3]


def _dense_rank(rows, width):
    matrix = np.array(rows, dtype=np.uint8).reshape(len(rows), width)
    pivot = 0
    for column in range(width):
        candidates = np.flatnonzero(matrix[pivot:, column])
        if candidates.size:
            other = pivot + candidates[0]
            matrix[[pivot, other]] = matrix[[other, pivot]]
            reduce = np.flatnonzero(matrix[pivot + 1:, column]) + pivot + 1
            matrix[reduce] ^= matrix[pivot]
            pivot += 1
    return pivot


def _dense_reference(views, covalent, offsets):
    n = views.shape[1]
    all_edges = list(combinations(range(n), 2))
    contact_edges = [e for e in all_edges if e not in covalent]
    index = {edge: i for i, edge in enumerate(contact_edges)}
    units = np.eye(len(contact_edges), dtype=np.uint8)
    filtrations = []
    for view in views:
        cells = []
        for radius in REL_RADII:
            contacts = {e for e in contact_edges if np.linalg.norm(view[e[0]] - view[e[1]]) <= radius}
            one_simplices = set(covalent) | contacts
            boundaries = []
            for triple in combinations(range(n), 3):
                triangle = set(combinations(triple, 2))
                if triangle <= one_simplices:
                    boundary = np.zeros(len(index), dtype=np.uint8)
                    for edge in triangle - covalent:
                        boundary[index[edge]] = 1
                    boundaries.append(boundary)
            cells.append((contacts, boundaries))
        filtrations.append(cells)

    def rank(boundaries, generators):
        return (_dense_rank(boundaries + [units[index[e]] for e in generators], len(index))
                - _dense_rank(boundaries, len(index)))

    def scope_edges(contacts, scope):
        return {e for e in contacts if scope == 0 or any(offsets[i] == 0 for i in e)}

    source_counts = []
    for filtration in filtrations:
        view_counts = []
        for contacts, boundaries in filtration:
            scopes = []
            for scope in range(2):
                generators = scope_edges(contacts, scope)
                scopes.append([len(generators), rank(boundaries, generators)])
            view_counts.append(scopes)
        source_counts.append(view_counts)

    pair_counts = []
    for r, s in REL_INTERVALS:
        boundaries = filtrations[0][s][1] + filtrations[1][s][1]
        scopes = []
        for scope in range(2):
            a, b = [scope_edges(view[r][0], scope) for view in filtrations]
            a_rank, b_rank = rank(boundaries, a), rank(boundaries, b)
            shared_rank = rank(boundaries, a & b)
            intersection_rank = a_rank + b_rank - rank(boundaries, a | b)
            scopes.append([shared_rank, intersection_rank, a_rank, b_rank, len(a & b), len(a | b)])
        pair_counts.append(scopes)
    return np.asarray(source_counts), np.asarray(pair_counts)


@pytest.mark.parametrize('seed', [7, 17, 42])
def test_relative_sparse_elimination_matches_dense_f2_reference(seed):
    rng = np.random.default_rng(seed)
    views = rng.uniform(0, 5, size=(2, 6, 3))
    covalent = {(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)}
    offsets = np.array([-1, -1, 0, 0, 1, 1])
    expected_views, expected_pairs = _dense_reference(views, covalent, offsets)
    filtrations, contact_edges = _filtrations(views, covalent)
    central = [offsets[i] == 0 or offsets[j] == 0 for i, j in contact_edges]
    actual_views = np.stack([_view_counts(filtration, central) for filtration in filtrations])
    actual_pairs = _pair_counts(*filtrations, central)
    np.testing.assert_array_equal(expected_views, actual_views)
    np.testing.assert_array_equal(expected_pairs, actual_pairs)
    assert (actual_pairs[..., 1] >= actual_pairs[..., 0]).all()
    diagonal = [i for i, (r, s) in enumerate(REL_INTERVALS) if r == s]
    np.testing.assert_array_equal(actual_pairs[diagonal, 0, 0], actual_pairs[diagonal, 0, 1])


def test_relative_invalid_alignment_schema_fails_loudly():
    views = np.zeros((2, 3, 3), dtype=np.float64)
    edges = np.array([[0, 1], [1, 0]], dtype=np.int64)
    offsets = np.zeros(3, dtype=np.int64)
    with pytest.raises(ValueError, match='once per undirected edge'):
        relative(views, edges, offsets)
