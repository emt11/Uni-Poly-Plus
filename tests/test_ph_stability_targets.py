from functools import lru_cache
from itertools import combinations

import numpy as np
import pytest
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from src.dataset.ph_stability_targets import (
    GEOMETRY_GROUP_WIDTH,
    GEOMETRY_PATH_WIDTH,
    PH_GROUP_WIDTH,
    RADII,
    WIDTHS,
    _covers,
    geometry_targets,
)


def _reference_nerve(points, order):
    """Full nerve of the balls or convex pair lenses, for tiny inputs only."""
    @lru_cache(None)
    def intersection_radius(atom_ids):
        subset = points[list(atom_ids)]
        # Enumerate potential minimum-sphere supports and solve the relative
        # center by least squares. Include affinely dependent input sets.
        for size in range(1, min(4, len(subset)) + 1):
            for basis in combinations(range(len(subset)), size):
                origin = subset[basis[0]]
                delta = subset[list(basis[1:])] - origin
                rhs = np.sum(delta ** 2, axis=1) / 2
                shift, _, rank, _ = np.linalg.lstsq(delta, rhs, rcond=None)
                if rank != size - 1:
                    continue
                # A valid MEB support has its sphere center in its hull.
                sites = subset[list(basis)]
                weights = np.linalg.lstsq(np.vstack((sites.T, np.ones(size))), np.r_[origin + shift, 1], rcond=None)[0]
                radius = np.linalg.norm(shift)
                if weights.min() >= -1e-12 and np.linalg.norm(subset - origin - shift, axis=1).max() <= radius + 1e-11:
                    return np.round(radius, 10)
        raise AssertionError("no reference enclosing sphere")

    members = tuple(combinations(range(len(points)), order))
    simplices = []
    for size in range(1, 4):
        for simplex in combinations(range(len(members)), size):
            sites = tuple(sorted({site for i in simplex for site in members[i]}))
            radius = intersection_radius(sites)
            if radius <= RADII[-1]:
                simplices.append((radius, size, simplex))

    # Standard full boundary-matrix reduction, including all vertex and edge
    # rows. Python integers represent GF(2) columns independently of production.
    simplices.sort()
    row_ids = {simplex: i for i, (_, _, simplex) in enumerate(simplices)}
    pivots, deaths = {}, {}
    positive = []
    for i, (radius, size, simplex) in enumerate(simplices):
        column = sum(1 << row_ids[face] for face in combinations(simplex, size - 1)) if size > 1 else 0
        while column and column.bit_length() - 1 in pivots:
            column ^= pivots[column.bit_length() - 1]
        if column:
            pivot = column.bit_length() - 1
            pivots[pivot] = column
            deaths[pivot] = radius
        else:
            positive.append(i)
    result = [[], []]
    for i in positive:
        birth, size, _ = simplices[i]
        death = deaths.get(i, np.inf)
        if size <= 2 and death > birth:
            result[size - 1].append((birth, death))
    return result


def _assert_reference(points):
    points = np.asarray(points, dtype=np.float64)
    obtained = _covers(points, cdist(points, points, "sqeuclidean"))
    for order, intervals in enumerate(obtained, start=1):
        reference = _reference_nerve(points, order)
        for actual, expected in zip(intervals, reference):
            np.testing.assert_allclose(sorted(map(tuple, actual)), sorted(expected), rtol=0, atol=1e-10)


def test_two_balls_and_right_censoring():
    values, masks = geometry_targets([[0, 0, 0], [2, 0, 0]], [6, 6], [[0, 1]])
    np.testing.assert_array_equal(values["ph1"][:7], [2, 1, 1, 1, 1, 1, 1])
    np.testing.assert_array_equal(values["ph2"][:7], [0, 1, 1, 1, 1, 1, 1])
    np.testing.assert_array_equal(values["ph1"][7:12], [1, 1, 0, 1, 1])
    np.testing.assert_array_equal(values["ph2"][7:12], [0, 0, 0, 0, 1])
    np.testing.assert_array_equal(masks["ph2"][7:12], [True, False, False, False, True])
    assert not masks["ph2"][2 * PH_GROUP_WIDTH:3 * PH_GROUP_WIDTH].any()

    before, _ = geometry_targets([[0, 0, 0], [6.1, 0, 0]], [6, 6])
    assert before["ph1"][6] == 2 and before["ph1"][7] == 0 and before["ph1"][11] == 2
    assert before["ph2"][6] == 0 and before["ph2"][11] == 0
    at_cutoff, _ = geometry_targets([[0, 0, 0], [6, 0, 0]], [6, 6])
    assert at_cutoff["ph1"][6] == 1 and at_cutoff["ph1"][7] == 1
    assert at_cutoff["ph2"][6] == 1 and at_cutoff["ph2"][11] == 1


def test_small_ring_distinguishes_cech_from_rips_and_two_cover():
    points = np.array([[0, 0, 0], [2, 0, 0], [1, np.sqrt(3), 0]])
    values, _ = geometry_targets(points, [6, 6, 8])
    assert values["ph1"][13] == 1
    np.testing.assert_allclose(values["ph1"][20], 2 / np.sqrt(3) - 1, atol=1e-10)
    np.testing.assert_array_equal(values["ph2"][:3], [0, 3, 1])
    assert values["ph2"][19] == 0
    _assert_reference(points)


def test_second_cover_keeps_three_tetrahedral_cycles_until_radius_cutoff():
    points = np.array([[-1, -1, -1], [1, 1, -1], [1, -1, 1], [-1, 1, 1]]) * (5.05 / np.sqrt(8))
    values, masks = geometry_targets(points, [6, 6, 6, 6])
    assert values["ph2"][18] == 3
    assert values["ph2"][19] == 0 and values["ph2"][23] == 3
    assert not masks["ph2"][20:23].any()
    _assert_reference(points)


@pytest.mark.parametrize("points", [
    [[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0]],
    [[-1, -1, -1], [1, 1, -1], [1, -1, 1], [-1, 1, 1]],
    [[0, 0, 0], [0, 0, 0], [1.5, 0, 0], [4, 0, 0], [5.6, 0, 0]],
    [[0, 0, 0], [0.8, 2.1, -0.5], [-1.9, 2.5, 1.3], [0, 0.3, 3.4], [-2, -1, 0.4]],
    [[0, 0, 0], [4.8, 0, 0], [2.4, 4.156921938165305, 0], [2.4, 1.385640646055102, 3.919183588453085]],
])
def test_hypersimplex_matches_independent_nerve(points):
    _assert_reference(points)


def test_geometry_frames_and_bond_path_under_input_permutation():
    points = np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])
    elements = np.array([6, 7, 8, 6, 17, 1])
    bonds = np.column_stack((np.arange(5), np.arange(1, 6)))
    values, masks = geometry_targets(points, elements, bonds)
    path_offset = 4 * GEOMETRY_GROUP_WIDTH
    np.testing.assert_array_equal(values["geometry"][path_offset::GEOMETRY_PATH_WIDTH], [4, 3, 2, 1])

    order = np.array([3, 5, 1, 4, 2, 0])
    rotated = Rotation.from_rotvec([0.2, 0.5, -1]).apply(points[order]) + [12, -34, 56]
    moved, moved_masks = geometry_targets(rotated, elements[order], np.argsort(order)[bonds])
    for key, width in WIDTHS.items():
        assert values[key].shape == masks[key].shape == (width,)
        np.testing.assert_array_equal(masks[key], moved_masks[key])
        np.testing.assert_allclose(values[key], moved[key], atol=1e-10, rtol=0)


def test_coverage_matches_two_sphere_lens_volume():
    for separation in (0, 1, 2, 2.9, 5.9, 6.1):
        values, _ = geometry_targets([[0, 0, 0], [separation, 0, 0]], [6, 6])
        radii = np.array(RADII)
        lens = (4 * radii + separation) * np.maximum(2 * radii - separation, 0) ** 2 / (32 * radii ** 3)
        np.testing.assert_allclose(values["geometry"][7:14], 1 - lens, atol=0.01, rtol=0)
        np.testing.assert_allclose(values["geometry"][14:21], lens, atol=0.01, rtol=0)


def test_inapplicable_and_missing_features_are_distinct_from_errors():
    values, masks = geometry_targets(np.empty((0, 3)), [])
    assert values["geometry"][0] == 0 and masks["geometry"][0]
    assert not masks["geometry"][1:GEOMETRY_GROUP_WIDTH].any()
    assert not masks["ph1"].any() and not masks["ph2"].any()
    assert not masks["geometry"][4 * GEOMETRY_GROUP_WIDTH:].any()

    values, masks = geometry_targets([[0, 0, 0]], [6])
    assert values["ph1"][0] == 1 and masks["ph1"][0]
    assert values["ph1"][12] == 0 and masks["ph1"][12]
    assert not masks["ph2"].any()
    with pytest.raises(ValueError, match="nonfinite"):
        geometry_targets([[0, np.nan, 0]], [6])
    with pytest.raises(ValueError, match="atomic numbers"):
        geometry_targets([[0, 0, 0]], [0])
    with pytest.raises(ValueError, match="bond endpoints"):
        geometry_targets([[0, 0, 0]], [6], [[0, 1]])
