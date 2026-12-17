from collections import Counter
import json
import math

import numpy as np
import pytest
from scipy.spatial import cKDTree

from scripts import chainmap_surface as surface_features


KEY = "a" * 64


def test_ray_contact_is_the_outer_root_and_is_copy_exchange_invariant():
    left = np.array([[0.0, 0.0, 0.0]])
    right = np.array([[0.0, 1.2, 0.0]])
    direction = np.array([1.0, 0.0, 0.0])
    radius_sum = np.array([[2.0]])
    central = np.ones((1, 1), dtype=bool)

    first = surface_features._first_contact(left, right, direction, radius_sum, central)
    exchanged = surface_features._first_contact(right, left, -direction, radius_sum, central)
    assert first == exchanged
    assert first.hit and first.central_first
    assert first.displacement == pytest.approx(1.6)
    assert first.central_gap == pytest.approx(0.0)
    at_contact = right[0] + first.displacement * direction
    assert np.linalg.norm(at_contact - left[0]) == pytest.approx(2.0)
    assert np.linalg.norm(at_contact + 0.01 * direction - left[0]) > 2.0

    right[0, 1] = 2.0
    tangent = surface_features._first_contact(left, right, direction, radius_sum, central)
    assert tangent.hit and tangent.displacement == pytest.approx(0.0)
    right[0, 1] = 3.0
    miss = surface_features._first_contact(left, right, direction, radius_sum, central)
    assert not miss.hit and not miss.central_first
    assert miss.central_gap == pytest.approx(1.0)


def test_terminal_atoms_block_an_otherwise_possible_central_contact():
    left = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 5.0]])
    right = np.array([[0.0, 0.0, 1.5], [0.0, 0.0, 5.0]])
    direction = np.array([1.0, 0.0, 0.0])
    radius_sum = np.full((2, 2), 2.0)
    central = np.array([[True, False], [False, False]])
    first = surface_features._first_contact(left, right, direction, radius_sum, central)
    isolated = surface_features._first_contact(left[:1], right[:1], direction, radius_sum[:1, :1], central[:1, :1])
    assert first.hit and not first.central_first
    assert first.displacement == pytest.approx(2.0)
    assert first.central_gap == pytest.approx(0.5)
    assert isolated.central_first and isolated.displacement < first.displacement


def test_ball_union_exposure_and_normal_weight_use_the_nearest_full_surface_point():
    points, normals, weights, central = surface_features._exposed_samples(
        np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]), np.array([1.0, 3.0]), np.array([True, False]),
    )
    assert len(points) == surface_features.SPHERE_POINTS
    assert not central.any()
    assert weights.sum() == pytest.approx(4 * math.pi * 3**2)
    np.testing.assert_allclose(points - [0.5, 0.0, 0.0], 3 * normals)

    target_points = np.array([[0.1, 0.0, 0.0], [0.2, 0.0, 0.0]])
    target_normals = np.array([[-1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    exposed = surface_features._ExposedSurface(
        target_normals, np.array([False, True]), cKDTree(target_points),
        target_points[1:], target_normals[1:], np.array([2.0]),
    )
    outward = np.array([[1.0, 0.0, 0.0]])
    assert surface_features._directional_score(exposed, np.array([[0.0, 0.0, 0.0]]), outward) == (0.0, 0.0)
    assert surface_features._directional_score(exposed, np.array([[0.21, 0.0, 0.0]]), outward) == (2.0, 2.0)
    assert surface_features._directional_score(exposed, np.array([[0.21, 0.0, 0.0]]), -outward) == (2.0, 0.0)


def test_bidirectional_contact_and_complementarity_are_copy_exchange_invariant():
    points, normals, weights, central = surface_features._exposed_samples(
        np.zeros((1, 3)), np.array([1.0]), np.array([True]),
    )
    exposed = surface_features._ExposedSurface(normals, central, cKDTree(points), points, normals, weights)
    left, right = surface_features._rotate_y(0.2), surface_features._rotate_z(-0.3)
    shift = np.array([2.0, 0.0, 0.0])
    direct = surface_features._bidirectional_score(exposed, left, right, shift, weights.sum())
    exchanged = surface_features._bidirectional_score(exposed, right, left, -shift, weights.sum())
    assert 0.0 < direct[1] <= direct[0] <= 1.0
    np.testing.assert_allclose(direct, exchanged, atol=1e-14)


def test_surface_vectors_are_invariant_under_rigid_motion_renumbering_and_chain_reversal():
    coordinates = np.array([
        [-0.2, 0.1, -5.0], [-1.1, 0.3, -4.8], [0.0, 0.0, 0.0],
        [1.8, 0.0, 0.2], [2.3, 0.7, 0.2], [-0.9, -1.2, -0.4],
        [0.0, -0.3, 5.0], [0.7, -0.8, 4.8],
    ])
    numbers = np.array([6, 1, 6, 8, 1, 7, 7, 1])
    offsets = np.array([-1, -1, 0, 0, 0, 0, 1, 1])
    common, control, treatment, report = surface_features.surface(coordinates, numbers, offsets, KEY)
    assert surface_features.SURF_DIMS == (28, 40)
    assert common.shape == (28,) and control.shape == treatment.shape == (40,)
    assert report["available"] and report["pose_count"] == 96 and report["effective_poses"] > 0
    assert report["first_hit_poses"] + report["no_contact_poses"] == 96
    assert report["central_first_poses"] + report["endpoint_first_poses"] == report["first_hit_poses"]
    assert report["real_shuffled_max_abs_delta"] == pytest.approx(np.max(np.abs(control - treatment)))
    json.dumps(report, allow_nan=False)
    for values in (common, control, treatment):
        assert values.dtype == np.float64 and np.isfinite(values).all()

    rotation = surface_features._rotate_y(0.43) @ surface_features._rotate_z(-0.71)
    transformed = coordinates @ rotation.T + np.array([5.1, -8.2, 12.3])
    order = [6, 1, 7, 2, 5, 4, 0, 3]
    changed = surface_features.surface(transformed[order], numbers[order], -offsets[order], "b" * 64)
    for values, recovered in zip((common, control, treatment), changed[:3]):
        np.testing.assert_allclose(values, recovered, rtol=1e-10, atol=1e-10)


def test_axis_degeneracy_and_no_exposed_central_area_are_explicitly_unavailable():
    coordinates = np.array([[-3.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 0.0, 0.0],
                            [0.0, -2.0, 0.0], [0.0, 2.0, 0.0]])
    degenerate = surface_features.surface(coordinates, np.full(5, 6), np.array([-1, -1, 0, 1, 1]), KEY)
    coordinates = np.array([[0.0, 0.0, -0.1], [0.0, 0.0, 0.0], [0.0, 0.0, 0.3]])
    buried = surface_features.surface(coordinates, np.array([55, 8, 55]), np.array([-1, 0, 1]), KEY)
    assert degenerate[3]["status"] == "degenerate_chain_axis"
    assert buried[3]["status"] == "missing_exposed_central_surface"
    for common, control, treatment, report in (degenerate, buried):
        assert not report["available"] and report["pose_count"] == 0
        assert not common.any() and not control.any() and not treatment.any()
        json.dumps(report, allow_nan=False)


def test_symmetry_equivalent_rolls_share_the_same_pose_response():
    xyz = np.array([[0.0, 0.0, -4.0], [0.0, 0.0, 0.0], [0.0, 0.0, 5.0]])
    result = surface_features.surface(xyz, np.array([8, 6, 16]), np.array([-1, 0, 1]), KEY)
    report = result[3]
    assert report["available"] and report["axially_collinear"] and report["roll_period_cardinal"] == 1
    assert report["unique_relative_poses"] < report["pose_count"]
    matched = report["orientation_groups"]["matched"]
    fields = ("effective_rate", "contact_fraction_mean", "complementarity_mean", "complementarity_q90")
    for field in fields:
        assert matched["roll_0"][field] == pytest.approx(matched["roll_90"][field], abs=1e-12)
        assert matched["roll_0"][field] == pytest.approx(matched["roll_180"][field], abs=1e-12)

    square = np.vstack((xyz, [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [-1.0, 0.0, 1.0], [0.0, -1.0, 1.0]]))
    assert surface_features._roll_period(square, np.array([8, 6, 16, 1, 1, 1, 1]), square[:, 2] == 1.0, False) == 1


def test_pose_labels_and_axial_shift_have_balanced_fixed_marginals():
    matched, shuffled = surface_features._POSE_LABELS, surface_features._SHUFFLED_LABELS
    assert Counter(map(tuple, matched)) == Counter(map(tuple, shuffled))
    assert not np.all(matched == shuffled, axis=1).any()
    for factor in range(matched.shape[1]):
        original, assigned = matched[:, factor], shuffled[:, factor]
        counts = np.bincount(original)
        cross = np.zeros((len(counts), len(counts)), dtype=int)
        np.add.at(cross, (original, assigned), 1)
        if factor == 0:
            np.testing.assert_array_equal(cross, 11 - np.eye(3, dtype=int))
        else:
            np.testing.assert_array_equal(cross, np.outer(counts, counts) / len(matched))

    poses = surface_features._POSE_LAYOUTS[4][0]
    axial = np.asarray([pose[3][2] for pose in poses]).reshape(3, 2, 4, 4)
    np.testing.assert_allclose(np.sort(axial, axis=-1),
                               np.broadcast_to([-surface_features.AXIAL_SHIFT, 0, 0, surface_features.AXIAL_SHIFT], axial.shape))
    assert np.all(axial[:, :, :1] == axial)
