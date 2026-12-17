"""Rigid two-Trimer van der Waals surface complementarity.

The vectors describe the explicitly sampled poses of one C0 geometry. Lengths
and areas are in angstroms and square angstroms. The pose design depends on
neither the structure key nor any property labels.
"""

from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import math
import re

import numpy as np
from rdkit import Chem
from scipy.spatial import cKDTree


SPHERE_POINTS = 96
POSE_COUNT = 96
GAP_TOLERANCE = 0.75
AXIAL_SHIFT = 0.55
_CONTACT_ATOL = 1e-8
_COORD_DECIMALS = 9

_STAT_NAMES = ("mean", "sd", "median", "q90")
_POSE_STAT_NAMES = ("first_displacement", "central_gap", "contact_fraction", "complementarity")
COMMON_NAMES = (
    "available", "axis_length", "axis_ratio", "longitudinal_extent", "transverse_radius",
    "exposed_area", "central_exposed_area", "central_area_fraction",
    "first_hit_rate", "central_first_rate", "endpoint_only_rate", "effective_contact_rate",
) + tuple(f"{name}_{stat}" for name in _POSE_STAT_NAMES for stat in _STAT_NAMES)

_ORIENTATION_GROUPS = (
    ("axis_0", "axis_45", "axis_90"),
    ("roll_0", "roll_90", "roll_180"),
    ("approach_in_plane", "approach_perpendicular"),
    ("axial_centered", "axial_displaced"),
)
_ORIENTATION_STATS = ("effective_rate", "contact_fraction_mean", "complementarity_mean", "complementarity_q90")
EXTRA_NAMES = tuple(
    f"{group}_{stat}" for groups in _ORIENTATION_GROUPS for group in groups for stat in _ORIENTATION_STATS
)
SURF_DIMS = len(COMMON_NAMES), len(EXTRA_NAMES)


def _sphere_grid():
    """Equal-area Fibonacci quadrature in the structure's canonical frame."""
    index = np.arange(SPHERE_POINTS, dtype=np.float64)
    z = 1.0 - 2.0 * (index + 0.5) / SPHERE_POINTS
    phi = np.pi * (3.0 - np.sqrt(5.0)) * index
    radial = np.sqrt(1.0 - z * z)
    return np.column_stack((radial * np.cos(phi), radial * np.sin(phi), z))


def _rotate_y(angle):
    sine, cosine = math.sin(angle), math.cos(angle)
    return np.array([[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]])


def _rotate_z(angle):
    sine, cosine = math.sin(angle), math.cos(angle)
    return np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])


def _pose_label(axis, polarity, roll, approach):
    displaced = polarity ^ (approach // 2)
    return axis, min(roll, 4 - roll), approach % 2, displaced


def _make_poses(roll_period):
    """Cross unoriented axis angle, axial polarity, roll, and approach direction.

    In every four-direction block the offsets are zero twice and +/- once.
    Each of the two approach groups is centered for half of its poses, and
    both offset signs occur equally within each axis/roll/approach group.
    The offset assignment is identical across the four roll angles.
    """
    poses = []
    flip = np.diag([1.0, -1.0, -1.0])
    directions = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    for axis, polarity, roll, approach in _POSE_IDS:
        angle = axis * math.pi / 4
        phase = math.pi / 8
        left = _rotate_y(-angle / 2) @ _rotate_z(phase)
        right = _rotate_y(angle / 2) @ _rotate_z(phase + (roll % roll_period) * math.pi / 2)
        if polarity:
            # Flip the right chain direction while keeping its unoriented line.
            right = right @ flip
        # The displaced opposite directions have the two signs within each block.
        axial_sign = 1 - 2 * ((polarity + approach) % 2)
        shift = AXIAL_SHIFT * axial_sign * _pose_label(axis, polarity, roll, approach)[3]
        equivalent_approach = approach % roll_period if axis == 0 else approach
        poses.append((left, right, directions[equivalent_approach], np.array([0.0, 0.0, shift])))
    return tuple(poses)


def _shuffle_labels():
    """A fixed bijection of full label tuples with balanced single-factor mixing.

    Re-express a pose by independent bits p, t0, t1, a, b for polarity, the two
    roll bits, approach category, and whether the axial offset is nonzero.
    The mapping below is invertible and makes each relabeled roll, approach,
    and offset category independent of its original category in the design.
    The angles have a (10,11,11) split for each relabeled angle (32/3 poses).
    """
    secondary = {}
    for polarity, roll, approach in product(range(2), range(4), range(4)):
        roll_lo, roll_hi = roll % 2, roll // 2
        plane = approach % 2
        shifted = _pose_label(0, polarity, roll, approach)[3]
        new_polarity = 1 - polarity
        new_roll_lo, new_roll_hi = roll_lo ^ plane, roll_hi ^ shifted
        new_plane, new_shifted = roll_lo ^ polarity, roll_hi ^ polarity
        new_roll = new_roll_lo + 2 * new_roll_hi
        new_approach = new_plane + 2 * (new_shifted ^ new_polarity)
        secondary[polarity, roll, approach] = new_polarity, new_roll, new_approach

    # Keep the ten unchanged angles away from rows whose remaining categories
    # could all stay the same. A public fixed hash gives a stable order.
    ranked = sorted(secondary, key=lambda old: (
        _pose_label(0, *old)[1:] == _pose_label(0, *secondary[old])[1:],
        sha256(b"chainmap-surface-r1:" + bytes(old)).digest(),
    ))
    angle_shift = {old: (0 if i < 10 else 1 if i < 21 else 2) for i, old in enumerate(ranked)}
    return np.asarray([
        _pose_label((axis + angle_shift[polarity, roll, approach]) % 3, *secondary[polarity, roll, approach])
        for axis, polarity, roll, approach in _POSE_IDS
    ], dtype=np.int64)


def _pose_signature(left, right, approach, axial):
    # Pose of the right copy in the left copy's frame, before the search.
    values = np.concatenate(((left.T @ right).ravel(), approach @ left, axial @ left))
    return tuple(np.round(values, decimals=12))


def _pose_layout(roll_period):
    poses = _make_poses(roll_period)
    first_occurrence = {}
    representatives, exchange_classes = [], []
    for index, (left, right, direction, axial) in enumerate(poses):
        signature = _pose_signature(left, right, direction, axial)
        representatives.append(first_occurrence.setdefault(signature, index))
        inverse = _pose_signature(right, left, -direction, -axial)
        exchange_classes.append(min(signature, inverse))
    return poses, tuple(representatives), tuple(exchange_classes)


_POSE_IDS = tuple(product(range(3), range(2), range(4), range(4)))
_POSE_LABELS = np.asarray([_pose_label(*pose) for pose in _POSE_IDS], dtype=np.int64)
_SHUFFLED_LABELS = _shuffle_labels()
_POSE_LABELS.flags.writeable = False
_SHUFFLED_LABELS.flags.writeable = False
_POSE_LAYOUTS = {period: _pose_layout(period) for period in (1, 2, 4)}
_UNIT_NORMALS = _sphere_grid()
_PERIODIC_TABLE = Chem.GetPeriodicTable()
_VDW_RADII = np.array([0.0] + [_PERIODIC_TABLE.GetRvdw(z) for z in range(1, 119)], dtype=np.float64)


def _centroid(points):
    return np.array([math.fsum(column) / len(points) for column in points.T])


def _canonical_geometry(xyz, numbers, offsets):
    """Canonical coordinates under SE(3), atom reordering, and end relabeling."""
    left = xyz[(offsets == -1) & (numbers > 1)]
    center = xyz[(offsets == 0) & (numbers > 1)]
    right = xyz[(offsets == 1) & (numbers > 1)]
    if not (len(left) and len(center) and len(right)):
        return None, {"status": "missing_heavy_repeat_unit"}

    xyz = xyz - _centroid(center)
    axis = _centroid(right) - _centroid(left)
    length = float(np.linalg.norm(axis))
    scale = max(1.0, float(np.max(np.linalg.norm(xyz, axis=1))))
    if length <= 1e-8 * scale:
        return None, {"status": "degenerate_chain_axis", "axis_length": length}

    axis /= length
    along = xyz @ axis
    transverse = xyz - along[:, None] * axis
    transverse_norm = np.linalg.norm(transverse, axis=1)
    max_transverse = float(transverse_norm.max())
    axial = max_transverse <= 1e-9 * scale
    anchors = np.flatnonzero(transverse_norm >= max_transverse - 1e-10 * scale)
    best_key = best_geometry = None
    ties = 0
    for sign in (-1, 1):
        signed_offsets = sign * offsets
        axial_coordinates = sign * along
        for anchor in ([-1] if axial else anchors):
            if axial:
                # The azimuth is immaterial; no arbitrary Cartesian direction is used.
                coordinates = np.column_stack((np.zeros((len(xyz), 2)), axial_coordinates))
            else:
                xaxis = transverse[anchor] / transverse_norm[anchor]
                yaxis = np.cross(sign * axis, xaxis)
                coordinates = np.column_stack((xyz @ xaxis, xyz @ yaxis, axial_coordinates))
            coordinates = np.round(coordinates, decimals=_COORD_DECIMALS)
            order = np.lexsort((coordinates[:, 2], coordinates[:, 1], coordinates[:, 0], signed_offsets, numbers))
            table = np.column_stack((numbers, signed_offsets, coordinates))[order]
            fingerprint = tuple(table.ravel())
            if best_key is None or fingerprint < best_key:
                best_key = fingerprint
                best_geometry = coordinates[order], numbers[order], signed_offsets[order]
                ties = 1
            elif fingerprint == best_key:
                ties += 1

    return best_geometry, {
        "status": "ok", "axis_length": length, "axially_collinear": axial,
        "canonical_frame_candidates": 2 if axial else 2 * len(anchors), "canonical_frame_ties": ties,
    }


def _roll_period(xyz, numbers, central, collinear):
    """Number of physically distinct cardinal rolls of the same ball union."""
    if collinear:
        return 1

    def geometry_order(points):
        return np.lexsort((points[:, 2], points[:, 1], points[:, 0], central, numbers))

    reference_order = geometry_order(xyz)
    for period, turned in ((1, xyz[:, [1, 0, 2]] * [-1, 1, 1]), (2, xyz * [-1, -1, 1])):
        turned_order = geometry_order(turned)
        same_atoms = np.array_equal(numbers[reference_order], numbers[turned_order])
        same_ownership = np.array_equal(central[reference_order], central[turned_order])
        if same_atoms and same_ownership and np.array_equal(xyz[reference_order], turned[turned_order]):
            return period
    return 4


def _exposed_samples(xyz, radii, is_central):
    """Sample each sphere and discard points strictly inside a different sphere."""
    centers = xyz[None, :, :] - xyz[:, None, :]
    distances2 = np.einsum("ijk,ijk->ij", centers, centers)
    neighbors = distances2 < (radii[:, None] + radii[None, :]) ** 2
    np.fill_diagonal(neighbors, False)
    clouds, normals, weights, central = [], [], [], []
    for atom, radius in enumerate(radii):
        other = neighbors[atom]
        cutoff = (radius**2 + distances2[atom, other] - radii[other] ** 2) / (2 * radius)
        inside = _UNIT_NORMALS @ centers[atom, other].T > cutoff + 1e-12
        exposed = _UNIT_NORMALS[~inside.any(axis=1)]
        clouds.append(xyz[atom] + radius * exposed)
        normals.append(exposed)
        weights.append(np.full(len(exposed), 4 * math.pi * radius**2 / SPHERE_POINTS))
        central.append(np.full(len(exposed), is_central[atom], dtype=bool))
    return np.concatenate(clouds), np.concatenate(normals), np.concatenate(weights), np.concatenate(central)


@dataclass(frozen=True)
class _FirstContact:
    hit: bool
    displacement: float
    central_first: bool
    central_gap: float


def _first_contact(left, right, direction, radius_sum, central_pairs):
    """Find the first touching pose right + s * direction from s = +infinity.

    The ray ends at s = 0. Axial translation is already included in `right`.
    Every atom pair contributes its closed interval of overlapping s values.
    """
    delta = right[None, :, :] - left[:, None, :]
    parallel = delta @ direction
    squared = np.einsum("ijk,ijk->ij", delta, delta)
    perpendicular2 = np.maximum(squared - parallel**2, 0.0)
    root2 = radius_sum**2 - perpendicular2
    far_roots = -parallel + np.sqrt(np.maximum(root2, 0.0))
    reachable = (root2 >= -1e-12) & (far_roots >= -_CONTACT_ATOL)
    hit = bool(reachable.any())
    displacement = max(0.0, float(far_roots[reachable].max())) if hit else 0.0

    gaps = np.sqrt(perpendicular2 + (parallel + displacement) ** 2) - radius_sum
    min_gap = float(gaps.min())
    if min_gap < -_CONTACT_ATOL or (hit and min_gap > _CONTACT_ATOL):
        raise FloatingPointError(f"inconsistent first contact distance: {min_gap}")
    central_gap = max(0.0, float(gaps[central_pairs].min()))
    return _FirstContact(hit, displacement, hit and central_gap <= _CONTACT_ATOL, central_gap)


@dataclass(frozen=True)
class _ExposedSurface:
    normals: np.ndarray
    central: np.ndarray
    tree: cKDTree
    central_points: np.ndarray
    central_normals: np.ndarray
    central_weights: np.ndarray


def _directional_score(target, query_points, query_normals):
    distances, indices = target.tree.query(query_points, distance_upper_bound=GAP_TOLERANCE + _CONTACT_ATOL)
    close = np.isfinite(distances)
    close[close] = target.central[indices[close]]
    if not close.any():
        return 0.0, 0.0
    facing = -np.einsum("ij,ij->i", query_normals[close], target.normals[indices[close]])
    weights = target.central_weights[close]
    return float(weights.sum()), float(weights @ np.clip(facing, 0.0, 1.0))


def _bidirectional_score(exposed, left, right, shift, central_area):
    in_right = left.T @ right
    in_left = in_right.T
    area_lr, score_lr = _directional_score(
        exposed, exposed.central_points @ in_right - shift @ right, exposed.central_normals @ in_right,
    )
    area_rl, score_rl = _directional_score(
        exposed, exposed.central_points @ in_left + shift @ left, exposed.central_normals @ in_left,
    )
    return (area_lr + area_rl) / (2 * central_area), (score_lr + score_rl) / (2 * central_area)


def _orientation_statistics(labels, effective, contact, complementarity, representatives, exchange_classes):
    out = []
    diagnostics = {}
    for factor, groups in enumerate(_ORIENTATION_GROUPS):
        for level, name in enumerate(groups):
            chosen = labels[:, factor] == level
            response = complementarity[chosen]
            stats = (float(effective[chosen].mean()), float(contact[chosen].mean()),
                     float(response.mean()), _upper_quantile(response))
            out.extend(stats)
            indices = np.flatnonzero(chosen)
            diagnostics[name] = {
                "poses": len(indices), "effective_poses": int(effective[chosen].sum()),
                "unique_relative_poses": len({representatives[index] for index in indices}),
                "unique_copy_exchange_classes": len({exchange_classes[index] for index in indices}),
                **dict(zip(_ORIENTATION_STATS, stats)),
            }
    return np.asarray(out, dtype=np.float64), diagnostics


def _upper_quantile(values):
    # The empirical inverse CDF is unchanged by uniform duplication of poses.
    rank = math.ceil(0.90 * len(values)) - 1
    return float(np.partition(values, rank)[rank])


def _distribution(values):
    return float(values.mean()), float(values.std()), float(np.median(values)), _upper_quantile(values)


def _unavailable(key, diagnostics):
    return (
        np.zeros(SURF_DIMS[0], dtype=np.float64),
        np.zeros(SURF_DIMS[1], dtype=np.float64),
        np.zeros(SURF_DIMS[1], dtype=np.float64),
        {**diagnostics, "key": key, "available": False, "pose_count": 0,
         "effective_poses": 0, "no_contact_poses": 0, "endpoint_dominant": False,
         "real_shuffled_different": False},
    )


def surface(xyz, numbers, offsets, key):
    """Return (common, S0 shuffled, S1 matched, diagnostics) for a C0 Trimer.

    The complete ball union contributes to exclusion and nearest-surface lookup.
    The per-direction area denominator includes every exposed central sample,
    also when its nearest opposing sample belongs to an end unit or lies beyond
    the gap tolerance. Endpoint-first poses can therefore have nonzero central
    contact. A ray miss contributes zero area and complementarity, and its
    ordinary central gap is evaluated at zero lateral displacement.
    """
    if not isinstance(key, str) or re.fullmatch(r"[0-9a-fA-F]{64}", key) is None:
        raise ValueError("expected a 64-hex-digit structure key")
    xyz = np.asarray(xyz, dtype=np.float64)
    numbers, offsets = np.asarray(numbers), np.asarray(offsets)
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or numbers.shape != (len(xyz),) or offsets.shape != (len(xyz),)
            or numbers.dtype.kind not in "iu" or offsets.dtype.kind not in "iu"
            or not np.isfinite(xyz).all() or np.any((numbers < 1) | (numbers > 118))
            or not np.isin(offsets, (-1, 0, 1)).all()):
        raise ValueError("invalid C0 coordinates, elements, or repeat offsets")

    geometry, diagnostics = _canonical_geometry(xyz, numbers, offsets.astype(np.int64, copy=False))
    if geometry is None:
        return _unavailable(key, diagnostics)
    xyz, numbers, offsets = geometry
    if len(np.unique(xyz, axis=0)) != len(xyz):
        return _unavailable(key, {**diagnostics, "status": "coincident_atom_centers"})
    radii = _VDW_RADII[numbers]
    if not np.isfinite(radii).all() or np.any(radii <= 0):
        raise ValueError("invalid RDKit van der Waals radius")

    central = offsets == 0
    points, normals, weights, central_surface = _exposed_samples(xyz, radii, central)
    central_area = float(weights[central_surface].sum())
    if central_area <= 0:
        return _unavailable(key, {**diagnostics, "status": "missing_exposed_central_surface",
                                  "exposed_points": len(points), "central_exposed_points": 0})

    exposed = _ExposedSurface(normals, central_surface, cKDTree(points),
                              points[central_surface], normals[central_surface], weights[central_surface])
    roll_period = _roll_period(xyz, numbers, central, diagnostics["axially_collinear"])
    poses, representatives, exchange_classes = _POSE_LAYOUTS[roll_period]
    radius_sum = radii[:, None] + radii[None, :]
    central_pairs = central[:, None] & central[None, :]
    hit = np.zeros(POSE_COUNT, dtype=bool)
    central_first = np.zeros_like(hit)
    values = np.zeros((4, POSE_COUNT), dtype=np.float64)
    displacement, central_gap, contact, complementarity = values

    for pose, ((left, right, approach, axial), representative) in enumerate(zip(poses, representatives)):
        if representative != pose:
            hit[pose], central_first[pose] = hit[representative], central_first[representative]
            values[:, pose] = values[:, representative]
            continue
        shift = axial * diagnostics["axis_length"]
        first = _first_contact(xyz @ left.T, xyz @ right.T + shift, approach, radius_sum, central_pairs)
        hit[pose], central_first[pose] = first.hit, first.central_first
        displacement[pose], central_gap[pose] = first.displacement, first.central_gap
        if first.hit and first.central_gap <= GAP_TOLERANCE + _CONTACT_ATOL:
            shift = shift + first.displacement * approach
            contact[pose], complementarity[pose] = _bidirectional_score(exposed, left, right, shift, central_area)

    effective = contact > 0
    endpoint_first = hit & ~central_first
    endpoint_only = endpoint_first & ~effective
    if np.any(complementarity > contact + 1e-12) or np.any(contact > 1.0 + 1e-12):
        raise FloatingPointError("surface area or complementarity exceeds its physical bound")

    length = float(np.max(xyz[:, 2] + radii) - np.min(xyz[:, 2] - radii))
    transverse = float(np.max(np.linalg.norm(xyz[:, :2], axis=1) + radii))
    total_area = float(weights.sum())
    common = np.asarray([
        1.0, diagnostics["axis_length"], length / (2 * transverse), length, transverse,
        total_area, central_area, central_area / total_area, hit.mean(), central_first.mean(),
        endpoint_only.mean(), effective.mean(),
        *(value for array in (displacement, central_gap, contact, complementarity) for value in _distribution(array)),
    ], dtype=np.float64)
    orientation_responses = effective, contact, complementarity, representatives, exchange_classes
    control, shuffled = _orientation_statistics(_SHUFFLED_LABELS, *orientation_responses)
    treatment, matched = _orientation_statistics(_POSE_LABELS, *orientation_responses)
    max_difference = float(np.max(np.abs(treatment - control)))
    diagnostics.update({
        "key": key, "available": True, "pose_count": POSE_COUNT,
        "roll_period_cardinal": roll_period, "unique_relative_poses": len(set(representatives)),
        "unique_copy_exchange_classes": len(set(exchange_classes)),
        "exposed_points": len(points), "central_exposed_points": int(central_surface.sum()),
        "first_hit_poses": int(hit.sum()), "central_first_poses": int(central_first.sum()),
        "no_contact_poses": int((~hit).sum()), "endpoint_first_poses": int(endpoint_first.sum()),
        "endpoint_only_poses": int(endpoint_only.sum()), "endpoint_dominant": bool(endpoint_first.sum() > hit.sum() / 2),
        "effective_poses": int(effective.sum()), "central_first_sample_misses": int((central_first & ~effective).sum()),
        "positive_complementarity_poses": int((complementarity > 0).sum()),
        "real_shuffled_different": max_difference > 1e-12, "real_shuffled_max_abs_delta": max_difference,
        "orientation_groups": {"matched": matched, "shuffled": shuffled},
    })
    return common, control, treatment, diagnostics
