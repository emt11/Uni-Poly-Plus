"""Rigid central-repeat surface contacts on nested crops of one seven-repeat chain.

The area and normal scores use equal-area quadrature of the exposed van der
Waals ball union. The charge score uses Gasteiger atomic charge signs on the
same patches. Distances are in angstroms.
"""

from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import math

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdPartialCharges
from scipy.spatial import cKDTree

from scripts import chainmap_surface as pose_reference
from src.dataset.graph_data import build_periodic_multimer_mol
from src.dataset.trimer_mcl import (
    _ExpectedGeometryFailure,
    audit_double_bond_stereo_coordinates,
    audit_tetrahedral_stereo_coordinates,
)


LENGTHS = (3, 5, 7)
POSE_COUNT = pose_reference.POSE_COUNT
RAW_NAMES = (
    'first_hit', 'central_first', 'endpoint_first', 'endpoint_only', 'effective',
    'displacement', 'central_gap', 'area', 'normal', 'charge_opposite', 'charge_same',
)
_MARGINAL_STATS = ('mean', 'sd', 'median', 'q90')
_AREA_COMMON = (
    'available', 'axis_length', 'longitudinal_extent', 'transverse_diameter', 'axis_ratio',
    'exposed_area', 'central_exposed_area', 'first_hit_rate', 'central_first_rate',
    'endpoint_first_rate', 'endpoint_only_rate', 'effective_rate',
)
_MARGINALS = {
    'area': ('displacement', 'central_gap', 'area'),
    'normal': ('normal',),
    'charge': ('charge_opposite', 'charge_same'),
}
_GROUPED = {
    'area': ('effective', 'area'),
    'normal': ('normal',),
    'charge': ('charge_opposite', 'charge_same'),
}
FEATURE_NAMES = {
    block: (_AREA_COMMON if block == 'area' else ('charged',) if block == 'charge' else ())
    + tuple(f'{field}_{stat}' for field in fields for stat in _MARGINAL_STATS)
    + tuple(f'{group}_{field}_{stat}' for groups in pose_reference._ORIENTATION_GROUPS for group in groups
            for field in _GROUPED[block] for stat in ('mean', 'q90'))
    for block, fields in _MARGINALS.items()
}
DIMS = {block: len(names) for block, names in FEATURE_NAMES.items()}
_LAYOUT = pose_reference._POSE_LAYOUTS[4]
_LABELS = (pose_reference._SHUFFLED_LABELS, pose_reference._POSE_LABELS)
_GROUP_MASKS = tuple(tuple(labels[:, factor] == level
                           for factor, groups in enumerate(pose_reference._ORIENTATION_GROUPS)
                           for level in range(len(groups))) for labels in _LABELS)
_NORMALS = pose_reference._UNIT_NORMALS
_ATOL = pose_reference._CONTACT_ATOL
_GAP = pose_reference.GAP_TOLERANCE


class _Unavailable(Exception):
    """Expected chemical or geometric limitation of the descriptor."""


@dataclass(frozen=True)
class _Surface:
    points: np.ndarray
    normals: np.ndarray
    weights: np.ndarray
    central: np.ndarray
    charge_sign: np.ndarray
    tree: cKDTree


def _empty_vectors():
    return {**{name: np.zeros((len(LENGTHS), 2, width), dtype=np.float64) for name, width in DIMS.items()},
            'raw': np.zeros((len(LENGTHS), POSE_COUNT, len(RAW_NAMES)), dtype=np.float64)}


def _length_summary(raw):
    values = dict(zip(RAW_NAMES, raw.T))
    return {
        **{name: int(values[name].sum()) for name in RAW_NAMES[:5]},
        'no_contact': int(len(raw) - values['first_hit'].sum()),
        'area_mean': float(values['area'].mean()),
        'normal_mean': float(values['normal'].mean()),
        'charge_mean': float((values['charge_opposite'] - values['charge_same']).mean()),
        'charge_opposite_mean': float(values['charge_opposite'].mean()),
        'charge_same_mean': float(values['charge_same'].mean()),
    }


def _atom_identity(mol):
    return np.asarray([(a.GetAtomicNum(), a.GetIsotope(), a.GetFormalCharge()) for a in mol.GetAtoms()], dtype=np.int64)


def _restore_tetrahedral_tags(source, mol_h, units, index, attachment_neighbors):
    """Preserve source tag parity when open-chain seams reorder neighbors."""
    cw = Chem.ChiralType.CHI_TETRAHEDRAL_CW
    ccw = Chem.ChiralType.CHI_TETRAHEDRAL_CCW
    declared = [atom for atom in source.GetAtoms() if atom.GetChiralTag() in (cw, ccw)]
    base_by_source = {int(source_id): base_id for base_id, source_id in enumerate(index)}
    source_dummies = [atom.GetIdx() for atom in source.GetAtoms() if atom.GetAtomicNum() == 0]
    attach_left, attach_right = (base_by_source[i] for i in attachment_neighbors)
    terminal_unset = 0
    for repeat, unit in enumerate(units):
        mapped = {i: int(unit[base]) for i, base in base_by_source.items()}
        if repeat > 0:
            mapped[source_dummies[0]] = int(units[repeat - 1, attach_right])
        if repeat < len(units) - 1:
            mapped[source_dummies[1]] = int(units[repeat + 1, attach_left])
        for atom in declared:
            target = mol_h.GetAtomWithIdx(mapped[atom.GetIdx()])
            if target.HasProp('_CIPCode'):
                target.ClearProp('_CIPCode')
            observed = [neighbor.GetIdx() for neighbor in target.GetNeighbors()]
            source_order = [mapped.get(neighbor.GetIdx()) for neighbor in atom.GetNeighbors()]
            appended_h = [i for i in observed if i >= units.size]
            if None in source_order:
                ordinary_h = [neighbor for neighbor in target.GetNeighbors()
                              if neighbor.GetAtomicNum() == 1 and neighbor.GetIsotope() == 0]
                if len(ordinary_h) > 1:
                    target.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
                    terminal_unset += 1
                    continue
                if source_order.count(None) != 1 or len(appended_h) != 1:
                    raise ValueError('missing terminal H for declared tetrahedral center')
                source_order[source_order.index(None)] = appended_h.pop()
            source_order.extend(appended_h)
            if sorted(source_order) != sorted(observed):
                raise ValueError('tetrahedral neighbor identity mismatch')
            permutation = [observed.index(i) for i in source_order]
            odd = sum(a > b for a, b in combinations(permutation, 2)) % 2
            tag = atom.GetChiralTag()
            if odd:
                tag = ccw if tag == cw else cw
            target.SetChiralTag(tag)
    return terminal_unset


def _mapped_chain(smiles):
    source = Chem.MolFromSmiles(smiles)
    if source is None or source.GetNumAtoms() == 0:
        raise ValueError('invalid repeat-unit SMILES')
    mol, meta = build_periodic_multimer_mol(source, 7, close_periodic=False)
    units = np.asarray(meta['unit_atoms'])
    index = np.asarray(meta['base_atom_to_source'])
    identity = _atom_identity(mol)
    source_identity = _atom_identity(source)
    if (units.ndim != 2 or units.shape[0] != 7 or units.dtype.kind not in 'iu'
            or index.shape != (units.shape[1],) or index.dtype.kind not in 'iu'
            or not np.array_equal(np.sort(units.ravel()), np.arange(len(identity)))
            or not np.array_equal(np.sort(index), np.flatnonzero(source_identity[:, 0]))
            or not np.all(identity[units] == source_identity[index])):
        raise ValueError('open-chain atom identity or repeat map mismatch')
    if len(Chem.GetMolFrags(mol)) != 1:
        raise _Unavailable('disconnected_open_chain')
    mol_h = Chem.AddHs(mol)
    explicit = _atom_identity(mol_h)
    if (not np.array_equal(explicit[:len(identity)], identity)
            or not np.all(explicit[len(identity):] == [1, 0, 0])
            or any(a.GetNumImplicitHs() for a in mol_h.GetAtoms())):
        raise ValueError('AddHs changed open-chain atom identity or left implicit H')
    offsets = np.empty(len(identity), dtype=np.int64)
    offsets[units] = (np.arange(7) - 3)[:, None]
    heavy = np.flatnonzero(identity[:, 0] > 1)
    if len(heavy) == 0:
        raise ValueError('repeat unit contains no heavy atoms')
    tetrahedral_unset = _restore_tetrahedral_tags(source, mol_h, units, index, meta['source_attachment_neighbors'])
    terminal_unset = len(meta['terminal_stereo_unset']) + tetrahedral_unset
    return mol, mol_h, heavy, identity[heavy, 0], offsets[heavy], terminal_unset


def _positions(mol, conf_id):
    conformer = mol.GetConformer(conf_id)
    xyz = np.asarray(conformer.GetPositions(), dtype=np.float64)
    if xyz.shape != (mol.GetNumAtoms(), 3) or not conformer.Is3D():
        raise ValueError('malformed ETKDG conformer')
    if not np.isfinite(xyz).all():
        raise FloatingPointError('nonfinite conformer coordinates')
    return xyz


def _embed(mol, mol_h, seed, diagnostics):
    mol_h = Chem.Mol(mol_h)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.useRandomCoords = True
    params.enforceChirality = True
    params.numThreads = 1
    params.maxIterations = 10
    params.timeout = 60
    params.trackFailures = True
    conf_id = AllChem.EmbedMolecule(mol_h, params)
    diagnostics['embed_failure_counts'] = [int(value) for value in params.GetFailureCounts()]
    if conf_id < 0:
        raise _Unavailable('embed_failed')
    _positions(mol_h, conf_id)
    properties = AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant='MMFF94')
    if properties is None:
        diagnostics['mmff'] = -1
        raise _Unavailable('mmff_unavailable')
    ff = AllChem.MMFFGetMoleculeForceField(mol_h, properties, confId=conf_id)
    if ff is None:
        diagnostics['mmff'] = -1
        raise _Unavailable('mmff_unavailable')
    diagnostics['mmff'] = int(ff.Minimize(maxIts=200))
    xyz = _positions(mol_h, conf_id)
    if diagnostics['mmff'] not in (0, 1):
        raise ValueError(f"unexpected MMFF94 status {diagnostics['mmff']}")
    energy = float(ff.CalcEnergy())
    if not np.isfinite(energy):
        raise FloatingPointError('nonfinite MMFF94 energy')
    diagnostics['mmff_energy_kcal_per_mol'] = energy
    try:
        diagnostics['double_bond_stereo_checked'] = audit_double_bond_stereo_coordinates(mol, xyz[:mol.GetNumAtoms()])
        diagnostics['tetrahedral_stereo_checked'] = audit_tetrahedral_stereo_coordinates(mol_h, xyz)
    except _ExpectedGeometryFailure as exc:
        if not str(exc).startswith(('STEREO_', 'TETRAHEDRAL_STEREO_')):
            raise
        diagnostics['stereo_reason'] = str(exc)
        raise _Unavailable('stereo_mismatch') from exc
    return xyz


def _charge_sign(mol_h, heavy, offsets, diagnostics):
    try:
        rdPartialCharges.ComputeGasteigerCharges(mol_h, nIter=12, throwOnParamFailure=True)
    except (RuntimeError, ValueError) as exc:
        if 'No Gasteiger Partial Charge parameters' not in str(exc):
            raise
        diagnostics.update(charge_status='missing_gasteiger_parameters', charge_reason=str(exc))
        return np.zeros(len(heavy), dtype=np.int8)
    charges = np.asarray([float(atom.GetProp('_GasteigerCharge')) for atom in mol_h.GetAtoms()])
    if not np.isfinite(charges).all():
        raise FloatingPointError('nonfinite Gasteiger charges')
    diagnostics.update(charged=True, charge_status='ok')
    return np.where(offsets == 0, np.sign(charges[heavy]), 0).astype(np.int8)


def _canonical_frame(xyz, numbers, offsets, signs):
    """Get a proper frame and offset scale using only the middle three units."""
    middle = np.abs(offsets) <= 1
    xyz = xyz - pose_reference._centroid(xyz[offsets == 0])
    axis = pose_reference._centroid(xyz[offsets == 1]) - pose_reference._centroid(xyz[offsets == -1])
    axis_length = float(np.linalg.norm(axis))
    scale = max(1.0, float(np.max(np.linalg.norm(xyz[middle], axis=1))))
    if not np.isfinite(axis_length) or not np.isfinite(scale):
        raise FloatingPointError('nonfinite central frame')
    if axis_length <= 1e-8 * scale:
        raise _Unavailable('degenerate_chain_axis')

    axis /= axis_length
    along = xyz @ axis
    transverse = xyz - along[:, None] * axis
    radial = np.linalg.norm(transverse, axis=1)
    max_radial = radial[middle].max()
    collinear = bool(max_radial <= 1e-9 * scale)
    if collinear and np.any(radial > 1e-9 * scale):
        raise _Unavailable('degenerate_chain_phase')
    anchors = [-1] if collinear else np.flatnonzero(middle & (radial >= max_radial - 1e-10 * scale))
    best_key, tied_frames = None, []
    for sign in (-1, 1):
        signed_offsets = sign * offsets
        for anchor in anchors:
            if collinear:
                points = np.column_stack((np.zeros((len(xyz), 2)), sign * along))
            else:
                xaxis = transverse[anchor] / radial[anchor]
                yaxis = np.cross(sign * axis, xaxis)
                points = np.column_stack((xyz @ xaxis, xyz @ yaxis, sign * along))
            points = np.round(points, decimals=pose_reference._COORD_DECIMALS)
            order = np.lexsort((points[:, 2], points[:, 1], points[:, 0], numbers, signed_offsets))
            central_order = order[middle[order]]
            table = np.column_stack((signed_offsets, numbers, points))
            key = tuple(table[central_order].ravel())
            if best_key is None or key < best_key:
                best_key, tied_frames = key, [(order, points, signed_offsets, table[order])]
            elif key == best_key:
                tied_frames.append((order, points, signed_offsets, table[order]))

    order, points, signed_offsets, table = tied_frames[0]
    if any(not np.array_equal(table, candidate[3]) for candidate in tied_frames[1:]):
        raise _Unavailable('degenerate_chain_phase')
    points = points[order]
    if not np.isfinite(points).all() or len(np.unique(points, axis=0)) != len(points):
        raise FloatingPointError('nonfinite or coincident canonical atom centers')
    return points, numbers[order], signed_offsets[order], signs[order], axis_length, collinear


def _surfaces(xyz, radii, offsets, signs):
    """Sample each sphere once, retaining its exposure in each nested crop."""
    atom_tree = cKDTree(xyz)
    neighbors = atom_tree.query_ball_point(xyz, radii + radii.max())
    columns = [([], [], [], [], []) for _ in LENGTHS]
    for i, candidates in enumerate(neighbors):
        candidates = np.asarray(candidates, dtype=np.int64)
        candidates = candidates[candidates != i]
        delta = xyz[candidates] - xyz[i]
        dist2 = np.einsum('ij,ij->i', delta, delta)
        overlap = dist2 < (radii[i] + radii[candidates]) ** 2
        candidates, delta, dist2 = candidates[overlap], delta[overlap], dist2[overlap]
        cutoff = (radii[i] ** 2 + dist2 - radii[candidates] ** 2) / (2 * radii[i])
        buried = _NORMALS @ delta.T > cutoff + 1e-12
        for span, (points, normals, weights, central, charges) in zip(LENGTHS, columns):
            if abs(offsets[i]) > span // 2:
                continue
            exposed = _NORMALS[~buried[:, np.abs(offsets[candidates]) <= span // 2].any(axis=1)]
            points.append(xyz[i] + radii[i] * exposed)
            normals.append(exposed)
            weights.append(np.full(len(exposed), 4 * math.pi * radii[i] ** 2 / len(_NORMALS)))
            central.append(np.full(len(exposed), offsets[i] == 0, dtype=bool))
            charges.append(np.full(len(exposed), signs[i], dtype=np.int8))
    result = []
    for parts in columns:
        points, normals, weights, central, charges = (np.concatenate(field) for field in parts)
        if len(points) == 0:
            raise FloatingPointError('empty van der Waals ball-union surface')
        result.append(_Surface(points, normals, weights, central, charges, cKDTree(points)))
    return result


def _first_contacts(left, right, direction, radius_sum, windows, central):
    """Find the first touching pose of each crop along the same incoming ray."""
    # Approach directions are signed Cartesian unit vectors in the fixed layout.
    axis = int(np.argmax(np.abs(direction)))
    transverse_axes = [dim for dim in range(3) if dim != axis]
    parallel = (right[None, :, axis] - left[:, None, axis]) * direction[axis]
    u, v = transverse_axes
    perpendicular2 = (right[None, :, u] - left[:, None, u]) ** 2 + (right[None, :, v] - left[:, None, v]) ** 2
    root2 = radius_sum ** 2 - perpendicular2
    far_roots = -parallel + np.sqrt(np.maximum(root2, 0.0))
    far_roots[root2 < -1e-12] = -np.inf
    central_radii = radius_sum[central, central]
    for window in windows:
        far = float(far_roots[window, window].max())
        hit = far >= -_ATOL
        displacement = max(0.0, far) if hit else 0.0
        gaps = np.sqrt(perpendicular2[window, window] + (parallel[window, window] + displacement) ** 2)
        min_gap = float((gaps - radius_sum[window, window]).min())
        if min_gap < -_ATOL or (hit and min_gap > _ATOL):
            raise FloatingPointError(f'inconsistent first contact: minimum gap {min_gap}')
        central_gaps = np.sqrt(perpendicular2[central, central] + (parallel[central, central] + displacement) ** 2)
        central_gap = max(0.0, float((central_gaps - central_radii).min()))
        yield hit, displacement, central_gap


def _directional_score(surface, indices, rotation, translation):
    """Score sampled patch areas after mapping the query to the target frame."""
    points = surface.points[indices] @ rotation + translation
    distances, neighbors = surface.tree.query(points, distance_upper_bound=_GAP + _ATOL)
    near = np.isfinite(distances)
    near[near] = surface.central[neighbors[near]]
    query, target = indices[near], neighbors[near]
    normals = surface.normals[query] @ rotation
    facing = np.clip(-np.einsum('ij,ij->i', normals, surface.normals[target]), 0.0, 1.0)
    weights = surface.weights[query]
    polarity = surface.charge_sign[query] * surface.charge_sign[target]
    return np.array([weights.sum(), weights @ facing, weights[polarity < 0].sum(), weights[polarity > 0].sum()])


def _bidirectional_score(surface, indices, left, right, shift, area):
    in_right = left.T @ right
    lr = _directional_score(surface, indices, in_right, -shift @ right)
    rl = _directional_score(surface, indices, in_right.T, shift @ left)
    return (lr + rl) / (2 * area)


def _summarize(vectors, index, raw, geometry, charged):
    fields = dict(zip(RAW_NAMES, raw.T))
    common = {
        'area': [1.0, *geometry, *(fields[name].mean() for name in RAW_NAMES[:5])],
        'normal': [],
        'charge': [1.0],
    }
    for block in DIMS:
        if block == 'charge' and not charged:
            continue
        marginal = [value for name in _MARGINALS[block] for value in pose_reference._distribution(fields[name])]
        for match, masks in enumerate(_GROUP_MASKS):
            conditional = []
            for mask in masks:
                for name in _GROUPED[block]:
                    values = fields[name][mask]
                    conditional.extend((values.mean(), pose_reference._upper_quantile(values)))
            vectors[block][index, match] = [*common[block], *marginal, *conditional]


def _measure(xyz, numbers, offsets, signs, vectors, diagnostics):
    xyz, numbers, offsets, signs, axis_length, collinear = _canonical_frame(xyz, numbers, offsets, signs)
    radii = pose_reference._VDW_RADII[numbers]
    if not np.isfinite(radii).all() or np.any(radii <= 0):
        raise ValueError('invalid van der Waals radii')
    surfaces = _surfaces(xyz, radii, offsets, signs)
    windows = [slice(np.searchsorted(offsets, -(span // 2)), np.searchsorted(offsets, span // 2, side='right'))
               for span in LENGTHS]
    central = slice(np.searchsorted(offsets, 0), np.searchsorted(offsets, 0, side='right'))
    central_samples = [np.flatnonzero(surface.central) for surface in surfaces]
    central_areas = [float(surface.weights[indices].sum()) for surface, indices in zip(surfaces, central_samples)]
    poses, representatives, _ = _LAYOUT
    radius_sum = radii[:, None] + radii[None, :]
    raw = vectors['raw']
    for pose, ((left, right, approach, axial), representative) in enumerate(zip(poses, representatives)):
        if representative != pose:
            raw[:, pose] = raw[:, representative]
            continue
        shift = axial * axis_length
        first = _first_contacts(xyz @ left.T, xyz @ right.T + shift, approach, radius_sum, windows, central)
        for i, (hit, displacement, gap) in enumerate(first):
            central_first = hit and gap <= _ATOL
            endpoint_first = hit and not central_first
            score = np.zeros(4)
            if hit and gap <= _GAP + _ATOL and central_areas[i] > 0:
                score = _bidirectional_score(surfaces[i], central_samples[i], left, right,
                                             shift + displacement * approach, central_areas[i])
            effective = score[0] > 0
            raw[i, pose] = (hit, central_first, endpoint_first, endpoint_first and not effective,
                            effective, displacement, gap, *score)

    fields = dict(zip(RAW_NAMES, raw.transpose(2, 0, 1)))
    delta = np.diff(fields['displacement'], axis=0)
    if (not np.isfinite(raw).all() or np.any(fields['normal'] > fields['area'] + 1e-12)
            or np.any(fields['charge_opposite'] + fields['charge_same'] > fields['area'] + 1e-12)
            or np.any(fields['area'] > 1.0 + 1e-12) or np.any(delta < -_ATOL)
            or np.any(np.diff(fields['first_hit'], axis=0) < 0) or np.any(np.diff(central_areas) > 1e-10)):
        raise FloatingPointError('surface scoring or nested first-contact invariant failed')

    diagnostics.update(axis_length=axis_length, axially_collinear=collinear,
                       unique_relative_poses=len(set(representatives)))
    for i, (span, window, surface, area) in enumerate(zip(LENGTHS, windows, surfaces, central_areas)):
        points, atom_radii = xyz[window], radii[window]
        extent = float((points[:, 2] + atom_radii).max() - (points[:, 2] - atom_radii).min())
        diameter = 2 * float((np.linalg.norm(points[:, :2], axis=1) + atom_radii).max())
        total_area = float(surface.weights.sum())
        geometry = axis_length, extent, diameter, extent / diameter, total_area, area
        _summarize(vectors, i, raw[i], geometry, diagnostics['charged'])
        summary = _length_summary(raw[i])
        summary.update(central_surface_available=bool(area > 0), central_exposed_area=area,
                       central_exposed_points=len(central_samples[i]), exposed_area=total_area)
        if i:
            summary['new_hits_vs_shorter'] = int(np.count_nonzero(fields['first_hit'][i] > fields['first_hit'][i - 1]))
            earlier = (delta[i - 1] > _ATOL) & fields['first_hit'][i - 1].astype(bool)
            summary['earlier_hits_vs_shorter'] = int(np.count_nonzero(earlier))
        diagnostics['lengths'][str(span)] = summary


def generate(smiles, key):
    """Return 3/5/7 feature blocks (shuffled, matched) plus raw pose evidence.

    Raw shape is (3, 96, len(RAW_NAMES)). Endpoint-first counts hits without
    simultaneous central-to-central touching. Endpoint-only also requires
    zero sampled central contact. A miss uses the central gap at zero lateral
    displacement. The charge mean is opposite-minus-same patch area fraction.
    """
    if not isinstance(smiles, str) or not isinstance(key, str) or sha256(smiles.encode()).hexdigest() != key:
        raise ValueError('normalized SMILES/sample key mismatch')
    seed = (int.from_bytes(sha256(('contactph-r1:' + key).encode()).digest()[:4], 'big') & 0x7fffffff) or 1
    vectors = _empty_vectors()
    diagnostics = dict(key=key, available=False, charged=False, charge_status='not_computed',
                       status='not_computed', seed=seed, mmff=None, pose_count=0,
                       lengths={str(span): {**_length_summary(vectors['raw'][i]), 'no_contact': 0}
                                for i, span in enumerate(LENGTHS)})
    try:
        mol, mol_h, heavy, numbers, offsets, terminal_stereo = _mapped_chain(smiles)
        diagnostics['terminal_stereo_unset'] = terminal_stereo
        xyz = _embed(mol, mol_h, seed, diagnostics)
        signs = _charge_sign(mol_h, heavy, offsets, diagnostics)
        _measure(xyz[heavy], numbers, offsets, signs, vectors, diagnostics)
    except _Unavailable as exc:
        diagnostics.update(status=str(exc), charged=False)
        return vectors, diagnostics
    diagnostics.update(available=True, status='ok' if diagnostics['mmff'] == 0 else 'ok_mmff_nonconverged',
                       pose_count=len(LENGTHS) * POSE_COUNT)
    return vectors, diagnostics
