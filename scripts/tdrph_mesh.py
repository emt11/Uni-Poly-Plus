"""Paired electrostatic surface geometry for a frozen open Trimer.

The reference surface is the outer boundary of probe-inflated central atomic
balls. Neighbor visibility is a local collision test on that same mesh.
Potentials use only central atomic charges from the original full Trimer.
Changing the step, probe, or all input coordinates enables sensitivity checks.
"""

from itertools import permutations, product
import math

import numpy as np
from rdkit import Chem
from scipy import ndimage
from scipy.spatial.distance import cdist


_CORNERS = np.array(list(product((0, 1), repeat=3)), dtype=np.int64)
_TETS = tuple((0, axes[0], axes[0] + axes[1], 7) for axes in permutations((4, 2, 1)))
_MAX_GRID_POINTS = 16_000_000
_BATCH = 2048
_SHIFT_BLOCKS = 8
_SWAP_AREA_TOLERANCE = .35
_TABLE = Chem.GetPeriodicTable()
_RADII = np.asarray([0.0] + [_TABLE.GetRvdw(z) for z in range(1, 119)], dtype=np.float64)


def _tetrahedron_cases(tet):
    """Edges of outward-oriented triangles for the 14 nontrivial sign patterns."""
    corners = _CORNERS[list(tet)]
    cases = {}
    for code in range(1, 15):
        inside = [i for i in range(4) if code & (1 << i)]
        outside = [i for i in range(4) if not code & (1 << i)]
        crossing = [(i, j) for i in inside for j in outside]
        triangles = [(0, 1, 2)] if len(crossing) == 3 else [(0, 1, 2), (1, 3, 2)]
        toward_outside = corners[outside].mean(axis=0) - corners[inside].mean(axis=0)
        midpoint = (corners[[i for i, _ in crossing]] + corners[[j for _, j in crossing]]) / 2
        oriented = []
        for a, b, c in triangles:
            if np.cross(midpoint[b] - midpoint[a], midpoint[c] - midpoint[a]) @ toward_outside < 0:
                b, c = c, b
            oriented.append([crossing[a], crossing[b], crossing[c]])
        cases[code] = np.asarray(oriented, dtype=np.int64)
    return cases


_CASES = tuple(_tetrahedron_cases(tet) for tet in _TETS)
_CONNECTIVITY = np.zeros((3, 3, 3), dtype=bool)
_CONNECTIVITY[1, 1, 1] = True
for _offset in _CORNERS[1:]:
    _CONNECTIVITY[tuple(1 + _offset)] = True
    _CONNECTIVITY[tuple(1 - _offset)] = True


def _inputs(chain):
    xyz = np.asarray(chain['xyz'], dtype=np.float64)
    z, offsets, heavy, bonds = (np.asarray(chain[key]) for key in ('z', 'offset', 'heavy', 'bonds'))
    if (z.ndim != 1 or z.dtype.kind not in 'iu' or not np.all((z >= 1) & (z <= 118))
            or xyz.shape != (len(z), 3)
            or offsets.shape != z.shape or offsets.dtype.kind not in 'iu'
            or not np.array_equal(np.unique(offsets), (-1, 0, 1))
            or heavy.dtype.kind not in 'iu' or not np.array_equal(heavy, np.flatnonzero(z > 1))):
        raise ValueError('invalid CHAINMAP atom or repeat identity')
    if not np.isfinite(xyz).all():
        raise FloatingPointError('nonfinite CHAINMAP positions')
    if (bonds.ndim != 2 or bonds.shape[1] < 2 or bonds.dtype.kind not in 'iu'
            or np.any(bonds[:, :2] < 0) or np.any(bonds[:, :2] >= len(heavy))
            or np.any(bonds[:, 0] >= bonds[:, 1])
            or len(np.unique(bonds[:, :2], axis=0)) != len(bonds)):
        raise ValueError('invalid CHAINMAP heavy bond map')
    links = heavy[bonds[:, :2]]
    link_offsets = offsets[links]
    crossing = link_offsets[:, 0] != link_offsets[:, 1]
    if np.any(crossing & ~np.any(link_offsets == 0, axis=1)):
        raise ValueError('open Trimer contains a nonadjacent repeat bond')
    seam = np.unique(links[crossing][link_offsets[crossing] != 0])
    return xyz, z, offsets, seam


def _signed_grid(xyz, radii, step):
    margin = 2 * step
    lower = (xyz - radii[:, None]).min(axis=0) - margin
    upper = (xyz + radii[:, None]).max(axis=0) + margin
    sizes = np.ceil((upper - lower) / step)
    if not np.isfinite(sizes).all() or np.any(sizes >= _MAX_GRID_POINTS):
        raise ValueError('invalid or excessive surface grid dimensions')
    shape = tuple(sizes.astype(np.int64) + 1)
    if math.prod(shape) > _MAX_GRID_POINTS:
        raise ValueError(f'surface grid exceeds {_MAX_GRID_POINTS} vertices: {shape}')

    # Truncation only affects distances too far to participate in a zero-level cell.
    halo = 2 * math.sqrt(3) * step
    field = np.full(shape, halo, dtype=np.float64)
    axes = [start + step * np.arange(n) for start, n in zip(lower, shape)]
    for center, radius in zip(xyz, radii):
        low = np.floor((center - radius - halo - lower) / step).astype(np.int64)
        high = np.ceil((center + radius + halo - lower) / step).astype(np.int64) + 1
        selection = tuple(slice(int(a), int(b)) for a, b in zip(np.maximum(0, low), np.minimum(shape, high)))
        x, y, z = [(axis[part] - value)**2 for axis, part, value in zip(axes, selection, center)]
        local = np.sqrt(x[:, None, None] + y[None, :, None] + z[None, None, :]) - radius
        np.minimum(field[selection], local, out=field[selection])
    # Snap before triangulation so adjacent cells agree on near-lattice roots.
    field[np.abs(field) < 1e-7 * step] = 0.0
    return field, lower


def _remove_cavities(field):
    """Classify solvent connectivity with the same edges as the tetrahedra."""
    solvent = field >= 0
    boundary = np.zeros(field.shape, dtype=bool)
    boundary[0, 0, 0] = True
    exterior = ndimage.binary_propagation(boundary, structure=_CONNECTIVITY, mask=solvent)
    cavity = solvent & ~exterior
    count = int(np.count_nonzero(cavity))
    # Positive vertices connected to the exterior have no tetrahedral edge to
    # any cavity vertex, so filling cavities leaves outer edge crossings intact.
    field[cavity] = -1.0
    return count


def _mesh(field, origin, step):
    shape = field.shape
    strides = np.array([shape[1] * shape[2], shape[2], 1], dtype=np.int64)
    cube_code = np.zeros(tuple(n - 1 for n in shape), dtype=np.uint8)
    for corner, (a, b, c) in enumerate(_CORNERS):
        section = field[a:a + shape[0] - 1, b:b + shape[1] - 1, c:c + shape[2] - 1]
        cube_code |= (section < 0).astype(np.uint8) << corner
    cells = np.argwhere((cube_code > 0) & (cube_code < 255))
    if not len(cells):
        raise FloatingPointError('no cells intersect the molecular surface')
    ids = cells @ strides
    flat = field.ravel()
    corners = ids[:, None] + (_CORNERS @ strides)
    segments = []
    for tet, cases in zip(_TETS, _CASES):
        tetrahedra = corners[:, tet]
        signs = flat[tetrahedra] < 0
        codes = signs @ np.array([1, 2, 4, 8], dtype=np.uint8)
        for code, crossing in cases.items():
            selected = tetrahedra[codes == code]
            if len(selected):
                segments.append(selected[:, crossing].reshape(-1, 3, 2))
    pairs = np.sort(np.concatenate(segments).reshape(-1, 2), axis=1)

    # Weld edge roots at exact lattice points even when several edges reach them.
    for endpoint in range(2):
        zero = flat[pairs[:, endpoint]] == 0
        pairs[zero] = pairs[zero, endpoint][:, None]
    unique, inverse = np.unique(pairs, axis=0, return_inverse=True)
    start, end = unique.T
    r0 = np.column_stack(np.unravel_index(start, shape))
    r1 = np.column_stack(np.unravel_index(end, shape))
    fractions = np.zeros(len(start), dtype=np.float64)
    different = start != end
    fractions[different] = flat[start[different]] / (flat[start[different]] - flat[end[different]])
    xyz = origin + step * (r0 + fractions[:, None] * (r1 - r0))
    faces = inverse.reshape(-1, 3)
    _, keep = np.unique(np.sort(faces, axis=1), return_index=True, axis=0)
    faces = faces[keep]
    a, b, c = xyz[faces].transpose(1, 0, 2)
    area = .5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    # A tiny positive triangle is still part of the surface. Removing it makes
    # a hole and introduces an artificial angle deficit in the curvature control.
    good = area > 0.
    faces, triangle_area = faces[good], area[good]
    if not len(faces):
        raise FloatingPointError('degenerate molecular surface mesh')
    used, inverse = np.unique(faces.ravel(), return_inverse=True)
    faces = inverse.reshape(-1, 3).astype(np.int64, copy=False)
    edge_endpoints = np.concatenate((faces[:, [0, 1]], faces[:, [0, 2]], faces[:, [1, 2]]))
    edges, incidence = np.unique(np.sort(edge_endpoints, axis=1), axis=0, return_counts=True)
    if not np.all(incidence == 2):
        raise ValueError('nonclosed central molecular surface')
    vertex_area = np.bincount(faces.ravel(), weights=np.repeat(triangle_area / 3, 3), minlength=len(used))
    return xyz[used], faces, edges, vertex_area


def _batches(count):
    for start in range(0, count, _BATCH):
        yield slice(start, min(start + _BATCH, count))


def _nearest_central(points, center, radii):
    owner = np.empty(len(points), dtype=np.int64)
    for chunk in _batches(len(points)):
        distances = cdist(points[chunk], center)
        owner[chunk] = np.argmin(distances - radii, axis=1)
    return owner


def _charge_exchange(z, area, charges):
    """Pair nearest-area atoms within each element, using reference exposure."""
    partner = np.arange(len(z), dtype=np.int64)
    max_relative_area_difference = 0.0
    for element in np.unique(z):
        candidates = np.flatnonzero(z == element)
        ordered = candidates[np.argsort(area[candidates], kind='stable')]
        i = 0
        while i + 1 < len(ordered):
            a, b = ordered[i:i + 2]
            relative = float((area[b] - area[a]) / max(area[b], 1e-12))
            if relative <= _SWAP_AREA_TOLERANCE:
                partner[a], partner[b] = b, a
                max_relative_area_difference = max(max_relative_area_difference, relative)
                i += 2
            else:
                i += 1
    changed = np.abs(charges[partner] - charges) > 1e-12
    return partner, {
        'paired_atoms': int(np.count_nonzero(partner != np.arange(len(z)))),
        'changed_atoms': int(np.count_nonzero(changed)),
        'changed_atom_fraction': float(changed.mean()),
        'changed_owner_area_fraction': float(area[changed].sum() / area.sum()),
        'max_relative_area_difference': max_relative_area_difference,
    }


def _potential(points, center, charges, partner):
    fields = np.empty((len(points), 2), dtype=np.float64)
    for chunk in _batches(len(points)):
        d = cdist(points[chunk], center)
        if np.any(d <= 0):
            raise FloatingPointError('surface point coincides with a central atom')
        inverse = np.reciprocal(d)
        fields[chunk, 0] = np.einsum('ij,j->i', inverse, charges)
        fields[chunk, 1] = np.einsum('ij,j->i', inverse, charges[partner])
    return fields.T


def _gap(points, xyz, radii):
    gap = np.empty(len(points), dtype=np.float64)
    for chunk in _batches(len(points)):
        gap[chunk] = np.min(cdist(points[chunk], xyz) - radii, axis=1)
    return gap


def _spatial_order(points):
    """Localize the surface into ordered areas using a Morton traversal."""
    bits = 10
    size = 1 << bits
    low = points.min(axis=0)
    span = np.ptp(points, axis=0).max()
    if not span > 0:
        raise FloatingPointError('zero extent of molecular surface')
    cells = np.floor((size - 1) * (points - low) / span).astype(np.int64)
    code = np.zeros(len(points), dtype=np.int64)
    for k in range(bits):
        for dim in range(3):
            code |= ((cells[:, dim] >> k) & 1) << (3 * k + dim)
    return np.lexsort((points[:, 2], points[:, 1], points[:, 0], code))


def _shift_field(points, area, field):
    """Move four of eight equal-area blocks, preserving integrated potential."""
    order = _spatial_order(points)
    weight = area[order].astype(np.longdouble)
    density = field[order].astype(np.longdouble)
    bounds = np.r_[np.longdouble(0), np.cumsum(weight)]
    integral = np.r_[np.longdouble(0), np.cumsum(weight * density)]
    total = bounds[-1]
    shift = (_SHIFT_BLOCKS // 2) / _SHIFT_BLOCKS
    query = bounds + shift * total
    wrap = query >= total
    wrapped = query - total * wrap
    source = np.minimum(np.searchsorted(bounds, wrapped, side='right') - 1, len(weight) - 1)
    integral_at_query = integral[source] + (wrapped - bounds[source]) * density[source] + wrap * integral[-1]
    shifted = np.empty_like(field)
    shifted[order] = np.diff(integral_at_query) / weight
    return shifted


def _weighted_quantiles(values, weights, fractions):
    order = np.argsort(values, kind='stable')
    cumulative = np.cumsum(weights[order])
    return values[order[np.searchsorted(cumulative, np.asarray(fractions) * cumulative[-1])]]


def _field_stats(field, area, gradient, length):
    quantiles = _weighted_quantiles(field, area, [.05, .25, .50, .75, .95])
    return {
        'weighted_mean': float(np.average(field, weights=area)),
        'weighted_abs_mean': float(np.average(np.abs(field), weights=area)),
        'weighted_quantiles': quantiles.tolist(),
        'positive_area_fraction': float(area[field > 0].sum() / area.sum()),
        'negative_area_fraction': float(area[field < 0].sum() / area.sum()),
        'edge_gradient_mean': float(np.average(gradient, weights=length)),
        'edge_gradient_q90': float(_weighted_quantiles(gradient, length, [.90])[0]),
    }


def _changed_field(original, control, area, before, after):
    difference = np.abs(control - original)
    return {
        'changed_area_fraction': float(area[difference > 1e-12].sum() / area.sum()),
        'weighted_abs_difference': float(np.average(difference, weights=area)),
        'weighted_mean_delta': after['weighted_mean'] - before['weighted_mean'],
        'positive_area_fraction_delta': after['positive_area_fraction'] - before['positive_area_fraction'],
        'max_weighted_quantile_delta': float(np.max(np.abs(np.asarray(after['weighted_quantiles'])
                                                           - before['weighted_quantiles']))),
        'edge_gradient_mean_delta': after['edge_gradient_mean'] - before['edge_gradient_mean'],
    }


def _reference(xyz, z, offsets, step, probe):
    central = np.flatnonzero(offsets == 0)
    anchor = xyz[central].mean(axis=0)
    xyz = xyz - anchor
    radii = _RADII[z] + probe
    if not np.isfinite(radii).all() or np.any(radii <= 0):
        raise ValueError('invalid probe-inflated van der Waals radii')
    signed, origin = _signed_grid(xyz[central], radii[central], step)
    cavity_points = _remove_cavities(signed)
    points, faces, edges, area = _mesh(signed, origin, step)
    grid = dict(grid_shape=[int(n) for n in signed.shape], cavity_grid_points=cavity_points)
    owner_local = _nearest_central(points, xyz[central], radii[central])
    surface = dict(xyz=points + anchor, faces=faces, edges=edges, area=area, owner=central[owner_local])
    return surface, xyz, points, central, radii, owner_local, grid


def _parameters(step, probe):
    step, probe = float(step), float(probe)
    if not np.isfinite([step, probe]).all() or step <= 0 or probe < 0:
        raise ValueError('step must be positive and probe must be nonnegative')
    return step, probe


def geometric(chain, step=.50):
    """Return the outer central van der Waals surface without a probe or charges."""
    step, probe = _parameters(step, 0.)
    xyz, z, offsets, _ = _inputs(chain)
    surface, *_ = _reference(xyz, z, offsets, step, probe)
    return surface


def build(chain, q, step=.50, probe=1.4):
    """Return a shared mesh and three fields from CHAINMAP arrays and full q.

    Edges are unique, sorted undirected vertex pairs. Areas lump one third of
    each incident triangle at its vertices. The nearest inflated central
    sphere supplies owner (a full-input atom index, possibly H) and z. Gap is
    the minimum signed distance to every inflated side atom. Visibility uses
    the sign of gap. Keep excludes coverage by directly cross-bonded side
    heavy atoms, without conditioning the visibility mask. seam_gap is empty
    if there are no such links. Fields omit the common Coulomb constant.
    """
    step, probe = _parameters(step, probe)
    xyz, z, offsets, seam = _inputs(chain)
    q = np.asarray(q, dtype=np.float64)
    if q.shape != z.shape:
        raise ValueError('invalid zero-field charge atom identity')
    if not np.isfinite(q).all():
        raise FloatingPointError('nonfinite zero-field charges')
    surface, xyz, points, central, radii, owner_local, grid = _reference(xyz, z, offsets, step, probe)
    area, faces, edges, owner = (surface[name] for name in ('area', 'faces', 'edges', 'owner'))
    exposure = np.bincount(owner_local, weights=area, minlength=len(central))
    partner, exchange = _charge_exchange(z[central], exposure, q[central])
    field, swapped = _potential(points, xyz[central], q[central], partner)
    shifted = _shift_field(points, area, field)

    left, right = offsets == -1, offsets == 1
    g_left = _gap(points, xyz[left], radii[left])
    g_right = _gap(points, xyz[right], radii[right])
    gap = np.minimum(g_left, g_right)
    visible = gap >= 0
    seam_gap = _gap(points, xyz[seam], radii[seam]) if len(seam) else np.empty(0, dtype=np.float64)
    keep = seam_gap >= 0 if len(seam) else np.ones(len(points), dtype=bool)

    i, j = edges.T
    length = np.linalg.norm(points[i] - points[j], axis=1)
    if np.any(length <= 0):
        raise FloatingPointError('zero-length molecular surface edge')
    gradients = [np.abs(values[i] - values[j]) / length for values in (field, swapped, shifted)]
    if not all(np.isfinite(values).all() for values in (field, swapped, shifted, area, gap, *gradients)):
        raise FloatingPointError('nonfinite surface distances or potentials')
    true_stats, swap_stats, shift_stats = (_field_stats(values, area, gradient, length)
                                           for values, gradient in zip((field, swapped, shifted), gradients))
    diagnostics = {
        'step': step, 'probe': probe, **grid,
        'vertices': len(points), 'faces': len(faces), 'edges': len(edges), 'central_atoms': len(central),
        'seam_neighbors': seam.tolist(), 'area_total': float(area.sum()), 'area_keep': float(area[keep].sum()),
        'area_visible': float(area[visible].sum()), 'area_visible_and_keep': float(area[visible & keep].sum()),
        'area_left_occluded': float(area[g_left < 0].sum()), 'area_right_occluded': float(area[g_right < 0].sum()),
        'central_net_charge': float(q[central].sum()), 'empty_keep': bool(not keep.any()),
        'field': true_stats, 'swapped': swap_stats, 'shifted': shift_stats,
        'exchange': {**exchange, **_changed_field(field, swapped, area, true_stats, swap_stats)},
        'shift': {
            'blocks': _SHIFT_BLOCKS, 'displacement_blocks': _SHIFT_BLOCKS // 2,
            **_changed_field(field, shifted, area, true_stats, shift_stats),
        },
    }
    charge_permutation = np.arange(len(xyz), dtype=np.int64)
    charge_permutation[central] = central[partner]
    return dict(
        **surface, keep=keep, visible=visible,
        field=field, swapped=swapped, shifted=shifted, z=z[owner],
        gap=gap, g_left=g_left, g_right=g_right, seam_gap=seam_gap, charge_permutation=charge_permutation,
        edge_gradient=gradients[0], swapped_edge_gradient=gradients[1], shifted_edge_gradient=gradients[2],
        diagnostics=diagnostics,
    )
