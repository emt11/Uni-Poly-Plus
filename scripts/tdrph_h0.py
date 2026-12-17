"""Paired surface H0 ranks and fixed merge-forest descriptors for TDRPH."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


_LEVELS = 8
_QUANTILES = np.arange(_LEVELS - 1, 0, -1) / _LEVELS
_HIGH, _LOW = np.triu_indices(_LEVELS)
_WIDTH = 12
SHAPES = {
    'ordinary': (6 + 2 * _LEVELS * (1 + 2 * _WIDTH),),
    'barcode': (2 * len(_HIGH) * 2,),
    'diagonal': (2 * _LEVELS * 2,),
    'rank': (2 * len(_HIGH) * 2,),
    'route': (2, 2 * 4 * 2 * _WIDTH),
}


def _divide(a, b):
    return np.divide(a, b, out=np.zeros(np.broadcast_shapes(np.shape(a), np.shape(b))), where=b != 0)


@dataclass
class _Surface:
    graph: csr_matrix
    edges: np.ndarray
    lengths: np.ndarray
    area: np.ndarray
    elements: np.ndarray
    owners: np.ndarray
    reference: np.ndarray
    visible: np.ndarray
    owner_count: int
    reference_area: float
    reference_vertices: int
    reference_owners: int

    def describe(self, labels, count, field):
        """Pool each group using its own support. Inactive labels are -1."""
        active = labels >= 0
        group = labels[active]
        area = self.area[active]
        values = field[active]
        vertices = np.bincount(group, minlength=count)
        size = np.bincount(group, weights=area, minlength=count)
        mean = _divide(np.bincount(group, weights=area * values, minlength=count), size)
        sd = np.sqrt(_divide(np.bincount(group, weights=area * (values - mean[group])**2,
                                         minlength=count), size))
        edge_a, edge_b = labels[self.edges].T
        cut = (edge_a >= 0) != (edge_b >= 0)
        cut_length = np.bincount(np.maximum(edge_a[cut], edge_b[cut]),
                                 weights=self.lengths[cut], minlength=count)
        composition = np.bincount(4 * group + self.elements[active], weights=area,
                                  minlength=4 * count).reshape(count, 4)

        encoded = group * self.owner_count + self.owners[active]
        identifiers, inverse = np.unique(encoded, return_inverse=True)
        owner_group = identifiers // self.owner_count
        owner_area = np.bincount(inverse, weights=area, minlength=len(identifiers))
        owners = np.bincount(owner_group, minlength=count)
        concentration = np.bincount(owner_group, weights=_divide(owner_area, size[owner_group])**2,
                                    minlength=count)
        return np.column_stack((
            _divide(size, self.reference_area), _divide(vertices, self.reference_vertices), mean, sd,
            _divide(cut_length, np.sqrt(self.reference_area)), _divide(composition, size[:, None]),
            _divide(owners, self.reference_owners), concentration, size > 0,
        ))


def _surface(mesh, field, retain_seam):
    if field not in ('field', 'swapped', 'shifted'):
        raise ValueError('field must be field, swapped, or shifted')
    if not isinstance(retain_seam, (bool, np.bool_)):
        raise ValueError('retain_seam must be boolean')
    xyz, area, potential = (np.asarray(mesh[k], dtype=np.float64) for k in ('xyz', 'area', field))
    edges, keep, visible, z, owner = (np.asarray(mesh[k]) for k in
                                      ('edges', 'keep', 'visible', 'z', 'owner'))
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError('xyz must be finite [n,3]')
    n = len(xyz)
    if any(x.shape != (n,) for x in (area, potential, keep, visible, z, owner)):
        raise ValueError('surface fields must be aligned [n] arrays')
    if (not np.isfinite(area).all() or (area < 0).any() or not np.isfinite(potential).all()):
        raise ValueError('surface area must be finite and nonnegative and the selected field finite')
    if keep.dtype != np.bool_ or visible.dtype != np.bool_:
        raise ValueError('keep and visible must be boolean [n] arrays')
    if z.dtype.kind not in 'iu' or (z < 1).any() or (z > 118).any():
        raise ValueError('z must contain integral atomic numbers from 1 to 118')
    if owner.dtype.kind not in 'iu' or (owner < 0).any():
        raise ValueError('owner must contain nonnegative integer atom indices')
    if (edges.dtype != np.int64 or edges.ndim != 2 or edges.shape[1] != 2 or
            (edges < 0).any() or (edges >= n).any() or (edges[:, 0] == edges[:, 1]).any()):
        raise ValueError('edges must hold valid nonself int64 [m,2] pairs')
    canonical = np.sort(edges, axis=1)
    if np.unique(canonical[:, 0] * n + canonical[:, 1]).size != len(edges):
        raise ValueError('edges must occur once per undirected pair')
    left, right = edges.T
    lengths = np.linalg.norm(xyz[left] - xyz[right], axis=-1)
    graph = csr_matrix((np.ones(len(edges), dtype=bool), (left, right)), shape=(n, n))
    graph = (graph + graph.T).tocsr()
    reference = np.ones(n, dtype=bool) if retain_seam else keep
    owner_ids, owners = np.unique(owner, return_inverse=True)
    elements = np.select((z == 6, z == 1, np.isin(z, (7, 8))), (0, 1, 2), default=3)
    surface = _Surface(graph, edges, lengths, area, elements, owners, reference, reference & visible,
                       max(1, len(owner_ids)), float(area[reference].sum()),
                       int(reference.sum()), int(np.unique(owners[reference]).size))
    return surface, potential


def _thresholds(surface, field):
    positive = surface.reference & (surface.area > 0) & (field > 0)
    weights = surface.area[positive]
    if not len(weights):
        return np.zeros(_LEVELS), 0.0
    values = field[positive]
    order = np.argsort(values, kind='stable')
    cumulative = np.cumsum(weights[order])
    area = float(cumulative[-1])
    quantiles = values[order[np.searchsorted(cumulative, _QUANTILES * area)]]
    return np.append(quantiles, 0.0), area


@dataclass
class _Level:
    labels: np.ndarray
    reps: np.ndarray
    nodes: np.ndarray
    total: np.ndarray


def _level(surface, active, field):
    vertices = np.flatnonzero(active)
    labels = np.full(len(active), -1, dtype=np.int64)
    if not len(vertices):
        return _Level(labels, vertices, np.zeros((0, _WIDTH)), np.zeros(_WIDTH))
    graph = surface.graph[vertices][:, vertices]
    count, local = connected_components(graph, directed=False)
    labels[vertices] = local
    reps = np.full(count, len(active), dtype=np.int64)
    np.minimum.at(reps, local, vertices)
    total_labels = np.where(active, 0, -1)
    return _Level(labels, reps, surface.describe(labels, count, field),
                  surface.describe(total_labels, 1, field)[0])


def _rank_tables(ref, vis, route):
    """Unique-level rank cells in the order reference, visible, Δ0, κ."""
    result = np.zeros((len(ref), len(ref), 4), dtype=np.int64)
    for h, (ref_h, vis_h, container) in enumerate(zip(ref, vis, route)):
        for l in range(h, len(ref)):
            a = ref[l].labels[ref_h.reps]
            b = vis[l].labels[vis_h.reps]
            if (a < 0).any() or (b < 0).any():
                raise RuntimeError('surface filtration levels must be nested')
            through_vis = route[l][b]
            if not np.array_equal(a[container], through_vis):
                raise RuntimeError('surface containment must commute with merge ancestry')
            if not len(b):
                result[h, l, 0] = np.unique(a).size
                continue
            # The bipartite graph has one edge per high visible component.
            # Its nodes are low visible ancestors and high reference containers.
            low, i = np.unique(b, return_inverse=True)
            high, j = np.unique(container, return_inverse=True)
            m = len(low)
            size = m + len(high)
            graph = csr_matrix((np.ones(len(i), dtype=bool), (i, m + j)), shape=(size, size))
            components = connected_components(graph, directed=False, return_labels=False)
            delta, kappa = m - np.unique(through_vis).size, m - components
            if not 0 <= kappa <= delta or (h == l and delta != kappa):
                raise RuntimeError('surface kernel ranks are inconsistent')
            result[h, l] = (np.unique(a).size, m, delta, kappa)
    return result


def _forest_context(levels):
    """Aggregate one independent upward and downward pass on the forest."""
    parents = [low.labels[high.reps] for high, low in zip(levels, levels[1:])]
    up = [level.nodes.copy() for level in levels]
    for l, parent in enumerate(parents):
        np.add.at(up[l + 1], parent, up[l])
        up[l + 1] /= 1 + np.bincount(parent, minlength=len(up[l + 1]))[:, None]
    for l in reversed(range(len(parents))):
        up[l] = 0.5 * (up[l] + up[l + 1][parents[l]])
    return up


def _pool(nodes, weights):
    return np.stack((_divide(nodes.sum(axis=0), len(nodes)), _divide(weights @ nodes, weights.sum())))


def _route_features(ref, vis, route):
    """Read both mappings over the same independently propagated forest states."""
    pooled = np.zeros((2, 4, 2, _WIDTH), dtype=np.float64)
    for a, b, ref_level, vis_level, container in zip(_forest_context(ref), _forest_context(vis),
                                                     ref, vis, route):
        area_a, area_b = ref_level.nodes[:, 0], vis_level.nodes[:, 0]
        reference = _pool(a, area_a)
        visible = _pool(b, area_b)
        pooled[:, 0] += reference
        pooled[:, 1] += visible
        if len(b):
            broadcast = reference[0]
            for arm, reference_message in enumerate((broadcast, a[container])):
                pooled[arm, 2] += _pool(b * reference_message, area_b)
                pooled[arm, 3] += _pool(np.abs(b - reference_message), area_b)
    return _divide(pooled, len(ref)).reshape(2, -1)


def _sign_features(surface, field):
    thresholds, positive_area = _thresholds(surface, field)
    if positive_area:
        reversed_levels, inverse = np.unique(thresholds, return_inverse=True)
        levels = reversed_levels[::-1]
        slots = len(levels) - 1 - inverse
    else:
        levels = thresholds[:1]
        slots = np.zeros(_LEVELS, dtype=np.int64)
    a, b = [], []
    for threshold in levels:
        active = (field >= threshold) & (positive_area > 0)
        a.append(_level(surface, surface.reference & active, field))
        b.append(_level(surface, surface.visible & active, field))
    route = [ref.labels[vis.reps] for ref, vis in zip(a, b)]
    if any((container < 0).any() for container in route):
        raise RuntimeError('a visible patch has no reference container')
    table = _rank_tables(a, b, route)
    indexed = table[slots[_HIGH], slots[_LOW]]
    stats_a, stats_b = (np.stack([level.total for level in layers])[slots] for layers in (a, b))
    ordinary = np.column_stack((thresholds, stats_a, stats_b)).ravel()
    diagonal = table[slots, slots, 2:].ravel()
    forest = _route_features(a, b, route)

    reference_counts = np.array([len(level.reps) for level in a], dtype=np.int64)
    visible_counts = np.array([len(level.reps) for level in b], dtype=np.int64)
    hidden_counts = reference_counts - np.array([np.unique(ids).size for ids in route], dtype=np.int64)
    hidden_area = [float(level.nodes[~np.isin(np.arange(len(level.reps)), ids), 0].sum()
                         * surface.reference_area) for level, ids in zip(a, route)]
    strict = np.triu_indices(len(levels), k=1)
    off = table[strict][:, 2:]
    level_indices = np.arange(len(levels))
    diag = table[level_indices, level_indices, 2:]
    diagnostics = {
        'positive_reference_area': positive_area,
        'thresholds': thresholds.tolist(),
        'empty_sign': not bool(positive_area),
        'unique_levels': len(levels) if positive_area else 0,
        'empty_reference_slots': int((reference_counts[slots] == 0).sum()),
        'empty_visible_slots': int((visible_counts[slots] == 0).sum()),
        'reference_patches': reference_counts.tolist() if positive_area else [],
        'visible_patches': visible_counts.tolist() if positive_area else [],
        'hidden_reference_patches': hidden_counts.tolist() if positive_area else [],
        'hidden_reference_area': hidden_area if positive_area else [],
        'reference_roots': int(reference_counts[-1]),
        'visible_roots': int(visible_counts[-1]),
        'diagonal_split_cells': int(np.count_nonzero(diag[:, 0])),
        'diagonal_split_dimensions': int(diag[:, 0].sum()),
        'cross_cells': len(off),
        'cross_split_cells': int(np.count_nonzero(off[:, 0])),
        'cross_split_dimensions': int(off[:, 0].sum()),
        'cross_persistent_cells': int(np.count_nonzero(off[:, 1])),
        'cross_persistent_dimensions': int(off[:, 1].sum()),
        'cross_extra_dimensions': int((off[:, 0] - off[:, 1]).sum()),
        'routing_layers_with_choice': int(((reference_counts > 1) & (visible_counts > 0)).sum()),
    }
    return ordinary, indexed[:, :2].ravel(), diagonal, indexed[:, 2:].ravel(), forest, diagnostics


def encode(mesh, field='field', retain_seam=False):
    """Encode the reference surface and its visible induced subgraph.

    Blocks are float64 in SHAPES. Signs are positive then negative. Ordinary
    starts with total/reference/visible areas, visible/reference ratio, and
    reference vertex/owner counts. Each level then gives its threshold and
    two independent aggregate descriptors. The 12 descriptor coordinates
    are area fraction, vertex fraction, field mean/SD, cut-edge length over
    square-root reference area, area fractions of C/H/N-or-O/other, owner
    fraction, Herfindahl area concentration over owners, and positive-area
    support. The graph cut length is a boundary proxy on sampled edges.

    For each sign, barcode and rank follow the row-major upper triangle of
    index pairs ordered from high to low thresholds. Barcode columns are
    reference and visible ranks; rank and diagonal columns are Δ0 and κ.
    Route rows are broadcast and true inclusion. Within each sign they pool
    reference, visible, product, and absolute difference descriptors, each
    uniformly and then area weighted within levels, with a mean over distinct
    levels. Repeated thresholds share nodes and retain their rank-table slots.

    Diagnostics report physical support, counts and areas per distinct level,
    cross-level split and persistent ranks, and realized routing differences.
    The two empty-slot counters are over fixed threshold slots, including ties.
    """
    surface, potential = _surface(mesh, field, retain_seam)
    positive = _sign_features(surface, potential)
    negative = _sign_features(surface, -potential)
    visible_area = float(surface.area[surface.visible].sum())
    ordinary = np.array((surface.area.sum(), surface.reference_area, visible_area,
                         _divide(visible_area, surface.reference_area), surface.reference_vertices,
                         surface.reference_owners), dtype=np.float64)
    blocks = {name: np.concatenate((positive[i], negative[i]), axis=-1).astype(np.float64)
              for i, name in enumerate(SHAPES)}
    blocks['ordinary'] = np.concatenate((ordinary, blocks['ordinary']))
    if any(block.shape != SHAPES[name] or not np.isfinite(block).all() for name, block in blocks.items()):
        raise FloatingPointError('invalid TDRPH H0 feature block')
    delta = np.abs(blocks['route'][1] - blocks['route'][0])
    if not np.isfinite(delta).all():
        raise FloatingPointError('invalid TDRPH H0 route difference')
    diagnostics = {
        'field': field,
        'retain_seam': bool(retain_seam),
        'empty_reference': not bool(surface.reference_area),
        'reference_area': surface.reference_area,
        'visible_area': visible_area,
        'positive': positive[-1],
        'negative': negative[-1],
        'route_distinguishable': bool((delta > 1e-12).any()),
        'route_max_abs_delta': float(delta.max()),
    }
    return blocks, diagnostics
