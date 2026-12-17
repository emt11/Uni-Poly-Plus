"""Matched geometry targets and H0/H1 of one- and two-fold ball covers.

All distances use Å. A Čech simplex enters at the radius of the minimum
enclosing ball of its atom centers. Work stops at the last observed radius.
Persistence uses GF(2), omits zero-length bars, and records survivors at the
last radius as right-censored, including the essential H0 component.
"""

from functools import lru_cache
from itertools import combinations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import cdist
from scipy.stats import qmc


RADII = (0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0)
GROUPS = ("heavy", "carbon", "noncarbon_heavy", "carbon_or_oxygen")
PATH_GROUPS = ("one_bond", "two_bonds", "three_bonds", "four_or_more_bonds")
DISTANCE_STATS = ("minimum", "q25", "median", "q75", "maximum", "std")
BAR_STATS = ("finite_count", "finite_mean", "finite_std", "finite_max", "right_censored_count")
GEOMETRY_GROUP_WIDTH = 1 + len(DISTANCE_STATS) + 2 * len(RADII)
GEOMETRY_PATH_WIDTH = 1 + len(DISTANCE_STATS)
PH_GROUP_WIDTH = 2 * (len(RADII) + len(BAR_STATS))
WIDTHS = {
    "geometry": len(GROUPS) * GEOMETRY_GROUP_WIDTH + len(PATH_GROUPS) * GEOMETRY_PATH_WIDTH,
    "ph1": len(GROUPS) * PH_GROUP_WIDTH,
    "ph2": len(GROUPS) * PH_GROUP_WIDTH,
}

_CUTOFF = RADII[-1]
_RADIUS_DECIMALS = 10
_BALL_TOLERANCE = 1e-10  # Squared Å, for coincident MEB faces and local cutoff checks.


def _inputs(points, atomic_numbers, edges):
    x = np.asarray(points, dtype=np.float64)
    z = np.asarray(atomic_numbers)
    if x.ndim != 2 or x.shape[1] != 3 or z.shape != (len(x),):
        raise ValueError("expected coordinates [N, 3] and atomic numbers [N]")
    if z.size and (z.dtype.kind not in "iu" or np.any((z < 1) | (z > 118))):
        raise ValueError("atomic numbers must be integers in [1, 118]")
    if not np.isfinite(x).all():
        raise ValueError("nonfinite coordinates")

    physical_edges = None
    heavy = z > 1
    if edges is not None:
        edges = np.asarray(edges)
        if edges.ndim != 2 or edges.shape[1] != 2 or (edges.size and edges.dtype.kind not in "iu"):
            raise ValueError("expected physical bond endpoints as an integer array [M, 2]")
        if np.any((edges < 0) | (edges >= len(x))) or np.any(edges[:, 0] == edges[:, 1]):
            raise ValueError("invalid physical bond endpoints")
        edges = edges.astype(np.intp, copy=False)
        remap = np.cumsum(heavy) - 1
        physical_edges = remap[edges[heavy[edges].all(axis=1)]]
    return x[heavy], z[heavy], physical_edges


def _distance_stats(values):
    out = np.zeros(len(DISTANCE_STATS), dtype=np.float64)
    valid = np.full(len(out), bool(len(values)))
    if len(values):
        out[:-1] = np.quantile(values, (0, 0.25, 0.5, 0.75, 1))
        out[-1] = np.std(values, dtype=np.float64)
    return out, valid


def _oriented(points, distance2, elements):
    """Use an intrinsic frame for deterministic, rigid-motion-stable cubature."""
    if not len(points):
        return points
    largest = np.max(distance2)
    if largest <= _BALL_TOLERANCE:
        return points - points[0]
    best_key = None
    best_points = None
    for i, j in np.argwhere(distance2 >= largest - _BALL_TOLERANCE):
        shifted = points - points[i]
        axis = shifted[j] / np.linalg.norm(shifted[j])
        parallel = shifted @ axis
        residual = shifted - parallel[:, None] * axis
        height2 = np.einsum("ni,ni->n", residual, residual)
        highest = height2.max()
        if highest <= _BALL_TOLERANCE:
            frames = (np.column_stack((parallel, np.zeros((len(points), 2)))),)
        else:
            frames = (
                shifted @ np.stack((axis, residual[k] / np.sqrt(height2[k]),
                                    np.cross(axis, residual[k] / np.sqrt(height2[k])))).T
                for k in np.flatnonzero(height2 >= highest - _BALL_TOLERANCE)
            )
        for projected in frames:
            projected = np.round(projected, decimals=_RADIUS_DECIMALS)
            order = np.lexsort((elements, projected[:, 2], projected[:, 1], projected[:, 0]))
            key = tuple(np.column_stack((projected[order], elements[order])).ravel())
            if best_key is None or key < best_key:
                best_key, best_points = key, projected
    return best_points


@lru_cache(maxsize=4)
def _unit_ball_samples(power=8, seed=0):
    u = qmc.Sobol(3, scramble=True, seed=seed).random_base2(power)
    z = 2 * u[:, 1] - 1
    circle = np.sqrt(1 - z * z)
    angle = 2 * np.pi * u[:, 2]
    return np.cbrt(u[:, :1]) * np.column_stack((circle * np.cos(angle), circle * np.sin(angle), z))


def _coverage(points, distance2, samples):
    """Estimate volumes of the >=1 and >=2 covers / (n * volume(ball)).

    Each input ball contributes the same Sobol cubature in the unit ball.
    Weight each sampled location by inverse coverage multiplicity so it
    contributes once to the integral across all the input balls.
    """
    complement = 1 - np.einsum("qi,qi->q", samples, samples)
    total = np.zeros((2, len(RADII)), dtype=np.float64)
    for i, origin in enumerate(points):
        ids = np.flatnonzero(distance2[i] <= (2 * _CUTOFF) ** 2 + _BALL_TOLERANCE)
        ids = ids[ids != i]
        displacement = points[ids] - origin
        norms2 = np.einsum("ni,ni->n", displacement, displacement)
        projections = np.einsum("qi,ni->qn", samples, displacement)
        for column, radius in enumerate(RADII):
            multiplicity = 1 + np.count_nonzero(
                norms2 - 2 * radius * projections <= radius ** 2 * complement[:, None], axis=1
            )
            weight = 1 / multiplicity
            total[0, column] += weight.sum()
            total[1, column] += weight[multiplicity >= 2].sum()
    return (total / (len(points) * len(samples))).ravel()


def _group_geometry(distance2, points):
    pair_distances = np.sqrt(distance2[np.triu_indices(len(points), 1)])
    stats, stats_valid = _distance_stats(pair_distances)
    cover = _coverage(points, distance2, _unit_ball_samples()) if len(points) else np.zeros(2 * len(RADII))
    return (np.concatenate(([len(points)], stats, cover)),
            np.concatenate(([True], stats_valid, np.full(len(cover), bool(len(points))))))


def _path_geometry(distance2, edges):
    values = np.zeros(len(PATH_GROUPS) * GEOMETRY_PATH_WIDTH, dtype=np.float64)
    masks = np.zeros(values.shape, dtype=bool)
    if edges is not None:
        n = len(distance2)
        pairs = np.triu_indices(n, 1)
        if n:
            graph = csr_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))
            hops = shortest_path(graph, directed=False, method="D", unweighted=True)[pairs]
        else:
            hops = np.empty(0)
        distances = np.sqrt(distance2[pairs])
        for group in range(len(PATH_GROUPS)):
            in_group = hops == group + 1 if group < 3 else np.isfinite(hops) & (hops >= 4)
            index = group * GEOMETRY_PATH_WIDTH
            values[index] = np.count_nonzero(in_group)
            masks[index] = True
            stats = slice(index + 1, index + GEOMETRY_PATH_WIDTH)
            values[stats], masks[stats] = _distance_stats(distances[in_group])
    return values, masks


def _triangle_spheres(points, distance2, triangles):
    """Minimum enclosing balls, including right, obtuse and degenerate triangles."""
    a, b, c = triangles.T
    squared_lengths = np.column_stack((distance2[a, b], distance2[a, c], distance2[b, c]))
    farthest = np.argmax(squared_lengths, axis=1)
    diameter2 = squared_lengths[np.arange(len(a)), farthest]
    left = np.choose(farthest, (a, a, b))
    right = np.choose(farthest, (b, c, c))
    centers = (points[left] + points[right]) / 2
    radius2 = diameter2 / 4
    acute = 2 * diameter2 < squared_lengths.sum(axis=1)
    if acute.any():
        u = points[b[acute]] - points[a[acute]]
        v = points[c[acute]] - points[a[acute]]
        normal = np.cross(u, v)
        denominator = 2 * np.einsum("ni,ni->n", normal, normal)
        if np.any(denominator == 0):
            raise FloatingPointError("degenerate acute triangle")
        offset = (squared_lengths[acute, :1] * np.cross(v, normal)
                  + squared_lengths[acute, 1:2] * np.cross(normal, u)) / denominator[:, None]
        centers[acute] = points[a[acute]] + offset
        radius2[acute] = np.maximum(radius2[acute], np.einsum("ni,ni->n", offset, offset))
    return centers, radius2


def _triangle_cliques(edges, forward):
    triangles = []
    for a, b in edges:
        c = np.flatnonzero(forward[a] & forward[b])
        if len(c):
            triangles.append(np.column_stack((np.full(len(c), a), np.full(len(c), b), c)))
    return np.concatenate(triangles) if triangles else np.empty((0, 3), dtype=np.intp)


@lru_cache(maxsize=32)
def _triples(n):
    return np.array(list(combinations(range(n), 3)), dtype=np.intp).reshape(-1, 3)


def _tetrahedron_radii(points, tetrahedra, face_radii2, face_centers):
    """The MEB either equals a face ball or has all four sites on its sphere."""
    face_offsets = points[tetrahedra[:, ::-1]] - face_centers
    distances2 = np.einsum("nfi,nfi->nf", face_offsets, face_offsets)
    radius2 = face_radii2.max(axis=1)
    interior = np.all(distances2 > face_radii2 + _BALL_TOLERANCE, axis=1)
    if interior.any():
        a, b, c, d = tetrahedra[interior].T
        u, v, w = points[b] - points[a], points[c] - points[a], points[d] - points[a]
        cross = np.stack((np.cross(v, w), np.cross(w, u), np.cross(u, v)), axis=1)
        denominator = 2 * np.einsum("ni,ni->n", u, cross[:, 0])
        if np.any(denominator == 0):
            raise FloatingPointError("degenerate tetrahedron has no enclosing face ball")
        vectors = np.stack((u, v, w), axis=1)
        offset = np.einsum("nf,nfi->ni", np.einsum("nfi,nfi->nf", vectors, vectors), cross) / denominator[:, None]
        radius2[interior] = np.maximum(radius2[interior], np.einsum("ni,ni->n", offset, offset))
    return radius2


def _tetrahedron_faces(points, forward, triangles, centers, radius2):
    n = len(points)
    if not len(triangles):
        return np.empty((0, 4), dtype=np.intp), np.empty(0, dtype=np.float64)
    a, b, c = triangles.T
    keys = (a * n + b) * n + c
    result_faces = []
    result_radius = []
    for i in range(n):
        later = np.flatnonzero(forward[i])
        if len(later) < 3:
            continue
        if len(later) <= 48:
            choices = _triples(len(later))
        else:
            choices = np.array(list(combinations(range(len(later)), 3)), dtype=np.intp)
        j, k, l = later[choices].T
        face_keys = np.column_stack(((i * n + j) * n + k, (i * n + j) * n + l,
                                     (i * n + k) * n + l, (j * n + k) * n + l))
        faces = np.minimum(np.searchsorted(keys, face_keys), len(keys) - 1)
        feasible = np.all(keys[faces] == face_keys, axis=1)
        faces = faces[feasible]
        if not len(faces):
            continue
        ids = np.column_stack((np.full(len(faces), i), j[feasible], k[feasible], l[feasible]))
        radii2 = _tetrahedron_radii(points, ids, radius2[faces], centers[faces])
        admitted = radii2 <= _CUTOFF ** 2 + _BALL_TOLERANCE
        result_faces.append(faces[admitted])
        result_radius.append(radii2[admitted])
    if not result_faces:
        return np.empty((0, 4), dtype=np.intp), np.empty(0, dtype=np.float64)
    return np.concatenate(result_faces), np.concatenate(result_radius)


def _persistent_intervals(vertex_r, edge_vertices, edge_r, face_edges, face_r):
    """Kruskal H0 and GF(2) reduction of face boundaries for H1."""
    parent = list(range(len(vertex_r)))
    component_birth = vertex_r.tolist()
    h0, h1 = [], []
    cycle_birth = []
    cycle_id = np.full(len(edge_r) + 1, -1, dtype=np.intp)  # Last slot is padding for short boundaries.

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for edge in np.argsort(edge_r, kind="stable").tolist():
        a, b = edge_vertices[edge]
        a, b = root(int(a)), root(int(b))
        death = edge_r[edge]
        if a == b:
            cycle_id[edge] = len(cycle_birth)
            cycle_birth.append(death)
        else:
            if (component_birth[b], b) < (component_birth[a], a):
                a, b = b, a
            birth = component_birth[b]
            if death > birth:
                h0.append((birth, death))
            parent[b] = a
    h0.extend((birth, np.inf) for i, birth in enumerate(component_birth) if parent[i] == i)

    # A forest has no nonzero cycles. Projection to nonforest edge coordinates
    # is an isomorphism of cycle spaces, including at earlier radii in the sort.
    pivots = {}
    cycle_faces = cycle_id[face_edges]
    for face in np.argsort(face_r, kind="stable").tolist():
        boundary = sum(1 << i for i in cycle_faces[face].tolist() if i >= 0)
        while boundary:
            pivot = boundary.bit_length() - 1
            if pivot in pivots:
                boundary ^= pivots[pivot]
            else:
                pivots[pivot] = boundary
                birth, death = cycle_birth[pivot], face_r[face]
                if death > birth:
                    h1.append((birth, death))
                break
    h1.extend((birth, np.inf) for i, birth in enumerate(cycle_birth) if i not in pivots)
    return tuple(np.array(intervals, dtype=np.float64).reshape(-1, 2) for intervals in (h0, h1))


def _radius(squared):
    radius = np.round(np.sqrt(squared), decimals=_RADIUS_DECIMALS)
    return np.minimum(radius, _CUTOFF)


def _covers(points, distance2):
    """Return persistence intervals of the radius-truncated covers.

    For depth two, the physical cover consists of pairwise ball intersections
    (convex lenses). At any radius its nerve is the union of simplices on all
    pairs from each Čech site set σ. Map each pair vertex ij to e_i + e_j, and
    extend affinely; its image is the union of hypersimplices Δ(2,σ). Over
    any point the fiber is convex within the simplex on all pairs supported
    by its nonzero coordinates. Equivalently, the two complexes have covers
    indexed by the Čech site sets with the same convex intersection nerve.
    The pair-incidence map respects radius inclusions, hence gives the same
    persistence. An edge has two pairs sharing one site. Triangular faces
    consist of all pairs from a triple or of three pairs sharing a site from
    a quadruple. Higher-dimensional faces cannot affect H0 or H1.
    """
    n = len(points)
    forward = np.triu(distance2 <= (2 * _CUTOFF) ** 2 + 4 * _BALL_TOLERANCE, k=1)
    pairs = np.argwhere(forward)
    pair_r = _radius(distance2[pairs[:, 0], pairs[:, 1]] / 4)
    pair_ids = np.full((n, n), -1, dtype=np.intp)
    pair_ids[pairs[:, 0], pairs[:, 1]] = np.arange(len(pairs))
    triangles = _triangle_cliques(pairs, forward)
    centers, tri_r2 = _triangle_spheres(points, distance2, triangles)
    admitted = tri_r2 <= _CUTOFF ** 2 + _BALL_TOLERANCE
    triangles, centers, tri_r2 = triangles[admitted], centers[admitted], tri_r2[admitted]
    tri_r = _radius(tri_r2)
    a, b, c = triangles.T
    ab, ac, bc = pair_ids[a, b], pair_ids[a, c], pair_ids[b, c]
    order1 = _persistent_intervals(np.zeros(n), pairs, pair_r, np.column_stack((ab, ac, bc)), tri_r)

    # In each triple, edge (ac, bc) and the triangle on {ab, ac, bc}
    # enter together. Cancel them by replacing that edge in every other
    # boundary with the path (ac, ab), (ab, bc) at the same radius.
    lens_edges = np.column_stack((ab, ac, ab, bc)).reshape(-1, 2)
    lens_edge_r = np.repeat(tri_r, 2)
    faces, tet_r2 = _tetrahedron_faces(points, forward, triangles, centers, tri_r2)
    abc, abd, acd, bcd = (2 * faces).T
    # Δ(2, {a,b,c,d}) is an octahedron. Over GF(2) the fourth star boundary
    # is the sum of the other seven triangle boundaries, all already present
    # at this radius. Three stars per tetrahedron suffice for H1.
    pad = np.full(len(faces), -1, dtype=np.intp)
    stars = np.column_stack((abc, abd, acd, pad, abc + 1, abd + 1, bcd, pad,
                             abc, abc + 1, acd + 1, bcd + 1)).reshape(-1, 4)
    order2 = _persistent_intervals(pair_r, lens_edges, lens_edge_r, stars, np.repeat(_radius(tet_r2), 3))
    return order1, order2


def _summarize(intervals, eligible):
    values = np.zeros(PH_GROUP_WIDTH, dtype=np.float64)
    masks = np.zeros(PH_GROUP_WIDTH, dtype=bool)
    if eligible:
        masks[:] = True
        width = len(RADII) + len(BAR_STATS)
        radii = np.asarray(RADII)
        for degree, (birth, death) in enumerate(bar.T for bar in intervals):
            start = degree * width
            values[start:start + len(RADII)] = ((birth[:, None] <= radii) & (radii < death[:, None])).sum(axis=0)
            finite = np.isfinite(death)
            lifetime = death[finite] - birth[finite]
            stat = start + len(RADII)
            values[stat] = len(lifetime)
            values[stat + 4] = np.count_nonzero(~finite)
            if len(lifetime):
                values[stat + 1:stat + 4] = (lifetime.mean(), lifetime.std(), lifetime.max())
            else:
                masks[stat + 1:stat + 4] = False
    return values, masks


def geometry_targets(points, atomic_numbers, edges=None):
    """Return float vectors and Boolean observation masks for geometry, ph1, ph2.

    Geometry is group-major: atom count, six pair-distance statistics, and
    the two cover-volume curves. Its last four blocks hold pair counts and
    distance statistics by finite shortest path on the heavy-atom bonds.
    Edges, when supplied, use indices into the original input coordinates.
    PH is group-major, then H0/H1, then the Betti curve and BAR_STATS. For
    n < order the group PH is inapplicable, so its entire mask is false.
    An eligible group can report an observed zero Betti or zero finite count.
    Lifetime moments require at least one positive finite bar; distance
    statistics require a pair. Empty geometry subset counts are observed
    zeroes. Invalid input and numerical failures raise exceptions.
    """
    points, elements, edges = _inputs(points, atomic_numbers, edges)
    if len(points):
        points = points - points[0]
    distance2 = cdist(points, points, metric="sqeuclidean")
    if not np.isfinite(distance2).all():
        raise FloatingPointError("nonfinite squared distances")
    frame = _oriented(points, distance2, elements)
    groups = (np.ones(len(points), dtype=bool), elements == 6, elements != 6, np.isin(elements, (6, 8)))
    results = {key: [] for key in WIDTHS}
    cache = {}
    for group in groups:
        key = group.tobytes()
        if key not in cache:
            selected = np.flatnonzero(group)
            distances = distance2[np.ix_(selected, selected)]
            group_geometry = _group_geometry(distances, frame[selected])
            first, second = _covers(points[selected], distances)
            cache[key] = (group_geometry, _summarize(first, len(selected) >= 1),
                          _summarize(second, len(selected) >= 2))
        for name, block in zip(results, cache[key]):
            results[name].append(block)
    results["geometry"].append(_path_geometry(distance2, edges))
    values = {key: np.concatenate([value for value, mask in blocks]) for key, blocks in results.items()}
    masks = {key: np.concatenate([mask for value, mask in blocks]) for key, blocks in results.items()}
    return values, masks
