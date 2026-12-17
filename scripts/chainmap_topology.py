"""Label-free periodic chemistry and cross-conformer relative H1 for CHAINMAP.

Both entry points return ``(common, control, treatment, diagnostics)``.
Features are 1-D float64 arrays and diagnostic values are JSON scalars.
"""

from collections import deque
from itertools import combinations
from math import log1p

import numpy as np


_ELEMENTS = (1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53)
_ELEMENT_INDEX = {number: i for i, number in enumerate(_ELEMENTS)}
_CHEM_DIMS = (len(_ELEMENTS) + 1, 2, 4, 5, 10)
_CHEM_OFFSETS = np.cumsum((0,) + _CHEM_DIMS[:-1])
_CHEM_WIDTH = sum(_CHEM_DIMS)
_WIND_LEVELS = 4
WIND_DIMS = (4 + 5 + _CHEM_WIDTH + 4 * 5 + 4 + 2, 5 * _CHEM_WIDTH)

REL_RADII = tuple(2.5 + i * 0.25 for i in range(9))
SINGLE_DIMS = len(REL_RADII) * 2 * 2 * 2
REL_INTERVALS = tuple((r, s) for s in range(len(REL_RADII)) for r in range(s + 1))
REL_DIMS = (len(REL_RADII) * 2 * 4 * 2 + len(REL_INTERVALS) * 2 * 4 * 2,
            len(REL_INTERVALS) * 2 * 2)


def _distances(adjacency, sources):
    """Unweighted distances in a quotient graph, ignoring its gains."""
    distance = [-1] * len(adjacency)
    queue = deque(sources)
    for atom in queue:
        distance[atom] = 0
    while queue:
        atom = queue.popleft()
        for other in adjacency[atom]:
            if distance[other] < 0:
                distance[other] = distance[atom] + 1
                queue.append(other)
    return distance


def _components(n, edges):
    """Yield (vertices, winding) via consistency of integer translation potentials."""
    adjacency = [[] for _ in range(n)]
    for i, j, shift, _ in edges:
        adjacency[i].append((j, shift))
        adjacency[j].append((i, -shift))

    potential = [None] * n
    for root in range(n):
        if potential[root] is not None:
            continue
        potential[root] = 0
        members = [root]
        winding = False
        for i in members:
            for j, shift in adjacency[i]:
                proposed = potential[i] + shift
                if potential[j] is None:
                    potential[j] = proposed
                    members.append(j)
                elif potential[j] != proposed:
                    winding = True
        yield members, winding


def _winding_features(atoms, edges, backbone):
    """Internal gain-graph entry point used by the P-SMILES adapter and tests.

    ``atoms`` holds (atomic number, aromatic bit, hybridization index), and
    ``edges`` holds (source, target, integer shift, level 1–4), one per bond.
    """
    n = len(atoms)
    adjacency = [[] for _ in atoms]
    for i, j, _, _ in edges:
        adjacency[i].append(j)
        adjacency[j].append(i)
    distances = _distances(adjacency, backbone)
    chemistry = np.zeros((n, _CHEM_WIDTH), dtype=np.float64)
    for i, (element, aromatic, hybrid) in enumerate(atoms):
        distance = distances[i]
        position = min(distance, 3) if distance >= 0 else 4
        categories = (_ELEMENT_INDEX.get(element, len(_ELEMENTS)), aromatic,
                      hybrid, position, 5 * aromatic + position)
        chemistry[i, _CHEM_OFFSETS + categories] = 1.0

    tau = np.full(n, _WIND_LEVELS + 1, dtype=np.int64)
    edge_fraction = np.bincount([edge[3] for edge in edges], minlength=5)[1:] / max(len(edges), 1)
    ordinary = []
    conjugated = None
    for level in range(1, _WIND_LEVELS + 1):
        included = [edge for edge in edges if edge[3] <= level]
        components = list(_components(n, included))
        finite_sizes = []
        for members, wraps in components:
            if wraps:
                tau[members] = np.minimum(tau[members], level)
            else:
                finite_sizes.append(len(members))

        count = len(finite_sizes)
        size = max(finite_sizes, default=0)
        ordinary.extend((count / n, sum(finite_sizes) / n,
                         sum(k * log1p(k) for k in finite_sizes) / n, log1p(size),
                         (len(included) - n + count) / n))
        if level == 2:
            # A finite conjugated segment is an actual connected lifted
            # fragment with at least one qualifying bond. Its size survives
            # changes of unit cell; a winding fragment has infinite extent.
            bonded = {i for a, b, _, _ in included for i in (a, b)}
            segments = [len(members) for members, wraps in components
                        if not wraps and members[0] in bonded]
            conjugated = (sum(segments) / n,
                          sum(k * log1p(k) for k in segments) / n,
                          log1p(max(segments, default=0)),
                          (n - sum(finite_sizes)) / n)

    marginal = chemistry.mean(axis=0)
    # Both arms use raw frequencies over all atoms. W0 is the expected joint
    # under a uniform permutation of chemical identity across tau groups.
    tau_counts = np.bincount(tau, minlength=6)[1:]
    tau_fraction = tau_counts / n
    control = tau_fraction[:, None] * marginal
    joint_labels = np.stack([chemistry[tau == t].sum(axis=0) for t in range(1, 6)])
    treatment = joint_labels / n
    min_bottleneck = int(tau.min())
    distance_mean = sum(d for d in distances if d >= 0) / n
    common = np.concatenate((edge_fraction, tau_fraction, marginal, ordinary, conjugated,
                             (min_bottleneck, distance_mean)))

    # Compare exact integer numerators for the distinguishability diagnostic.
    total_labels = chemistry.sum(axis=0).astype(np.int64)
    differing = joint_labels.astype(np.int64) * n != tau_counts[:, None] * total_labels
    diagnostics = {
        'atoms': n,
        'bonds': len(edges),
        'distinguishable': int(differing.any()),
        'different_joint_entries': int(differing.sum()),
        'joint_l1': float(np.abs(treatment - control).sum()),
        'min_bottleneck': min_bottleneck,
        'tau_constant': int(np.count_nonzero(tau_counts) == 1),
        'never_winds': int(min_bottleneck == 5),
        'final_tier_atom_count': int(tau_counts[3]),
        'unattached_atom_count': int(tau_counts[4]),
    }
    diagnostics.update({f'tau_{t}_count': int(tau_counts[t - 1]) for t in range(1, 6)})
    return common, control.ravel(), treatment.ravel(), diagnostics


def _periodic_chemistry(smiles):
    """Read polymerized atom and bond chemistry only in the open oligomer interior."""
    from rdkit import Chem
    from src.dataset.graph_data import build_periodic_multimer_mol

    molecule, meta = build_periodic_multimer_mol(smiles, 5, close_periodic=False)
    units = meta['unit_atoms']
    middle = units[2]
    if not middle:
        raise ValueError('P-SMILES contains no periodic atoms')
    hybridization = Chem.rdchem.HybridizationType
    hybrid_indices = {hybridization.SP: 0, hybridization.SP2: 1, hybridization.SP3: 2}
    unsaturated = {hybridization.SP, hybridization.SP2}
    bond_type = Chem.rdchem.BondType
    noncovalent = {bond_type.ZERO, bond_type.IONIC, bond_type.HYDROGEN, bond_type.UNSPECIFIED}

    def atom_type(i):
        atom = molecule.GetAtomWithIdx(i)
        return (atom.GetAtomicNum(), int(atom.GetIsAromatic()),
                hybrid_indices.get(atom.GetHybridization(), 3))

    def tier(bond):
        if bond is None or bond.GetBondType() in noncovalent:
            return 0
        if bond.GetIsAromatic() or bond.GetBondTypeAsDouble() > 1.0:
            return 1
        begin, end = bond.GetBeginAtom(), bond.GetEndAtom()
        if bond.GetIsConjugated() or (begin.GetHybridization() in unsaturated and
                                      end.GetHybridization() in unsaturated):
            return 2
        if bond.GetBondType() == bond_type.SINGLE and (
            begin.GetAtomicNum() not in (1, 6) or end.GetAtomicNum() not in (1, 6)
        ):
            return 3
        return 4

    atom_base = {index: i for i, index in enumerate(middle)}
    atoms = [atom_type(index) for index in middle]
    if any([atom_type(index) for index in units[cell]] != atoms for cell in (1, 3)):
        raise ValueError('polymerized atom classes differ between interior copies')

    edges = []
    adjacency = [[] for _ in atoms]
    for bond in molecule.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        if i not in atom_base or j not in atom_base:
            continue
        i, j = atom_base[i], atom_base[j]
        level = tier(bond)
        if any(tier(molecule.GetBondBetweenAtoms(units[cell][i], units[cell][j])) != level
               for cell in (1, 3)):
            raise ValueError('polymerized bond classes differ between interior copies')
        if level:
            edges.append((i, j, 0, level))
            adjacency[i].append(j)
            adjacency[j].append(i)

    left = atom_base[meta['unit_left_boundaries'][2]]
    right = atom_base[meta['unit_right_boundaries'][2]]
    left_seam = tier(molecule.GetBondBetweenAtoms(units[1][right], middle[left]))
    right_seam = tier(molecule.GetBondBetweenAtoms(middle[right], units[3][left]))
    if left_seam == 0 or left_seam != right_seam:
        raise ValueError('interior polymer seams have inconsistent covalent chemistry')
    edges.append((right, left, 1, right_seam))

    # The union of all equally short attachment paths avoids picking a ring
    # branch using atom indices. For a valid recut, the seam is a bridge in
    # the infinite chain, so moving the cut preserves these backbone sites.
    from_left = _distances(adjacency, [left])
    from_right = _distances(adjacency, [right])
    path_length = from_left[right]
    if path_length >= 0:
        backbone = [i for i, (a, b) in enumerate(zip(from_left, from_right))
                    if a >= 0 and b >= 0 and a + b == path_length]
    else:
        backbone = []
    return atoms, edges, backbone


def winding(smiles):
    """Compare actual and independent chemical identity at first winding entry.

    ``smiles`` is a two-attachment P-SMILES. The four successive bond levels
    are aromatic/multiple, other conjugated (including SP/SP2 endpoint
    pairs), other heteroatom single, and remaining covalent. Entry 5 records
    atoms in finite components through the last level.

    Common order: bond-level fractions, tau fractions, chemical marginals,
    five component statistics per level, four conjugated-fragment statistics,
    minimum bottleneck (5 if absent), and mean distance to the main chain
    over reachable atoms with total-atom normalization. Chemical blocks
    within each tau row are element, aromaticity, hybridization, main-chain
    distance, and the joint of aromaticity and main-chain distance.
    """
    return _winding_features(*_periodic_chemistry(smiles))


class _BinaryBasis:
    """Sparse GF(2) elimination on Python-int bit vectors."""

    def __init__(self):
        self.pivots = {}

    def add(self, vector):
        while vector:
            pivot = vector.bit_length() - 1
            row = self.pivots.get(pivot)
            if row is None:
                self.pivots[pivot] = vector
                return
            vector ^= row

    def reduce(self, vector):
        remainder = 0
        while vector:
            pivot = vector.bit_length() - 1
            row = self.pivots.get(pivot)
            if row is None:
                row = 1 << pivot
                remainder ^= row
            vector ^= row
        return remainder

    def __len__(self):
        return len(self.pivots)


def _filtrations(views, covalent):
    """Return actual contact/triangle birth events and contact endpoint IDs."""
    from scipy.spatial import cKDTree

    radii_squared = np.square(REL_RADII)
    contacts = []
    for coords in views:
        pairs = cKDTree(coords).query_pairs(np.nextafter(REL_RADII[-1], np.inf),
                                            output_type='ndarray')
        delta = coords[pairs[:, 0]] - coords[pairs[:, 1]]
        birth = np.searchsorted(radii_squared, np.einsum('ij,ij->i', delta, delta))
        contacts.append({(i, j): int(t) for (i, j), t in zip(pairs.tolist(), birth)
                         if t < len(REL_RADII) and (i, j) not in covalent})

    contact_edges = sorted(set().union(*contacts))
    contact_index = {pair: i for i, pair in enumerate(contact_edges)}
    filtrations = []
    for view in contacts:
        contact_birth = [[] for _ in REL_RADII]
        triangle_birth = [[] for _ in REL_RADII]
        # Store only larger neighbors. An intersection below enumerates each
        # actual triangle once, using edges from this view and covalent G.
        forward = [{} for _ in range(views.shape[1])]
        for i, j in covalent:
            forward[i][j] = (0, -1)
        for (i, j), t in view.items():
            index = contact_index[i, j]
            contact_birth[t].append(index)
            forward[i][j] = (t, index)
        for neighbors in forward:
            for j, (ij_t, ij_index) in neighbors.items():
                for k in neighbors.keys() & forward[j].keys():
                    ik_t, ik_index = neighbors[k]
                    jk_t, jk_index = forward[j][k]
                    boundary = tuple(e for e in (ij_index, ik_index, jk_index) if e >= 0)
                    if boundary:
                        # Covalent edges vanish in C1(K,G). Keep only the
                        # indices here to avoid storing a wide int per triangle.
                        triangle_birth[max(ij_t, ik_t, jk_t)].append(boundary)
        filtrations.append((contact_birth, triangle_birth))
    return filtrations, contact_edges


def _add_boundaries(basis, boundaries):
    for boundary in boundaries:
        basis.add(sum(1 << edge for edge in boundary))


def _view_counts(filtration, central):
    """Contact counts and source ranks for all and central-contact spans."""
    contact_birth, triangle_birth = filtration
    counts = np.zeros((len(REL_RADII), 2, 2), dtype=np.int64)
    boundary = _BinaryBasis()
    edge_count = 0
    center_edges = []
    for r in range(len(REL_RADII)):
        _add_boundaries(boundary, triangle_birth[r])
        edge_count += len(contact_birth[r])
        center_edges.extend(e for e in contact_birth[r] if central[e])
        restricted = _BinaryBasis()
        for edge in center_edges:
            restricted.add(boundary.reduce(1 << edge))
        counts[r, 0] = (edge_count, edge_count - len(boundary))
        counts[r, 1] = (len(center_edges), len(restricted))
    return counts


def _pair_counts(first, second, central):
    """Raw ranks followed by shared and union contact counts.

    Axis order is (r,s) in REL_INTERVALS, all then central, metrics
    ``[shared_image_rank, intersection_rank, image_a_rank, image_b_rank,
    shared_edge_count, union_edge_count]``.
    """
    first_contacts, first_triangles = first
    second_contacts, second_triangles = second
    result = np.zeros((len(REL_INTERVALS), 2, 6), dtype=np.int64)
    boundary = _BinaryBasis()
    for s in range(len(REL_RADII)):
        _add_boundaries(boundary, first_triangles[s])
        _add_boundaries(boundary, second_triangles[s])
        # Boundaries for U_s are inserted only from a view's actual triangles.
        # At fixed s, reduce each edge at first use and extend its spans in r.
        reduced = {}
        active_a, active_b = set(), set()
        joint_count = [0, 0]
        shared_count = [0, 0]
        spans = [[_BinaryBasis() for _ in range(4)] for _ in range(2)]
        for r in range(s + 1):
            new_a, new_b = set(first_contacts[r]), set(second_contacts[r])
            new_union = (new_a | new_b) - (active_a | active_b)
            new_shared = (new_a & (active_b | new_b)) | (new_b & active_a)
            active_a.update(new_a)
            active_b.update(new_b)
            joint_count[0] += len(new_union)
            joint_count[1] += sum(bool(central[e]) for e in new_union)
            shared_count[0] += len(new_shared)
            shared_count[1] += sum(bool(central[e]) for e in new_shared)
            for edge in new_union:
                reduced[edge] = boundary.reduce(1 << edge)
            for column, edges in enumerate((new_a, new_b, new_union, new_shared)):
                for edge in edges:
                    vector = reduced[edge]
                    spans[0][column].add(vector)
                    if central[edge]:
                        spans[1][column].add(vector)
            cell = s * (s + 1) // 2 + r
            for scope, bases in enumerate(spans):
                image_a, image_b, joint, shared = map(len, bases)
                intersection = image_a + image_b - joint
                result[cell, scope] = (shared, intersection, image_a, image_b,
                                       shared_count[scope], joint_count[scope])
    return result


def _relative_diagnostics(k, pairs, sources):
    diagnostics = {'views': k, 'view_pairs': len(pairs), 'insufficient_views': int(k < 2)}
    same = np.array([r == s for r, s in REL_INTERVALS])
    for scope, scope_name in enumerate(('all', 'central')):
        for cells, interval_name in ((same, 'same'), (~same, 'cross')):
            prefix = f'{scope_name}_{interval_name}_'
            h0, h1, image_a, image_b, edge_shared, edge_union = np.moveaxis(pairs[:, cells, scope], -1, 0)
            src_a, src_b = np.moveaxis(sources[:, cells, scope], -1, 0)
            # Order paths by (source rank, image rank), retaining each source
            # as denominator for the corresponding path's death counts.
            swap = (src_a > src_b) | ((src_a == src_b) & (image_a > image_b))
            src_low, src_high = np.where(swap, src_b, src_a), np.where(swap, src_a, src_b)
            img_low, img_high = np.where(swap, image_b, image_a), np.where(swap, image_a, image_b)
            source_both = (src_a > 0) & (src_b > 0)
            image_both = (image_a > 0) & (image_b > 0)
            values = {
                'comparisons': h1.size,
                'edge_union_nonempty': np.count_nonzero(edge_union),
                'nonidentical_contacts': np.count_nonzero(edge_shared != edge_union),
                'source_both_nonzero': np.count_nonzero(source_both),
                'image_both_nonzero': np.count_nonzero(image_both),
                'h0_nonzero': np.count_nonzero(h0),
                'h1_nonzero': np.count_nonzero(h1),
                'beyond_shared': np.count_nonzero(h1 > h0),
                'extra_dimensions': (h1 - h0).sum(),
                'both_fully_dead': np.count_nonzero(source_both & (image_a == 0) & (image_b == 0)),
            }
            for path, source, image in (('low', src_low, img_low), ('high', src_high, img_high)):
                values[f'{path}_source_dimensions'] = source.sum()
                values[f'{path}_lost_dimensions'] = (source - image).sum()
                values[f'{path}_nonzero_sources'] = np.count_nonzero(source)
                values[f'{path}_fully_dead'] = np.count_nonzero((source > 0) & (image == 0))
            diagnostics.update({prefix + name: int(value) for name, value in values.items()})
    diagnostics['distinguishable'] = int(diagnostics['all_same_beyond_shared'] > 0 or
                                        diagnostics['all_cross_beyond_shared'] > 0 or
                                        diagnostics['central_same_beyond_shared'] > 0 or
                                        diagnostics['central_cross_beyond_shared'] > 0)
    diagnostics['degenerate'] = int(diagnostics['all_same_image_both_nonzero'] == 0 and
                                    diagnostics['all_cross_image_both_nonzero'] == 0)
    return diagnostics


def _pool(samples):
    # Sort to make the floating-point order of the reduction independent of
    # how three views, or their three unordered pairs, were supplied.
    samples = np.sort(samples, axis=0)
    return np.stack((samples.mean(axis=0), samples.std(axis=0)), axis=-1).ravel()


def relative(views, edges, offsets):
    """Compare shared contacts with intersection of relative H1 images.

    ``views`` is float64 [k,n,3] with 1–3 already atom-aligned heavy-atom
    views in Angstrom. ``edges`` is int64 [m,2], one row per undirected
    covalent edge. Integer ``offsets`` in {-1,0,1} marks each atom's unit.
    A central contact has at least one endpoint with offset 0.

    Since G contains every vertex, C0(K,G)=0 and the entire noncovalent
    edge span is relative cycles. The only relations in H1 come from
    triangle boundaries after deleting covalent coordinates. The common
    target at s uses actual triangles in either view, including for the
    comparison restricted to images generated by central contacts.

    Feature order is ascending radius, or REL_INTERVALS for the two-radius
    blocks, then all/central, then statistic, then population mean/SD.
    The common blocks contain (view contacts, view H1 rank), (union
    contacts, Jaccard at r), and (lower/higher path image rank, lower/higher
    path rank loss). Jaccard is zero for an empty union. Counts and ranks
    use total heavy-atom normalization in both scopes. H0 and H1 append
    the mean/SD of their rank per interval and scope. One view keeps the
    per-view block. Pair-dependent blocks then carry zeros and a false mask.
    """
    views, edges, offsets = np.asarray(views), np.asarray(edges), np.asarray(offsets)
    if (views.dtype != np.float64 or views.ndim != 3 or views.shape[-1] != 3 or
            not 1 <= views.shape[0] <= 3 or views.shape[1] == 0 or not np.isfinite(views).all()):
        raise ValueError('views must be finite float64 [k,n,3], with 1 <= k <= 3 and n > 0')
    k, n, _ = views.shape
    if (edges.dtype != np.int64 or edges.ndim != 2 or edges.shape[-1] != 2 or
            (edges < 0).any() or (edges >= n).any() or (edges[:, 0] == edges[:, 1]).any()):
        raise ValueError('edges must be valid nonself int64 [m,2] covalent pairs')
    covalent = {tuple(sorted(pair)) for pair in edges.tolist()}
    if len(covalent) != len(edges):
        raise ValueError('covalent pairs must occur once per undirected edge')
    if (offsets.shape != (n,) or offsets.dtype.kind not in 'iu' or
            not np.isin(offsets, (-1, 0, 1)).all()):
        raise ValueError('offsets must be integer [n] with values -1, 0, or 1')

    filtrations, contact_edges = _filtrations(views, covalent)
    central = [offsets[i] == 0 or offsets[j] == 0 for i, j in contact_edges]
    view_counts = np.stack([_view_counts(filtration, central) for filtration in filtrations])
    if k == 1:
        empty = np.empty((0, len(REL_INTERVALS), 2, 6), dtype=np.int64)
        common = np.zeros(REL_DIMS[0])
        common[:SINGLE_DIMS] = _pool(view_counts / n)
        return (common, np.zeros(REL_DIMS[1]), np.zeros(REL_DIMS[1]),
                _relative_diagnostics(k, empty, empty[..., :2]))
    view_pairs = list(combinations(range(k), 2))
    pairs = np.stack([_pair_counts(filtrations[a], filtrations[b], central) for a, b in view_pairs])
    source_r = np.array([r for r, _ in REL_INTERVALS])
    view_ranks = view_counts[..., 1][:, source_r, :]
    sources = np.stack([np.stack((view_ranks[a], view_ranks[b]), axis=-1) for a, b in view_pairs])
    images = pairs[..., 2:4]
    losses = sources - images
    if (losses < 0).any() or (pairs[..., 0] > pairs[..., 1]).any():
        raise RuntimeError('invalid relative inclusion ranks')

    diagonal = [i for i, (r, s) in enumerate(REL_INTERVALS) if r == s]
    # At r=s the union boundary space is B_a + B_b, with B_v contained in
    # the corresponding full edge span E_v. Thus any common image has a
    # representative in E_a intersection E_b. B_v need not be contained in
    # the central edge span, so the same identity does not apply to that scope.
    if (pairs[:, diagonal, 0, 0] != pairs[:, diagonal, 0, 1]).any():
        raise RuntimeError('same-scale full relative intersection must have a shared-edge representative')
    # Slice the scale axis separately. Combining advanced indexing with a
    # nonadjacent scalar index would move the scale axis ahead of view pairs.
    by_scale = pairs[:, diagonal]
    shared = by_scale[..., 4]
    union = by_scale[..., 5]
    jaccard = np.divide(shared, union, out=np.zeros_like(union, dtype=np.float64), where=union != 0)
    overlap = np.stack((union / n, jaccard), axis=-1)
    image_and_loss = np.concatenate((np.sort(images, axis=-1), np.sort(losses, axis=-1)), axis=-1)
    common = np.concatenate((_pool(view_counts / n), _pool(overlap), _pool(image_and_loss / n)))
    return (common, _pool(pairs[..., 0] / n), _pool(pairs[..., 1] / n),
            _relative_diagnostics(k, pairs, sources))
