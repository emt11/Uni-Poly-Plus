"""Edge classes relative to a connected heavy-atom covalent graph, over F2."""
import numpy as np

RADII = np.linspace(2.5, 4.5, 9)


def remainder(column, basis):
    """Return zero exactly for vectors in the span. Each integer is a binary column."""
    while column:
        other = basis.get(column.bit_length())
        if other is None:
            break
        column ^= other
    return column


def contact_classes(lengths, kinds, triangles, radii=RADII):
    """Determine [e] != 0 in H1(K_r, G), without choosing a representative cycle.

    K_r is the union of VR_r and the graph G, even for long Si-Si bonds.
    A triangle enters at its longest physical side. A column of the relative
    boundary matrix is just a triangle with its covalent edges deleted.
    Different nonzero edge classes can be linearly dependent.
    """
    radii = np.asarray(radii)
    if (not np.isfinite(lengths).all() or (lengths <= 0).any() or
            np.any(lengths[kinds > 0] > radii[-1]) or (np.diff(radii) <= 0).any()):
        raise ValueError('invalid filtration or covalent subgraph outside computed carrier')
    nonbond = np.asarray(kinds) == 0
    weights = [1 << i if free else 0 for i,free in enumerate(nonbond)]
    entries = np.searchsorted(radii, lengths)
    events = entries[triangles].max(axis=1)
    buckets = [[] for _ in radii]
    for slot, (i,j,k) in zip(events.tolist(), triangles.tolist()):
        if slot < len(buckets):
            buckets[slot].append(weights[i] ^ weights[j] ^ weights[k])
    basis = {}
    active = np.zeros((len(lengths), len(radii)), dtype=np.bool_)
    dimension = np.zeros(len(radii), np.int64)
    for col, boundaries in enumerate(buckets):
        for row in boundaries:
            row = remainder(row, basis)
            if row:
                basis[row.bit_length()] = row
        live = nonbond & (entries <= col)
        dimension[col] = int(live.sum()) - len(basis)
        pending = (entries == col) | active[:,col-1] if col else live
        for i in np.flatnonzero(live & pending).tolist():
            active[i,col] = bool(remainder(weights[i], basis))
    return active, dimension
