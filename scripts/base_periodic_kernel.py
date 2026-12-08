"""Count kernel on an open head-to-tail trimer of the encoded repeat unit."""

from collections import Counter, deque
from dataclasses import dataclass
from functools import lru_cache
from hashlib import blake2b
from struct import pack
from typing import Iterable

import numpy as np
from rdkit import Chem

if __package__:
    from .base_count_kernel import SparseCounts, _sparse_counts, _tanimoto
else:
    from base_count_kernel import SparseCounts, _sparse_counts, _tanimoto


@dataclass(frozen=True)
class PeriodicFeatures:
    wl: SparseCounts
    atom_pair: SparseCounts


def _wl_id(payload: bytes) -> int:
    return int.from_bytes(blake2b(payload, digest_size=8, person=b"uni-poly-wl").digest(), "big")


def _trimer(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError("Expected one connected repeat unit")
    dummies = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    if len(dummies) != 2 or any(a.GetDegree() != 1 for a in dummies):
        raise ValueError("Expected two attachment dummies, each with one neighbor")
    atoms = [a for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    indices = {a.GetIdx(): i for i, a in enumerate(atoms)}
    boundaries = [a.GetNeighbors()[0].GetIdx() for a in dummies]
    if any(i not in indices for i in boundaries):
        raise ValueError("Attachment must lead to a heavy atom")
    left, right = [indices[i] for i in boundaries]
    first, second = [a.GetBonds()[0].GetBondType() for a in dummies]
    # Same seam rule as src.dataset.graph_data.build_periodic_multimer_mol.
    seam = first if first == second and first != Chem.BondType.AROMATIC else Chem.BondType.SINGLE
    size = len(atoms)
    adjacency = [[] for _ in range(3 * size)]

    def add_edge(a, b, bond_type):
        adjacency[a].append((int(bond_type), b))
        adjacency[b].append((int(bond_type), a))

    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if a in indices and b in indices:
            for offset in (0, size, 2 * size):
                add_edge(offset + indices[a], offset + indices[b], bond.GetBondType())
    for offset in (0, size):
        add_edge(offset + right, offset + size + left, seam)
    return atoms, adjacency


@lru_cache(maxsize=4096)
def _row_counts(smiles: str):
    atoms, adjacency = _trimer(smiles)
    size = len(atoms)
    centers = range(size, 2 * size)
    colors = [
        _wl_id(pack(">BHh?H", 0, a.GetAtomicNum(), a.GetFormalCharge(), a.GetIsAromatic(),
                    a.GetTotalNumHs(includeNeighbors=True))) for a in atoms
    ] * 3
    wl = Counter(colors[i] for i in centers)
    for radius in range(1, 4):
        next_colors = []
        for a, neighbors in enumerate(adjacency):
            neighborhood = sorted((bond, colors[b]) for bond, b in neighbors)
            payload = pack(">BQ", radius, colors[a]) + b"".join(pack(">HQ", *x) for x in neighborhood)
            next_colors.append(_wl_id(payload))
        colors = next_colors
        wl.update(colors[i] for i in centers)

    # Element and aromaticity use eight bits for the supported periodic table.
    types = [2 * a.GetAtomicNum() + int(a.GetIsAromatic()) for a in atoms] * 3
    pairs = Counter()
    for center in centers:
        visited = {center}
        queue = deque([(center, 0)])
        while queue:
            a, depth = queue.popleft()
            if depth == 10:
                continue
            distance = depth + 1
            for _, b in adjacency[a]:
                if b in visited:
                    continue
                visited.add(b)
                queue.append((b, distance))
                low, high = sorted((types[center], types[b]))
                pairs[(low << 12) | (high << 4) | distance] += 1
    if not wl or not pairs:
        raise ValueError("Empty periodic count family")
    return wl, pairs


def periodic_features(smiles: Iterable[str]) -> PeriodicFeatures:
    """Represent rows in input order with no learned or cohort-specific atom colors."""
    if isinstance(smiles, str):
        raise TypeError("Expected an iterable of SMILES rows")
    wl_rows, pair_rows = [], []
    for index, value in enumerate(smiles):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Missing repeat-unit SMILES at row {index}")
        try:
            wl, pairs = _row_counts(value)
        except ValueError as exc:
            raise ValueError(f"Invalid repeat-unit SMILES at row {index}: {value!r}: {exc}") from exc
        wl_rows.append(wl)
        pair_rows.append(pairs)
    if not wl_rows:
        raise ValueError("Expected at least one SMILES row")
    return PeriodicFeatures(_sparse_counts(wl_rows), _sparse_counts(pair_rows))


def periodic_kernel(query: PeriodicFeatures, train: PeriodicFeatures) -> np.ndarray:
    """Return the equally weighted WL and atom-pair count Tanimoto kernels."""
    return 0.5 * (_tanimoto(query.wl, train.wl) + _tanimoto(query.atom_pair, train.atom_pair))
