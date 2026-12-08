"""Equal-weight Morgan and atom-pair generalized Tanimoto count kernel."""

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from scipy.sparse import csr_matrix


@dataclass(frozen=True)
class SparseCounts:
    feature_ids: np.ndarray
    counts: csr_matrix
    squared_norms: np.ndarray


@dataclass(frozen=True)
class CountFeatures:
    morgan: SparseCounts
    atom_pair: SparseCounts


def _sparse_counts(rows: list[dict[int, int]]) -> SparseCounts:
    feature_ids = np.array(sorted({key for row in rows for key in row}), dtype=np.uint64)
    columns = {int(key): col for col, key in enumerate(feature_ids)}
    indices, values, offsets = [], [], [0]
    for row in rows:
        for key, value in row.items():
            indices.append(columns[key])
            values.append(value)
        offsets.append(len(indices))
    counts = csr_matrix((values, indices, offsets), shape=(len(rows), len(columns)), dtype=np.float64)
    counts.sort_indices()
    squared_norms = np.asarray(counts.multiply(counts).sum(axis=1)).ravel()
    if not np.isfinite(squared_norms).all() or np.any(squared_norms <= 0):
        raise ValueError("Invalid fingerprint squared norm")
    return SparseCounts(feature_ids, counts, squared_norms)


def count_features(smiles: Iterable[str]) -> CountFeatures:
    """Featurize SMILES in row order, preserving repeat-unit attachment atoms."""
    if isinstance(smiles, str):
        raise TypeError("Expected an iterable of SMILES rows")
    morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2)
    atom_pair = rdFingerprintGenerator.GetAtomPairGenerator(use2D=True)
    morgan_rows, atom_pair_rows = [], []
    for index, value in enumerate(smiles):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Missing repeat-unit SMILES at row {index}")
        mol = Chem.MolFromSmiles(value)
        if mol is None:
            raise ValueError(f"Invalid repeat-unit SMILES at row {index}: {value!r}")
        for generator, rows in ((morgan, morgan_rows), (atom_pair, atom_pair_rows)):
            counts = generator.GetSparseCountFingerprint(mol).GetNonzeroElements()
            if not counts or min(counts.values()) <= 0:
                raise ValueError(f"Empty or invalid count fingerprint at row {index}: {value!r}")
            rows.append(counts)
    if not morgan_rows:
        raise ValueError("Expected at least one SMILES row")
    return CountFeatures(_sparse_counts(morgan_rows), _sparse_counts(atom_pair_rows))


def _tanimoto(query: SparseCounts, train: SparseCounts) -> np.ndarray:
    left, right = query.counts, train.counts
    if not np.array_equal(query.feature_ids, train.feature_ids):
        _, query_cols, train_cols = np.intersect1d(
            query.feature_ids, train.feature_ids, assume_unique=True, return_indices=True
        )
        left, right = left[:, query_cols], right[:, train_cols]
    dot = (left @ right.T).toarray()
    # A feature unique to the query contributes to its norm even though its dot product is zero.
    denominator = query.squared_norms[:, None] + train.squared_norms[None, :] - dot
    if not np.isfinite(denominator).all() or np.any(denominator <= 0):
        raise ValueError("Invalid generalized Tanimoto denominator")
    return dot / denominator


def count_kernel(query: CountFeatures, train: CountFeatures) -> np.ndarray:
    """Return a dense float64 query-by-training Gram matrix in the original row orders."""
    return 0.5 * (_tanimoto(query.morgan, train.morgan) + _tanimoto(query.atom_pair, train.atom_pair))
