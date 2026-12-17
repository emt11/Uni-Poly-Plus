"""Deterministic periodic kernel and optional frozen BASE / ADD256 features.

No experiment entry point. Callers must pass training rows from one named fold
in the registered order. A readout never accesses validation or TEST labels.
"""
from collections import Counter, deque
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from rdkit import Chem
from scipy.linalg import solve

from scripts.base_count_kernel import SparseCounts, _sparse_counts, _tanimoto
from scripts.base_periodic_kernel import _trimer, _wl_id

RIDGE = 0.05


def _token(*fields):
    return _wl_id(repr(fields).encode("ascii"))


@lru_cache(maxsize=4096)
def periodic_counts(smiles):
    """WL environments and atom-pair distances on the lifted periodic graph."""
    atoms, graph = _trimer(smiles)
    n = len(atoms)
    # Reuse the project's seam chemistry, discarding the two terminal boundaries.
    # Edges of the central unit define translations even for *C* and *CC*.
    edges = [[(bond, j % n, j // n - 1) for bond, j in row] for row in graph[n:2*n]]
    kinds = [(a.GetAtomicNum(), a.GetIsAromatic(), a.GetFormalCharge(),
              a.GetTotalNumHs(includeNeighbors=True)) for a in atoms]
    colors = [_token(0, kind) for kind in kinds]
    local = Counter(colors)
    for radius in (1, 2, 3):
        colors = [_token(radius, colors[i], sorted((bond, colors[j]) for bond, j, _ in row))
                  for i, row in enumerate(edges)]
        local.update(colors)

    # The second channel is a connectivity proxy, not an electronic calculation.
    pi = [a.GetIsAromatic() or a.GetHybridization() in (Chem.HybridizationType.SP,
                                                       Chem.HybridizationType.SP2) for a in atoms]
    pairs = Counter()
    for start in range(n):
        for restricted in (False, True):
            if restricted and not pi[start]:
                continue
            queue = deque([(start, 0, 0)])
            seen = {(start, 0)}
            while queue:
                i, offset, depth = queue.popleft()
                if depth == 12:
                    continue
                for _, j, shift in edges[i]:
                    state = (j, offset + shift)
                    if state in seen or (restricted and not pi[j]):
                        continue
                    seen.add(state)
                    queue.append((*state, depth + 1))
                    pair = sorted((kinds[start][:2], kinds[j][:2]))
                    pairs[_token(restricted, depth + 1, pair)] += 1
    # Use densities so writing several identical units together preserves counts.
    return tuple({key: count / n for key, count in group.items()} for group in (local, pairs))


@dataclass(frozen=True)
class Features:
    local: SparseCounts
    pairs: SparseCounts
    endpoint: str | None
    z: np.ndarray | None
    available: np.ndarray | None


def features(smiles, *, endpoint=None, z=None, available=None):
    """Create one row-aligned block. No label or cohort statistics are used."""
    if isinstance(smiles, str):
        raise TypeError("expected a sequence of repeat units")
    counts = [periodic_counts(s) for s in smiles]
    if not counts:
        raise ValueError("empty input")
    if endpoint is None:
        if z is not None or available is not None:
            raise ValueError("structure-only model received modal features")
    else:
        z = np.asarray(z, dtype=np.float64)
        available = np.asarray(available)
        if (z.shape != (len(counts), 3, 256) or not np.isfinite(z).all()
                or available.dtype != np.bool_ or available.shape != z.shape[:2]
                or not available[:, [0, 2]].all() or np.any(z[~available])):
            raise ValueError("invalid modalities or nonzero absent geometry")
    local, pairs = zip(*counts)
    return Features(_sparse_counts(local), _sparse_counts(pairs), endpoint, z, available)


def _modal_kernel(left, right, branch):
    """Center on available training rows only. Missing 3D maps to a zero vector."""
    valid = right.available[:, branch]
    if not valid.any():
        raise ValueError("no available training rows for modality")
    mean = right.z[valid, branch].mean(axis=0)

    def unit(block):
        mask = block.available[:, branch, None]
        values = np.where(mask, block.z[:, branch] - mean, 0.)
        norm = np.linalg.norm(values, axis=1, keepdims=True)
        return np.divide(values, norm, out=np.zeros_like(values), where=norm > 0)

    cosine = unit(left) @ unit(right).T
    return 0.5 * (cosine + cosine**2)


def kernel(query, train):
    """Compute a query-by-train block with fixed, positive kernel weights."""
    if query.endpoint != train.endpoint:
        raise ValueError("different encoder endpoints")
    structure = 0.5 * (_tanimoto(query.local, train.local) + _tanimoto(query.pairs, train.pairs))
    if train.endpoint is None:
        return structure
    modal = sum(_modal_kernel(query, train, i) for i in range(3)) / 3
    return 0.5 * (structure + modal)


def ridge_system(gram, rhs):
    """Solve the regularized linear system with an unpenalized intercept."""
    gram = np.asarray(gram, dtype=np.float64)
    rhs = np.asarray(rhs, dtype=np.float64)
    n = rhs.size
    if (n < 2 or rhs.shape != (n,) or gram.shape != (n, n)
            or not np.isfinite(gram).all() or not np.isfinite(rhs).all()
            or not np.allclose(gram, gram.T, rtol=0, atol=1e-12)):
        raise ValueError("invalid ridge system")
    system = gram.copy()
    system.flat[::n + 1] += RIDGE
    dual, ones = solve(system, np.column_stack((rhs, np.ones(n))), assume_a="pos").T
    intercept = dual.sum() / ones.sum()
    alpha = dual - intercept * ones
    if (not np.isfinite(alpha).all() or abs(alpha.sum()) > 1e-8
            or not np.allclose(system @ alpha + intercept, rhs, rtol=1e-9, atol=1e-9)):
        raise ArithmeticError("ridge residual mismatch")
    return alpha, float(intercept)


@dataclass(frozen=True)
class PeriodicReadout:
    train: Features
    alpha: np.ndarray
    intercept: float
    mean: float
    scale: float

    @classmethod
    def fit_train(cls, train, labels):
        y = np.asarray(labels, dtype=np.float64)
        if y.shape != (train.local.counts.shape[0],) or not np.isfinite(y).all() or y.std() <= 0:
            raise ValueError("invalid training targets")
        mean, scale = float(y.mean()), float(y.std())
        alpha, intercept = ridge_system(kernel(train, train), (y - mean) / scale)
        return cls(train, alpha, intercept, mean, scale)

    def predict(self, query):
        values = self.mean + self.scale * (kernel(query, self.train) @ self.alpha + self.intercept)
        if not np.isfinite(values).all():
            raise ArithmeticError("nonfinite readout")
        return values
