"""One controlled second-order term added to the fifteen RESPONSE D terms."""
import numpy as np
import torch
from torch.nn.functional import normalize

from scripts import response_gp as gp
from scripts.chainmap_common import require
from scripts.chainmap_kernel import ORIGINAL
from scripts.response_axis import sequences

ARMS = ('SORT_SEP', 'SORT_CROSS', 'TRUE_SEP', 'TRUE_CROSS')
EXTRA = 'order_field'
SLOTS = ORIGINAL + (EXTRA,)
PAIRS = ((3, 2), (1, 0), (3, 1), (2, 0))


def sorted_vectors(rows, original):
    """sequences returns the sorted control FIRST. Check the other half bytewise."""
    ordered = original.detach().cpu().numpy()
    control = []
    for row, ref in zip(rows, ordered, strict=True):
        scrambled, real = sequences(row['smiles'])
        require(np.array_equal(ref, real), 'order feature mismatch')
        control.append(scrambled)
    return torch.as_tensor(np.stack(control), device=original.device)


def centered(matrix, good_train, good_query, stats=None):
    """Center and scale against valid train only. Reuse frozen column means for query."""
    require(matrix.dtype == torch.float64 and matrix.shape == (len(good_query), len(good_train))
            and good_query.dtype == good_train.dtype == torch.bool, 'center schema')
    row = matrix[:, good_train].mean(1)
    if stats is None:
        require(torch.equal(good_query, good_train) and good_train.sum() >= 2, 'valid training set')
        grand = row[good_train].mean()
        scale = matrix.diagonal()[good_train].mean() - grand
        require(torch.isfinite(scale) and scale > 1e-10, 'degenerate centered kernel')
        stats = dict(column=row.cpu(), grand=float(grand), scale=float(scale))
    column = stats['column'].to(matrix.device)
    require(column.shape == good_train.shape and stats['scale'] > 1e-10, 'frozen center')
    result = (matrix - row[:, None] - column[None, :] + stats['grand']) / stats['scale']
    require(torch.isfinite(result).all(), 'nonfinite centered kernel')
    return result.masked_fill(~(good_query[:, None] & good_train[None, :]), 0.), stats


def bank(arrays, latent, train, query, stats=None):
    fitting = stats is None
    require(not fitting or torch.equal(query, train), 'training-only centering')
    base = dict(gp.covariances('D', arrays, latent, train, query))
    require(tuple(base) == ORIGINAL, 'D recipe mismatch')
    require(torch.allclose(order_similarity(arrays['O'], train, query), base['order'],
                           atol=1e-12, rtol=1e-12), 'order similarity mismatch')
    extra, frozen = additions(arrays, train, query, base, stats)
    return base, extra, frozen


def order_similarity(x, train, query):
    v = normalize(x.double(), dim=1)
    cos = v[query] @ v[train].T
    return cos / (2. - cos)


def additions(arrays, train, query, base, stats=None):
    fitting = stats is None
    require(not fitting or torch.equal(query, train), 'training-only centering')
    raw = dict(sorted=order_similarity(arrays['sorted'], train, query), order=base['order'],
               response=base['response'], tensor=base['tensor'])
    valid = arrays['valid']
    normalized, frozen = {}, {}
    for name, matrix in raw.items():
        normalized[name], frozen[name] = centered(matrix, valid[train], valid[query],
                                                None if fitting else stats[name])
    field = (normalized['response'] + normalized['tensor']) / 2
    extra = {}
    for prefix, key in [('SORT', 'sorted'), ('TRUE', 'order')]:
        g = normalized[key]
        extra[prefix + '_SEP'] = (g.square() + field.square()) / 2
        extra[prefix + '_CROSS'] = g * field
    require(all(torch.isfinite(x).all() for x in (*base.values(), *extra.values())), 'kernel finite')
    return extra, frozen


def diagnostics(extra):
    """Participation ratio effective rank and Frobenius alignment of the new terms."""
    norms = {k: torch.linalg.vector_norm(v) for k, v in extra.items()}
    ranks, changes = {}, {}
    for name, mat in extra.items():
        require(torch.allclose(mat, mat.T, atol=1e-10, rtol=1e-10), 'asymmetric Gram')
        ranks[name] = float((mat.trace() / norms[name].clamp_min(1e-30)).square())
    for i, j in PAIRS:
        a, b = ARMS[i], ARMS[j]
        delta = extra[a] - extra[b]
        norm = norms[a] * norms[b]
        changes[a + '-' + b] = dict(
            relative=float(torch.linalg.vector_norm(delta) / norms[b].clamp_min(1e-30)),
            changed_rows=int((delta.abs().amax(1) > 1e-10).sum()),
            alignment=float((extra[a] * extra[b]).sum() / norm) if norm > 0 else None)
    return dict(ranks=ranks, changes=changes)


def fit(base, extra, pilot, rhs):
    """Reuse the original 0.92/16 prior and REML solver, then solve on ALL training rows."""
    terms = dict(base, **{EXTRA: extra})
    require(tuple(terms) == SLOTS and len(pilot) == min(len(rhs), gp.PILOT), 'slot or pilot count')
    chosen = {k: x[pilot[:, None], pilot[None, :]] for k, x in terms.items()}
    solution = gp.amplitudes(chosen, rhs[pilot].cpu().numpy())
    matrix = gp.combine(solution, terms.items())
    require(torch.allclose(matrix, matrix.T, atol=1e-10, rtol=1e-10), 'asymmetric solve')
    matrix.diagonal().add_(solution['noise'])
    chol = torch.linalg.cholesky(matrix)
    dual, u = torch.cholesky_solve(torch.stack([rhs, torch.ones_like(rhs)], 1), chol).T
    offset = dual.sum() / u.sum()
    alpha = dual - offset * u
    estimate = matrix @ alpha + offset
    require(alpha.sum().abs() < 1e-6 and torch.allclose(estimate, rhs, atol=1e-7, rtol=1e-7),
            'failed solve')
    scales = {k: max(.03, float(v.diagonal().mean() - v.mean())) for k, v in chosen.items()}
    return dict(**solution, alpha=alpha.cpu(), offset=float(offset), scales=scales,
                residual_max=float((estimate - rhs).abs().max()))


def predict(state, base, extra):
    terms = dict(base, **{EXTRA: extra})
    require(tuple(terms) == SLOTS, 'query slots')
    mat = gp.combine(state, terms.items())
    return mat @ state['alpha'].to(mat.device) + state['offset']
