"""Radial statistics aligned by canonical atom, periodic image and physical bonds."""
from collections import Counter
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

from scripts.chain_common import (OUT, ROOT, CACHE, TRIMER, SOURCE, TASKS, read_json, write, sha256, require)

CENTERS = np.array([1.25, 1.5, 2.4, 3.2, 4., 5., 6., 8., 10., 14.])
WIDTHS = np.array([.12, .16, .3, .45, .55, .7, .9, 1.1, 1.5, 2.5])
SIZE = 21 * 2 * 7 * len(CENTERS)


def radial(numbers, offsets, edges, views):
    """Same physical pair in every frame. Aggregate *after* measuring its variation."""
    n = len(numbers)
    mid = np.flatnonzero(offsets == 0)
    graph = csr_matrix((np.ones(edges.shape[1]), edges), shape=(n, n))
    hops = shortest_path(graph, directed=False, indices=mid, unweighted=True)
    require(np.isfinite(hops).all() and len(mid) > 0, 'incomplete heavy-atom topology')
    i, j = np.nonzero(hops)
    bucket = np.searchsorted([1, 2, 3, 5, 9, 15], hops[i, j])
    i = mid[i]
    groups = {6: 0, 7: 1, 8: 2, 16: 3, 9: 4, 17: 4, 35: 4, 53: 4}
    kinds = np.array([groups.get(z, 5) for z in numbers])
    a, b = np.minimum(kinds[i], kinds[j]), np.maximum(kinds[i], kinds[j])
    classes = (b * (b + 1) // 2 + a) * 2 + (offsets[j] != 0)
    bins = classes * 7 + bucket
    xyz = np.asarray(views, np.float64)
    require(xyz.ndim == 3 and xyz.shape[1:] == (n, 3) and np.isfinite(xyz).all(), 'positions')
    distance = np.linalg.norm(xyz[:, i] - xyz[:, j], axis=-1)
    values = np.exp(-.5 * ((distance[..., None] - CENTERS) / WIDTHS)**2)

    def pool(v):
        return np.stack([np.bincount(bins, w, minlength=294) for w in v.T]).ravel()

    mean = pool(values.mean(axis=0))
    return pool(values[0]), mean, np.concatenate((mean, pool(values.std(axis=0))))


def read_item(item, source, original, task, row):
    from scripts.chainwindow_trimer_fit_data import geometry_delta
    if not item['C0']:
        return np.zeros(SIZE), np.zeros(SIZE), np.zeros(2*SIZE)
    key, smi = item['key'], item['smiles']
    path = TRIMER/'downstream_geometry_r2/records'/f'{key}.npz'
    require(sha256(path) == item['raw_sha256'], 'raw geometry checksum')
    with np.load(path) as archive:
        r = {k: archive[k] for k in archive.files}
    frozen = source.get(key)
    sample = original.get(task, row, key, smi)
    original.memory.pop(original.rows[task][row]['cache_key'])
    # Reuse the existing bijection, element, isotope, seam and C0 replay checks.
    _, c0 = geometry_delta(frozen, dict(sample, smiles=smi), r)
    require(c0 == item['c0_sha256'] and item['slots'] == [i for i in (1, 2) if r[f'valid{i}']], 'view identity')
    views = [frozen.trimer.trimer_pos.numpy()[r['trimer_atom_index']]]
    views.extend(r[f'pos{i}'] for i in item['slots'])
    return radial(r['atomic_numbers'], r['ru_offset'], r['edge_index'], views)


def prepare():
    import torch
    from src.dataset.ua3d_ph_r2 import StructureReader
    from src.dataset.ua3d_pcgr_recovery_r1 import InputCache
    torch.set_num_threads(1)
    dest = OUT/'geometry'
    dest.mkdir()
    path = TRIMER/'fit/inputs/manifest.json'
    structures = read_json(path)['structures']
    rows = read_json(CACHE/'rows.json')
    original, source = InputCache(CACHE), StructureReader(ROOT/SOURCE)
    data, coverage = {}, Counter()
    try:
        for task in TASKS:
            keys = []
            for idx, row in enumerate(rows[task]):
                k = row['key']
                item = structures[k]
                require((k, row['smiles'], row['available']) == (item['key'], item['smiles'], item['C0']), k)
                if k not in data:
                    data[k] = read_item(item, source, original, task, idx)
                keys.append(k)
                coverage[int(item['C0']) + len(item['slots'])] += 1
            arrays = {}
            for index, name in enumerate('SMD'):
                block = np.stack([data[k][index] for k in keys])
                norm = np.linalg.norm(block, axis=1, keepdims=True)
                require(np.isfinite(block).all() and
                        np.array_equal(norm[:, 0] > 0, [r['available'] for r in rows[task]]), task)
                arrays[name] = np.divide(block, norm, out=np.zeros_like(block), where=norm > 0)
            np.savez(dest/f'{task}.npz', keys=keys, **arrays)
            print(task, len(data), coverage)
    finally:
        source.close()
        original.close()
    require(coverage == {3:5858, 2:2, 0:15} and len(data) == 3654, 'coverage')
    write(dest/'manifest.json', dict(inputs={str(path.relative_to(ROOT)):sha256(path)}, coverage=coverage,
          outputs={p.name:sha256(p) for p in dest.glob('*.npz')}))


if __name__ == '__main__':
    prepare()
