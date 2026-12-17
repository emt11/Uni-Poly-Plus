"""Label-free periodic fingerprints and PT targets for UA3D-CHAIN."""
import hashlib
import json
from multiprocessing import get_context

import numpy as np

from scripts.chain_common import CACHE, OUT, ROOT, TASKS, read_json, sha256, require, write
from scripts.periodic_readout import periodic_counts, _sparse_counts, _tanimoto

TARGETS = ROOT/'results/ua3d_ph_stability_20261210/targets-r1'
PI1M = ROOT/'data/processed/mcl_ph_r4_20260930/pi1m_direct_01.staging/records.jsonl'


def dense(counts):
    result = np.zeros((2, 1024), dtype=np.float64)
    for slot, group in enumerate(counts):
        for token, value in group.items():
            result[slot, token % 1024] += value
    return np.sqrt(result / result.sum(axis=1, keepdims=True)).ravel().astype(np.float32)


def encode(smiles):
    return dense(periodic_counts(smiles))


def prepare():
    from src.dataset.ph_stability_cache import DEFAULT_SOURCE, TargetCache, normalized_targets
    out = OUT/'structure'
    out.mkdir()
    manifest = TARGETS/'manifest.json'
    require(sha256(manifest) == 'b1df660dc8fefe14254a9343dadd3161860516b07ffad5e4525763f09c3d2636', 'PT targets')
    cache = TargetCache(TARGETS, verify=True)
    keys = np.load(DEFAULT_SOURCE/'keys.npy')[cache.slots]
    sources = np.load(DEFAULT_SOURCE/'source_rows.npy')[cache.slots]
    table = read_json(CACHE/'rows.json')
    downstream = {r['key'] for records in table.values() for r in records}
    indices = {int(index): pos for pos, index in enumerate(sources)}
    smiles = [None] * len(indices)
    require(len(indices) == 32768 and len(downstream) == 3654, 'source count')
    with PI1M.open() as file:
        for line in file:
            row = json.loads(line)
            j = indices.get(row['source_index'])
            if j is None:
                continue
            smi = row['normalized_smiles']
            require(row['pretrain_role'] == 'train' and smiles[j] is None and
                    row['sample_key'] == keys[j].tobytes().hex() == hashlib.sha256(smi.encode()).hexdigest(),
                    f'pretrain join {j}')
            smiles[j] = smi
    require(all(smiles), 'PI1M coverage')
    keep = np.array([k.tobytes().hex() not in downstream for k in keys])
    print('PT overlap removed', (~keep).sum(), flush=True)
    y, valid = (v[keep] for v in cache.arrays['geometry'])
    y = normalized_targets(y, valid)[0]
    require(y.shape == (keep.sum(), 112) and valid.any(axis=1).all(), 'geometry shape')
    with get_context('fork').Pool(8) as pool:
        x = np.empty((keep.sum(), 2048), np.float32)
        for i, v in enumerate(pool.imap(encode, np.asarray(smiles)[keep].tolist(), 32)):
            x[i] = v
            if i % 4096 == 0:
                print('encoded', i)
        require(np.isfinite(x).all(), 'PT input')
        np.savez(out/'pt.npz', keys=keys[keep], x=x, y=y, valid=valid, slots=cache.slots[keep])
        unique = {r['key']: r['smiles'] for records in table.values() for r in records}
        counts = dict(zip(unique, pool.map(periodic_counts, list(unique.values()), 16), strict=True))
    for task in TASKS:
        rows = [counts[r['key']] for r in table[task]]
        gram = 0.
        for component in zip(*rows):
            sparse = _sparse_counts(component)
            gram = gram + .5 * _tanimoto(sparse, sparse)
        require(np.isfinite(gram).all() and np.allclose(gram.diagonal(), 1), task)
        np.savez(out/f'{task}.npz', keys=[r['key'] for r in table[task]], gram=gram,
                 x=np.stack([dense(r) for r in rows]))
        print(task, len(rows))
    write(out/'manifest.json', dict(inputs={str(f.relative_to(ROOT)):sha256(f)
          for f in (CACHE/'rows.json', manifest, PI1M)}, excluded=int((~keep).sum()), retained=len(x),
          outputs={f.name:sha256(f) for f in out.glob('*.npz')}))


if __name__ == '__main__':
    prepare()
