"""Rebuild the archived RESPONSE pretraining input from its retained sources."""

import hashlib
import json
from multiprocessing import get_context

import numpy as np

from scripts.chain_common import CACHE, ROOT, read_json, require, sha256, write
from scripts.chain_features import PI1M, TARGETS, encode
from scripts.response_axis import sequences
from scripts.response_common import OUT as RESPONSE, checked


def encode_row(smiles):
    return encode(smiles), *sequences(smiles)


def prepare(out, workers):
    from src.dataset.ph_stability_cache import DEFAULT_SOURCE, TargetCache, normalized_targets

    require(1 <= workers <= 8, 'O input preparation supports at most eight CPU workers')
    out.mkdir(parents=True, exist_ok=True)
    pending = out / 'input.pending'
    require(not (out / 'input').exists(), 'O input already published')
    pending.mkdir()
    old_registration = RESPONSE / 'pt_registration.json'
    original = read_json(old_registration)['inputs']
    row_list = CACHE / 'rows.json'
    for path in (row_list, PI1M, TARGETS / 'manifest.json'):
        checked(path, original[str(path.relative_to(ROOT))])
    cache = TargetCache(TARGETS, verify=True)
    keys = np.load(DEFAULT_SOURCE / 'keys.npy', mmap_mode='r', allow_pickle=False)[cache.slots]
    source_rows = np.load(DEFAULT_SOURCE / 'source_rows.npy', mmap_mode='r', allow_pickle=False)[cache.slots]
    positions = {int(source): i for i, source in enumerate(source_rows)}
    downstream = {row['key'] for rows in read_json(row_list).values() for row in rows}
    require(len(positions) == len(keys) == 32768 and len(downstream) == 3654
            and not any(key.tobytes().hex() in downstream for key in keys), 'O pretraining cohort mismatch')
    smiles = [None] * len(keys)
    with PI1M.open() as file:
        for line in file:
            row = json.loads(line)
            i = positions.get(row['source_index'])
            if i is None:
                continue
            normalized = row['normalized_smiles']
            require(smiles[i] is None and row['pretrain_role'] == 'train'
                    and row['sample_key'] == keys[i].tobytes().hex() == hashlib.sha256(normalized.encode()).hexdigest(),
                    'O pretraining template identity mismatch')
            smiles[i] = normalized
    require(all(smiles), 'O pretraining template inventory incomplete')
    y, valid = cache.arrays['geometry']
    y = normalized_targets(y, valid)[0]
    require(y.shape == (32768, 112) and valid.any(axis=1).all(), 'O pretraining targets differ')

    x = np.empty((len(keys), 2048), dtype=np.float32)
    a = np.empty((len(keys), 1024), dtype=np.float32)
    o = np.empty_like(a)
    with get_context('fork').Pool(workers) as pool:
        for i, row in enumerate(pool.imap(encode_row, smiles, chunksize=16)):
            x[i], a[i], o[i] = row
            if (i + 1) % 2048 == 0:
                print('O PT inputs encoded', i + 1, flush=True)
    require(all(np.isfinite(block).all() for block in (x, a, o, y)), 'O pretraining input is nonfinite')
    path = pending / 'pt.npz'
    np.savez(path, x=x, A=a, O=o, y=y, valid=valid, keys=keys)
    expected = original[str((RESPONSE / 'axis/pt.npz').relative_to(ROOT))]
    checked(path, expected)
    write(pending / 'manifest.json', dict(sha256=expected, rows=len(keys), old_registration=sha256(old_registration),
          geometry_manifest=sha256(TARGETS / 'manifest.json'), source_records=original[str(PI1M.relative_to(ROOT))],
          code=sha256(ROOT / 'scripts/add_response_gp_prepare.py')))
    pending.rename(out / 'input')
