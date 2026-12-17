"""Materialize the registered MCP targets in immutable, resumable CPU chunks."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

import lmdb
import numpy as np

from src.dataset.ph_stability_cache import (DEFAULT_SOURCE, N_ROWS, N_SELECTED, SCHEMA, TargetCache,
    bundle_files, digest, normalized_targets, safe_output, selected_slots, source_fingerprint,
    target_source_hashes, template_geometry)
from src.dataset.ph_stability_targets import WIDTHS, geometry_targets
from src.dataset.ua2d_fast_pretrain import decode_template
from src.training.glt_dual_runtime import require_tmux

CHUNK = 32


def write_json(path, data):
    temp = path.with_suffix('.writing')
    with temp.open('w') as out:
        json.dump(data, out, sort_keys=True, allow_nan=False)
        out.write('\n')
        out.flush()
        os.fsync(out.fileno())
    os.replace(temp, path)


def chunk_data(tx, keys, source_rows, slots):
    arrays = {f'{group}_{kind}': [] for group in WIDTHS for kind in ('values', 'mask')}
    for index in slots:
        key = keys[index].tobytes()
        try:
            payload = tx.get(key)
            if payload is None:
                raise KeyError('PT template is absent')
            record = decode_template(payload)
            if record['sample_key'] != key or record['source_row'] != int(source_rows[index]):
                raise ValueError('PT source identity mismatch')
            values, masks = geometry_targets(*template_geometry(record))
            for g, width in WIDTHS.items():
                value, valid = np.asarray(values[g]), np.asarray(masks[g])
                if value.shape != (width,) or valid.shape != (width,) or valid.dtype != np.bool_:
                    raise ValueError(f'target schema mismatch: {g}')
                if not np.isfinite(value[valid]).all():
                    raise FloatingPointError(g)
                arrays[f'{g}_values'].append(np.where(valid, value, 0).astype(np.float32))
                arrays[f'{g}_mask'].append(valid)
        except Exception as exc:
            raise ValueError(f'PT slot {index}, source row {source_rows[index]}, key {key.hex()}') from exc
    return dict(slots=slots, **{k: np.stack(v) for k, v in arrays.items()})


def prepare_locked(folder):
    if folder.exists():
        TargetCache(folder, verify=True)
        return
    root = DEFAULT_SOURCE
    keys = np.load(root / 'keys.npy', mmap_mode='r', allow_pickle=False)
    rows = np.load(root / 'source_rows.npy', mmap_mode='r', allow_pickle=False)
    if (len(keys), len(rows)) != (N_ROWS, N_ROWS):
        raise ValueError('unexpected PI1M membership')
    slots = selected_slots(keys, N_SELECTED)
    registry = dict(schema=SCHEMA, rows=N_ROWS, selected=N_SELECTED, widths=dict(WIDTHS),
                    source=source_fingerprint(root), target_sources=target_source_hashes(),
                    slot_digest=hashlib.sha256(slots.tobytes()).hexdigest())
    pending = safe_output(folder.with_name(folder.name + '.pending'))
    pending.mkdir(exist_ok=True)
    if any(path.is_symlink() for path in pending.rglob('*')):
        raise ValueError('unexpected symlink inside the cache staging directory')
    chunks = pending / 'chunks'
    chunks.mkdir(exist_ok=True)
    registration = pending / 'registry.json'
    if registration.exists():
        if json.loads(registration.read_text()) != registry:
            raise ValueError('incomplete cache belongs to another geometry or dataset revision')
    else:
        write_json(registration, registry)
    with lmdb.open(str(root / 'templates.lmdb'), readonly=True, create=False, lock=False,
                   readahead=False) as env, env.begin() as tx:
        if tx.stat()['entries'] != N_ROWS:
            raise ValueError('PT database row count changed')
        for start in range(0, len(slots), CHUNK):
            target = chunks / f'{start:05d}.npz'
            if target.exists():
                continue
            data = chunk_data(tx, keys, rows, slots[start:start+CHUNK])
            temp = target.with_suffix('.writing')
            with temp.open('wb') as out:
                np.savez(out, **data)
                out.flush()
                os.fsync(out.fileno())
            os.replace(temp, target)
            write_json(pending / 'progress.json', dict(processed=start+len(data['slots']), time=time.time()))
    np.save(pending / 'slots.npy', slots, allow_pickle=False)
    scales = {}
    for group, width in WIDTHS.items():
        raw = np.empty((len(slots), width), dtype=np.float32)
        valid = np.empty(raw.shape, dtype=bool)
        for start in range(0, len(slots), CHUNK):
            part = slice(start, start+CHUNK)
            with np.load(chunks / f'{start:05d}.npz', allow_pickle=False) as block:
                if not np.array_equal(block['slots'], slots[part]):
                    raise ValueError(f'chunk slot identity {start}')
                v, m = block[group+'_values'], block[group+'_mask']
                if v.shape != raw[part].shape or m.shape != v.shape or v.dtype != raw.dtype or m.dtype != valid.dtype:
                    raise ValueError(f'chunk schema {start}, {group}')
                raw[part], valid[part] = v, m
        out, mean, scale, count = normalized_targets(raw, valid)
        np.save(pending / (group+'_values.npy'), out, allow_pickle=False)
        np.save(pending / (group+'_mask.npy'), valid, allow_pickle=False)
        scales.update({group+'_mean': mean, group+'_scale': scale, group+'_count': count})
    np.savez(pending / 'scales.npz', **scales)
    manifest = dict(registry, status='COMPLETE', sha256={f: digest(pending / f) for f in bundle_files()})
    write_json(pending / 'manifest.json', manifest)
    TargetCache(pending, verify=True)
    os.rename(pending, folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    require_tmux()
    folder = safe_output(args.out)
    folder.parent.mkdir(parents=True, exist_ok=True)
    lock_path = folder.with_name(folder.name+'.lock')
    if lock_path.is_symlink():
        raise ValueError('unexpected cache lock symlink')
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare_locked(folder)


if __name__ == '__main__':
    main()
