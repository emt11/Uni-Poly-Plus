"""Frozen, PT-only geometry targets indexed by PI1M logical slot."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from src.dataset.ph_stability_targets import WIDTHS

SCHEMA = 'ph-stability-targets-v1'
N_ROWS = 910756
N_SELECTED = 32768
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / 'results/ua3d_optimization_20261124/shared_pt/r1/pt_templates'
DOMAIN = b'UA3D-PH-STABILITY-20261210/r1/geometry\x00'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def safe_output(path):
    path = Path(path).resolve()
    protected = (ROOT / 'data').resolve()
    if path == protected or protected in path.parents:
        raise ValueError('data/ is read only')
    return path


def selected_slots(keys, count):
    if keys.ndim != 1 or keys.dtype != np.dtype('V32') or not 0 < count <= len(keys):
        raise ValueError('invalid sample-key array or selection size')
    if len(np.unique(keys)) != len(keys):
        raise ValueError('duplicate PI1M sample key')
    hashes = np.fromiter((hashlib.sha256(DOMAIN + k.tobytes()).digest() for k in keys),
                         dtype='V32', count=len(keys))
    return np.sort(np.argsort(hashes, kind='stable')[:count]).astype(np.int64)


def template_geometry(record):
    """Recover the finite, mapped physical heavy atoms and unique physical bonds."""
    from src.dataset.ua3d_spatial import physical_topology
    clean = record['clean']
    if not bool(clean.geometry_valid):
        raise ValueError('qualified template missing geometry')
    endpoints = torch.stack([record['endpoint_a'], record['endpoint_b']])
    topo = physical_topology(endpoints, clean.bond_z_a, clean.bond_z_b, len(record['positions']))
    ids = topo['ids']
    z = torch.empty(len(record['positions']), dtype=torch.long)
    z[endpoints[0]] = clean.bond_z_a.long()
    z[endpoints[1]] = clean.bond_z_b.long()
    bonds = np.unique(np.sort(topo['bonds'].T.numpy(), axis=1), axis=0)
    return record['positions'][ids].numpy().astype(np.float64), z[ids].numpy(), bonds


def target_source_hashes():
    paths = ('src/dataset/ph_stability_targets.py', 'src/dataset/ph_stability_cache.py',
             'src/dataset/ua3d_spatial.py', 'src/dataset/ua2d_fast_pretrain.py',
             'scripts/ph_stability_prepare.py')
    return {name: digest(ROOT / name) for name in paths}


def bundle_files():
    return ['slots.npy', 'scales.npz', *(f'{g}_{k}.npy' for g in WIDTHS for k in ('values', 'mask'))]


class TargetCache:
    """Memory-mapped cache. Unselected records have explicitly inactive objectives."""
    def __init__(self, cache_dir, verify=False):
        folder = Path(cache_dir)
        meta = json.loads((folder / 'manifest.json').read_text())
        if (meta.get('schema'), meta.get('status'), meta.get('rows'), meta.get('selected'),
                meta.get('widths')) != (SCHEMA, 'COMPLETE', N_ROWS, N_SELECTED, dict(WIDTHS)):
            raise ValueError('geometry cache registry mismatch')
        if set(meta['sha256']) != set(bundle_files()):
            raise ValueError('geometry cache inventory mismatch')
        if verify:
            if any(digest(folder / key) != val for key, val in meta['sha256'].items()):
                raise ValueError('geometry cache digest mismatch')
            verify_source(meta)
        self.widths = dict(WIDTHS)
        self.slots = np.load(folder / 'slots.npy', allow_pickle=False)
        if (self.slots.dtype != np.int64 or self.slots.shape != (N_SELECTED,)
                or self.slots[0] < 0 or self.slots[-1] >= N_ROWS or np.any(np.diff(self.slots) <= 0)):
            raise ValueError('invalid logical slots')
        if hashlib.sha256(self.slots.tobytes()).hexdigest() != meta['slot_digest']:
            raise ValueError('stored slots differ from the registered sampling')
        self.arrays = {}
        for group, width in self.widths.items():
            values, masks = [np.load(folder / f'{group}_{kind}.npy', mmap_mode='r', allow_pickle=False)
                             for kind in ('values', 'mask')]
            if (values.shape != (N_SELECTED, width) or masks.shape != values.shape or
                    values.dtype != np.float32 or masks.dtype != np.bool_):
                raise ValueError(f'invalid cached fields for {group}')
            self.arrays[group] = values, masks

    def lookup(self, logical_slots):
        slots = np.asarray(logical_slots)
        if slots.ndim != 1 or slots.dtype.kind not in 'iu' or np.any((slots < 0) | (slots >= N_ROWS)):
            raise ValueError('invalid batch slots')
        idx = np.searchsorted(self.slots, slots).clip(max=len(self.slots) - 1)
        hit = self.slots[idx] == slots
        values, masks = {}, {}
        for group, (array, mask) in self.arrays.items():
            valid = mask[idx] & hit[:, None]
            masks[group] = torch.from_numpy(valid)
            values[group] = torch.from_numpy(np.where(valid, array[idx], np.float32(0)))
        return values, masks


def source_fingerprint(root):
    db = (root / 'templates.lmdb/data.mdb').stat()
    return dict(path=str(root.resolve()), keys=digest(root / 'keys.npy'),
                rows=digest(root / 'source_rows.npy'), metadata=digest(root / 'metadata.json'),
                lmdb_size=db.st_size, lmdb_mtime_ns=db.st_mtime_ns)


def verify_source(meta):
    root = DEFAULT_SOURCE
    if meta['source'] != source_fingerprint(root) or meta['target_sources'] != target_source_hashes():
        raise ValueError('geometry target code or source LMDB registry changed')
    keys = np.load(root / 'keys.npy', mmap_mode='r', allow_pickle=False)
    slots = selected_slots(keys, N_SELECTED)
    if hashlib.sha256(slots.tobytes()).hexdigest() != meta['slot_digest']:
        raise ValueError('registered sampling differs')


def normalized_targets(raw, valid):
    if valid.dtype != np.bool_ or raw.shape != valid.shape or not np.isfinite(raw[valid]).all():
        raise ValueError('invalid geometry target values or mask')
    count = valid.sum(axis=0)
    divisor = np.maximum(count, 1)
    mean = np.where(valid, raw, 0).sum(axis=0, dtype=np.float64) / divisor
    centered = np.where(valid, raw - mean, 0)
    scale = np.sqrt((centered ** 2).sum(axis=0) / divisor)
    scale[scale == 0] = 1
    out = (centered / scale).astype(np.float32)
    if not np.isfinite(out).all():
        raise FloatingPointError('non-finite standardized target')
    return out, mean, scale, count
