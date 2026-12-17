"""Attach two optional physical Trimer geometries to the unchanged BASE anchor."""

from copy import copy
import hashlib

import numpy as np
import torch

from scripts.chainwindow_trimer_fit_registry import (
    BATCH, CACHE, DOWN, MATERIALIZED, ORIGINAL_MISSING, OUT, ROOT, RUN, SPLITS, TASKS,
    read, sha, structure_key, write,
)
from src.dataset.glt_dual import dual_glt_collate
from src.dataset.glt_dual_static import materialize_dual_geometry
from src.dataset.ua3d_base_scratch3_r1 import Data as BaseData
from src.dataset.ua3d_pcgr_recovery_r1 import InputCache
from src.dataset.ua3d_ph_r2 import StructureReader
from src.dataset import ua3m_paperfuse as native

GEOMETRY = RUN / 'downstream_geometry_r2'
SLOTS = (1, 2)


def geometry_delta(frozen, item, record):
    """Prove the physical topology join and replace only coordinate-derived features."""
    if frozen.normalized_smiles != item['smiles'] or frozen.final_geometry_status != 'PASS':
        raise ValueError('original BASE structure unavailable or mismatched')
    trimer, topology, static = frozen.trimer, frozen.topology, frozen.static
    if not bool(static['geometry_valid']) or record['smiles'].item() != item['smiles']:
        raise ValueError('Trimer reference or generated SMILES differs')
    atom_z = trimer.trimer_atomic_number.numpy().reshape(-1)
    base = trimer.trimer_base_ru_atom_id.numpy().reshape(-1)
    offset = trimer.trimer_ru_offset.numpy().reshape(-1)
    indices = record['trimer_atom_index']
    if (indices.dtype.kind not in 'iu' or indices.ndim != 1 or
            not np.array_equal(np.sort(indices), np.flatnonzero(atom_z > 1))):
        raise ValueError('generated heavy atom indices differ from full frozen Trimer')
    mapping = {int(b): a for a, b in enumerate(topology.canonical_to_trimer_base_atom_id.tolist())}
    if (not np.array_equal(base[indices], record['base_atom_id']) or
            not np.array_equal(offset[indices], record['ru_offset']) or
            not np.all(np.isin(offset[indices], (-1, 0, 1))) or
            not np.array_equal(atom_z[indices], record['atomic_numbers']) or
            not np.array_equal(trimer.trimer_isotope.numpy()[indices], record['isotope']) or
            not np.array_equal([mapping[b] for b in base[indices]], record['canonical_atom_id'])):
        raise ValueError('generated physical heavy atoms differ from frozen BASE canonical identity')
    lookup = {int(index): local for local, index in enumerate(indices)}
    original = {}
    for (a, b), code in zip(trimer.trimer_edge_index.numpy().T,
                            trimer.trimer_bond_type.numpy().reshape(-1), strict=True):
        if a in lookup and b in lookup:
            key = tuple(sorted((lookup[a], lookup[b])))
            if key in original and original[key] != code:
                raise ValueError('original physical edge has conflicting bond types')
            original[key] = int(code)
    edges = record['edge_index']
    observed = {tuple(sorted(pair)): int(code) for pair, code in zip(
        edges.T.tolist(), record['bond_type'].tolist(), strict=True)}
    if edges.shape != (2, len(original)) or not original or observed != original:
        raise ValueError('physical bond set or chemistry differs')
    anchor = item['three_d']
    if anchor.geometry_mode != 'finite_incident' or anchor.incidence_index.size(1) == 0:
        raise ValueError('BASE uses an unexpected physical pooling graph')
    anchor_fields = materialize_dual_geometry(static, trimer.trimer_pos)
    pa, pb = static['token_pos_index_a'], static['token_pos_index_b']
    selected = static['line_path_mask'] & (static['angle_pos_triplet'][..., 0] >= 0)
    triplets = static['angle_pos_triplet'][selected]
    if not np.isin(np.concatenate((pa, pb, triplets.reshape(-1))), indices).all():
        raise ValueError('BASE bond or angle geometry references an unmapped physical atom')
    a0, b0 = offset[pa] == 0, offset[pb] == 0
    bond_rows = np.arange(len(pa))
    center_atoms = np.concatenate((base[pa[a0]], base[pb[b0]]))
    expected_incidence = np.stack((np.concatenate((bond_rows[a0], bond_rows[b0])),
                                   [mapping[b] for b in center_atoms]))
    if not np.array_equal(expected_incidence, anchor.incidence_index.numpy()):
        raise ValueError('BASE central incident pooling maps a nonmatching atom or physical bond')
    for k in ('bond_distance', 'line_angle'):
        if not torch.equal(anchor[k], anchor_fields[k]):
            raise ValueError(f'frozen C0 {k} does not exactly replay the original BASE carrier')
    record_deltas = {}
    for slot in SLOTS:
        valid, pos = record[f'valid{slot}'], record[f'pos{slot}']
        if valid.shape != () or valid.dtype != np.bool_ or pos.dtype != np.float32:
            raise ValueError(f'slot {slot} validity or coordinate dtype differs')
        if not bool(valid):
            if pos.shape != (0, 3):
                raise ValueError(f'slot {slot} failed geometry has positions')
            continue
        if pos.shape != (len(indices), 3) or not np.isfinite(pos).all():
            raise ValueError(f'slot {slot} passed with malformed coordinates')
        xyz = torch.zeros_like(trimer.trimer_pos)
        xyz[indices] = torch.from_numpy(pos)
        fields = materialize_dual_geometry(static, xyz)
        points = xyz.numpy().astype(np.float64)
        distances = np.linalg.norm(points[pa] - points[pb], axis=1)
        outer_a, center, outer_b = triplets.T
        one, two = points[outer_a] - points[center], points[outer_b] - points[center]
        angles = np.arctan2(np.linalg.norm(np.cross(one, two), axis=1), (one * two).sum(axis=1))
        if (not np.allclose(fields['bond_distance'].numpy(), distances, atol=1e-6, rtol=1e-6) or
                not np.allclose(fields['line_angle'].numpy()[selected], angles, atol=6e-4, rtol=2e-5)):
            raise ValueError(f'slot {slot}: recomputed physical distances/angles disagree')
        for field in ('bond_distance', 'line_angle'):
            if fields[field].shape != anchor[field].shape:
                raise ValueError(f'slot {slot}: {field} shape differs')
            record_deltas[f'{field}{slot}'] = fields[field].numpy()
    c0 = hashlib.sha256(trimer.trimer_pos.numpy().tobytes()).hexdigest()
    return record_deltas, c0


def prepare_inputs():
    """Check all labels-blind geometry joins before publishing the FT cache."""
    torch.set_num_threads(1)
    registration = read(OUT / 'registration.json')
    for path, expected in registration['source_sha256'].items():
        if sha(ROOT / path) != expected:
            raise ValueError(f'original source digest changed: {path}')
    index_path = GEOMETRY / 'index.json'
    index = read(index_path)
    # Both caches are opened read-only. The original FT fold reader still owns labels.
    original, source = InputCache(CACHE), StructureReader(DOWN)
    pending = OUT / 'inputs.pending'
    pending.mkdir(exist_ok=False)
    (pending / 'records').mkdir()
    metadata, task_rows = {}, {}
    try:
        for task in TASKS:
            task_rows[task] = []
            for row, row_info in enumerate(original.rows[task]):
                try:
                    key = structure_key(row_info['smiles'])
                    expected = row not in ORIGINAL_MISSING.get(task, ())
                    if row_info['row'] != row or row_info['available'] != expected:
                        raise ValueError('original 5875-row/15-missing inventory differs')
                    sample = original.get(task, row, row_info['key'], row_info['smiles'])
                    if key not in metadata:
                        entry = dict(smiles=row_info['smiles'], key=row_info['key'], C0=expected,
                                     slots=[], c0_sha256=None, raw_sha256=None, derived_sha256=None)
                        raw_path = GEOMETRY / 'records' / f'{key}.npz'
                        if expected:
                            receipt = read(raw_path.with_suffix('.json'))
                            with np.load(raw_path, allow_pickle=False) as stream:
                                record = {field: stream[field] for field in stream.files}
                            derived, entry['c0_sha256'] = geometry_delta(
                                source.get(row_info['key']), dict(sample, smiles=row_info['smiles']), record)
                            entry['slots'] = [slot for slot in SLOTS if bool(record[f'valid{slot}'])]
                            entry['outcome'] = {str(slot): record[f'outcome{slot}'].item() for slot in SLOTS}
                            entry['raw_sha256'] = sha(raw_path)
                            if (receipt['key'], receipt['smiles'], receipt['frozen0_positions_sha256'],
                                receipt['archive_sha256'], receipt['frozen0']['seed']) != (
                                    key, entry['smiles'], entry['c0_sha256'], entry['raw_sha256'],
                                    int(record['frozen0_seed'])):
                                raise ValueError('frozen or generated geometry receipt differs')
                            entry['c0_seed'] = receipt['frozen0']['seed']
                            if entry['slots']:
                                derived_path = pending / 'records' / f'{key}.npz'
                                np.savez(derived_path, **derived)
                                entry['derived_sha256'] = sha(derived_path)
                        elif raw_path.exists():
                            raise ValueError('original missing row has a generated structure payload')
                        metadata[key] = entry
                    entry = metadata[key]
                    if (entry['smiles'], entry['key'], entry['C0'], sample['three_d'] is not None) != (
                            row_info['smiles'], row_info['key'], expected, expected):
                        raise ValueError('shared normalized SMILES has inconsistent frozen structure provenance')
                    task_rows[task].append(dict(row=row, **entry, structure_key=key))
                except Exception as exc:
                    raise ValueError(f'{task}/{row}: {row_info["smiles"]}: {exc}') from exc
                original.memory.pop(row_info['cache_key'])
            write(OUT / 'prepare_progress.json', dict(task=task, rows=len(task_rows[task]), structures=len(metadata)))
    finally:
        source.close()
        original.close()
    if sum(map(len, task_rows.values())) != 5875 or sum(not item['C0'] for rows in task_rows.values() for item in rows) != 15:
        raise ValueError('materialized geometry cohort differs')
    observed_files = {path.stem for path in (GEOMETRY / 'records').glob('*.npz')}
    if observed_files != {key for key, entry in metadata.items() if entry['C0']}:
        raise ValueError('geometry file inventory differs from frozen 5860 available rows')
    validate_geometry_index(index, metadata, task_rows)
    write(pending / 'manifest.json', dict(geometry_index_sha256=sha(index_path), structures=metadata,
                                        rows=task_rows, mode='finite_incident'))
    pending.rename(MATERIALIZED)


def validate_geometry_index(index, metadata, task_rows):
    if (index['schema'], index['status']) != ('chainwindow-trimer-extra-slots-v1', 'COMPLETE'):
        raise ValueError('unexpected or incomplete geometry source index')
    if (set(index['rows']) != set(TASKS) or
            set(index['records']) != {key for key, item in metadata.items() if item['C0']}):
        raise ValueError('geometry index row tasks or frozen-available structures differ')
    for task, rows in task_rows.items():
        expected = [dict(row=item['row'], key=item['key'], smiles=item['smiles'], base_has_3d=item['C0'])
                    for item in rows]
        if index['rows'][task] != expected:
            raise ValueError(f'{task}: geometry index row order or frozen availability differs')
    for key, record in index['records'].items():
        item = metadata[key]
        expected = dict(path=f'records/{key}.npz', smiles=item['smiles'], sha256=item['raw_sha256'],
                        **{f'valid{slot}': slot in item['slots'] for slot in SLOTS})
        if record != expected:
            raise ValueError(f'{key}: declared geometry record provenance differs')


class TrimerFold(BaseData):
    def __init__(self, unit, formal=False):
        super().__init__(unit['task'], unit['fold'], formal, DOWN, SPLITS, CACHE)
        self.multi = unit['arm'] == 'up_to_three'
        self.metadata = read(MATERIALIZED / 'manifest.json')['rows'][self.task]
        self.deltas = {}
        for i, row in enumerate(self.indices):
            item = self.metadata[row]
            if (item['row'], item['key'], item['smiles']) != (row, self.keys[i], self.smiles[i]):
                self.close()
                raise ValueError(f'{self.task}/{row}: fold/geometry provenance differs')

    def supplements(self, key, entry):
        if key not in self.deltas:
            path = MATERIALIZED / 'records' / f'{key}.npz'
            if sha(path) != entry['derived_sha256']:
                raise ValueError(f'{key}: derived 3D view changed')
            with np.load(path, allow_pickle=False) as stream:
                self.deltas[key] = {field: torch.from_numpy(stream[field]) for field in stream.files}
        return self.deltas[key]

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        info = self.metadata[self.indices[index]]
        if sample['available'] != info['C0']:
            raise ValueError('original BASE eligibility mask differs')
        sample['supplements'] = {}
        if self.multi and info['slots']:
            deltas = self.supplements(info['structure_key'], info)
            for slot in info['slots']:
                view = copy(sample['three_d'])
                view.bond_distance = deltas[f'bond_distance{slot}']
                view.line_angle = deltas[f'line_angle{slot}']
                sample['supplements'][slot] = view
        return sample


def collate_views(samples):
    batch = native.collate(samples)
    with_anchor = [sample for sample in samples if sample['available']]
    for slot in SLOTS:
        rows = [i for i, sample in enumerate(with_anchor) if slot in sample['supplements']]
        if rows:
            view = dual_glt_collate([with_anchor[i]['supplements'][slot] for i in rows])
            # PyG moves both declared fields using the original BASE ModalBatch.to.
            setattr(batch.three_d, f'supplement_{slot}', view)
            setattr(batch.three_d, f'supplement_rows_{slot}', torch.tensor(rows, dtype=torch.long))
    return batch


def loader(dataset, indices, shuffle=False, seed=42):
    if not dataset.multi:
        return native.loader(dataset, indices, shuffle, seed)
    return torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, indices), batch_size=BATCH,
        shuffle=shuffle, num_workers=0, drop_last=False, collate_fn=collate_views,
        generator=torch.Generator().manual_seed(seed) if shuffle else None)
