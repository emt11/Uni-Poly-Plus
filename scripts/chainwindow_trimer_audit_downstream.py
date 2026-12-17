"""Build two extra first-valid Trimer slots for frozen BASE-available structures."""

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import time

import lmdb
import numpy as np
from rdkit import rdBase
import torch

from scripts.chainwindow_trimer_audit import ROOT, utc, write_json
from scripts.chainwindow_trimer_audit_geometry import (
    CANDIDATE_SEED, P, mapped_trimer, one_start, summary_stats,
)
from src.dataset.cache_lifecycle import deserialize_record
from src.dataset.ph_stability_cache import digest
from src.dataset.ua3d_ph_r2 import StructureReader
from src.training.glt_dual_runtime import require_tmux


OUT = ROOT / 'results/ua3d_chainwindow_20261211/trimer_only/downstream_geometry_r2'
ROW_SOURCE = ROOT / 'results/ua3d_path_degree_20261124/r1/inputs/rows.json'
BASE = ROOT / 'data/processed/mcl_ph_r4_20260930/downstream_direct_01.staging'
SPLITS = ROOT / 'data/splits/mips_paper5_outer'
TASKS = ('eea', 'egb', 'egc', 'ei', 'eps', 'nc', 'xc')
SLOTS = (1, 2)

BASE_READER = None
HISTORICAL_GEOMETRY = None


def prepared_rows():
    source = json.loads(ROW_SOURCE.read_text())
    raw_manifest = json.loads((BASE / 'direct_source.json').read_text())
    if (raw_manifest['kind'], raw_manifest['protocol']) != ('downstream', 'paper5_outer'):
        raise ValueError('frozen BASE source or split protocol mismatch')
    if set(source) != set(TASKS):
        raise ValueError('seven registered task rows are required')
    rows = {}
    unique = {}
    missing = set()
    for task in TASKS:
        split = json.loads((SPLITS / f'{task}.json').read_text())
        entries = source[task]
        if (split['sample_count'] != len(entries) or raw_manifest['task_rows'][task] != len(entries)
                or split['validation_is_test'] is not False):
            raise ValueError(f'original BASE cohort mismatch for {task}')
        rows[task] = []
        for index, entry in enumerate(entries):
            key, smiles, available = entry['key'], entry['smiles'], entry['available']
            if (entry['task'], entry['row'], key) != (task, index, sha256(smiles.encode()).hexdigest()):
                raise ValueError(f'original BASE row/key mismatch for {task}/{index}')
            rows[task].append(dict(row=index, key=key, smiles=smiles, base_has_3d=available))
            if available:
                unique[key] = smiles
            else:
                missing.add(key)
    counts = Counter(r['base_has_3d'] for items in rows.values() for r in items)
    if counts != {True: 5860, False: 15} or len(unique) != 3646 or unique.keys() & missing:
        raise ValueError('qualified downstream cohort or original 15 missing rows differs')
    return rows, unique, Path(raw_manifest['geometry_source'])


def history_anchors(historical, unique):
    meta = json.loads((historical / 'metadata.json').read_text())
    if meta['kind'] != 'downstream' or meta['build_spec']['parameters'] != P:
        raise ValueError('frozen slot 0 has a different geometry recipe')
    database = historical / 'rows.sqlite'
    anchors = {}
    with sqlite3.connect(f'{database.as_uri()}?mode=ro&immutable=1', uri=True) as source:
        for key, final, lane, main_detail, retry_detail in source.execute(
            'select sample_key, final_status, coordinate_lane, main_detail, retry_detail from rows'
        ):
            if key not in unique:
                continue
            if final != 'PASS' or lane not in ('main', 'retry'):
                raise ValueError('frozen slot 0 is absent from the successful historical ledger')
            detail = json.loads(main_detail if lane == 'main' else retry_detail)
            anchor = dict(lane=lane, round=detail['round_id'], candidate=detail['candidate_id'],
                          seed=detail['seed'], mmff_converged=detail['selected_converged'],
                          historical_static_interface=detail['static_interface'])
            seed = CANDIDATE_SEED(unique[key], anchor['round'], anchor['candidate'])
            if seed != anchor['seed']:
                raise ValueError(f'wrong frozen slot 0 seed provenance for {key}')
            if detail['static_interface'] != 'PASS' and not (
                lane == 'retry' and detail['static_interface'] == 'OLD_STATIC_INVALID_REBUILD_REQUIRED'
            ):
                raise ValueError(f'unsupported historical static status for {key}')
            rounds = detail['diagnostics']['rounds']
            candidates = [c for round_record in rounds for c in round_record['candidates']]
            accepted = [c for c in candidates if c['accepted']]
            if (len(accepted) != 1 or accepted[0] != candidates[-1]
                    or accepted[0]['seed'] != seed or not accepted[0]['final_valid']
                    or any(c['final_valid'] for c in candidates[:-1])):
                raise ValueError(f'incorrect frozen slot 0 first-valid identity for {key}')
            anchors[key] = anchor
    if anchors.keys() != unique.keys():
        raise ValueError('frozen slot-0 successful generation evidence is incomplete')
    return anchors


def initialize_worker(historical):
    global BASE_READER, HISTORICAL_GEOMETRY
    BASE_READER = StructureReader(BASE)
    HISTORICAL_GEOMETRY = lmdb.open(str(historical / 'data.lmdb'), readonly=True, lock=False,
                                    readahead=False, max_readers=128)


def frozen_positions(key, smiles, mapped, top):
    source = BASE_READER.get(key)
    if (source.normalized_smiles, source.final_geometry_status) != (smiles, 'PASS'):
        raise ValueError(f'wrong frozen BASE identity or availability for {key}')
    for field in ('z', 'canonical_to_trimer_base_atom_id', 'lga_edge_index', 'lga_source_image_shift'):
        if not torch.equal(source.topology[field], top[field]):
            raise ValueError(f'new canonical 2D identity differs from frozen source for {key}/{field}')
    frozen = source.trimer
    idx = mapped['trimer_atom_index']
    if not bool(frozen.trimer_geometry_valid) or not np.array_equal(frozen.trimer_heavy_indices.numpy(), idx):
        raise ValueError(f'frozen selected heavy atom indices differ for {key}')
    for field, old_field in (('atomic_number', 'trimer_atomic_number'), ('isotope', 'trimer_isotope'),
                             ('base_atom_id', 'trimer_base_ru_atom_id'), ('ru_offset', 'trimer_ru_offset')):
        if not np.array_equal(mapped[field], frozen[old_field].numpy()[idx]):
            raise ValueError(f'frozen slot 0 mapping mismatch for {key}/{field}')
    local = {int(i): p for p, i in enumerate(idx)}
    old_bonds = {
        (min(local[a], local[b]), max(local[a], local[b]), code)
        for (a, b), code in zip(frozen.trimer_edge_index.T.tolist(), frozen.trimer_bond_type.tolist())
        if a in local and b in local
    }
    if old_bonds != set(map(tuple, mapped['physical_bonds'])):
        raise ValueError(f'frozen slot 0 physical bonds differ for {key}')
    with HISTORICAL_GEOMETRY.begin() as tx:
        key_bin = bytes.fromhex(key)
        payload = tx.get(key_bin)
        if payload is None:
            raise ValueError(f'frozen slot 0 raw generation archive absent for {key}')
        historical = deserialize_record(bytes(payload), key_bin)
    positions = frozen.trimer_pos.numpy()
    if not np.isfinite(positions).all() or not np.array_equal(positions, historical.trimer_pos.numpy()):
        raise ValueError(f'frozen slot 0 coordinates differ from original lane for {key}')
    return positions


def prepare_one(key, smiles, anchor):
    started = time.monotonic()
    _, meta, topology, mapped = mapped_trimer(smiles)
    original = frozen_positions(key, smiles, mapped, topology)
    bonds = mapped['physical_bonds']
    results = {}
    arrays = dict(
        smiles=np.asarray(smiles), base_atom_id=mapped['base_atom_id'],
        canonical_atom_id=mapped['canonical_atom_id'], ru_offset=mapped['ru_offset'],
        atomic_numbers=mapped['atomic_number'], isotope=mapped['isotope'],
        trimer_atom_index=mapped['trimer_atom_index'],
        edge_index=bonds[:, :2].T.copy(), bond_type=bonds[:, 2], frozen0_seed=np.int64(anchor['seed']),
    )
    seeds = {anchor['seed']}
    for slot in SLOTS:
        run, full = one_start(smiles, key, slot, topology, mapped)
        material = {seed for group in run['candidate_seeds'] for seed in group}
        if len(material) != P['max_total_candidates'] or seeds & material:
            raise ValueError(f'added slot seed collision for {key}/slot{slot}')
        seeds |= material
        valid = run['outcome'] == 'valid'
        if valid != (full is not None):
            raise ValueError(f'added slot status and coordinates inconsistent for {key}/slot{slot}')
        if valid:
            if np.array_equal(full, original):
                raise ValueError(f'added slot contains a byte-for-byte copy of frozen slot 0 for {key}')
            arrays[f'full_xyz_{slot}'] = full
        arrays[f'valid{slot}'] = np.bool_(valid)
        arrays[f'outcome{slot}'] = np.asarray(run['outcome'])
        arrays[f'pos{slot}'] = full[mapped['trimer_atom_index']] if valid else np.empty((0, 3), np.float32)
        results[str(slot)] = run
    file = OUT / 'records' / f'{key}.npz'
    with file.open('xb') as stream:
        np.savez_compressed(stream, **arrays)
    output = dict(
        key=key, smiles=smiles, base_has_3d=True, frozen0=anchor,
        frozen0_positions_sha256=sha256(original.tobytes()).hexdigest(), terminal_caps=meta['terminal_cap_hydrogens'],
        starts=results, worker_elapsed_wall_seconds=time.monotonic() - started, archive_sha256=digest(file),
    )
    write_json(OUT / 'records' / f'{key}.json', output)
    return output


def resources():
    counts = dict((line.split()[0][:-1], int(line.split()[1])) for line in Path('/proc/meminfo').read_text().splitlines()
                  if line.split()[0] in ('MemTotal:', 'MemAvailable:'))
    pressures = {}
    for kind in ('cpu', 'io'):
        parts = Path(f'/proc/pressure/{kind}').read_text().splitlines()[0].split()
        pressures[f'{kind}_some_avg10_pct'] = float(parts[1].split('=')[1])
    disk = shutil.disk_usage(OUT.parent)
    return dict(utc=utc(), cpu_affinity=len(os.sched_getaffinity(0)), load_average=os.getloadavg(),
                memory_available_kib=counts['MemAvailable'], memory_total_kib=counts['MemTotal'],
                disk_free_bytes=disk.free, **pressures)


def admission_limit(snapshot, requested):
    if (snapshot['memory_available_kib'] < 32 * 1024**2
            or snapshot['disk_free_bytes'] < 30 * 10**9
            or snapshot['cpu_some_avg10_pct'] > 40
            or snapshot['io_some_avg10_pct'] > 20):
        return 0
    if (snapshot['memory_available_kib'] < 64 * 1024**2
            or snapshot['load_average'][0] > snapshot['cpu_affinity'] * 0.75
            or snapshot['io_some_avg10_pct'] > 10):
        return max(1, requested // 2)
    return min(requested, max(1, snapshot['cpu_affinity'] // 2))


def prepare_all(unique, anchors, historical, workers):
    completed = {}
    queue = iter(sorted(unique, key=lambda k: (-len(unique[k]), k)))
    snapshot = resources()
    limit = admission_limit(snapshot, workers)
    tick = time.monotonic()
    exhausted = False
    with (OUT / 'runtime.jsonl').open('x', buffering=1) as log, ProcessPoolExecutor(
        max_workers=workers, initializer=initialize_worker, initargs=(historical,),
    ) as pool:
        pending = {}
        while not exhausted or pending:
            now = time.monotonic()
            if now >= tick:
                snapshot = resources()
                limit = admission_limit(snapshot, workers)
                print(json.dumps(dict(snapshot, worker_limit=limit, in_flight=len(pending),
                                      complete=len(completed))), file=log)
                tick = now + 5
            while len(pending) < limit and not exhausted:
                key = next(queue, None)
                if key is None:
                    exhausted = True
                else:
                    pending[pool.submit(prepare_one, key, unique[key], anchors[key])] = key
            if not pending:
                if not exhausted:
                    time.sleep(2)
                continue
            done, _ = wait(pending, timeout=2, return_when=FIRST_COMPLETED)
            try:
                for future in done:
                    key = pending.pop(future)
                    record = future.result()
                    if record['key'] != key or key in completed:
                        raise ValueError('geometry result key mismatch')
                    completed[key] = record
                    if len(completed) % 128 == 0:
                        print(f'{utc()} wrote {len(completed)}/{len(unique)} unique geometries', flush=True)
            except BaseException:
                for future in pending:
                    future.cancel()
                raise
    if completed.keys() != unique.keys():
        raise ValueError('downstream geometry population coverage mismatch')
    return completed


def publish(completed, rows, workers, started):
    records = {key: dict(
        path=f'records/{key}.npz', smiles=entry['smiles'], sha256=entry['archive_sha256'],
        valid1=entry['starts']['1']['outcome'] == 'valid',
        valid2=entry['starts']['2']['outcome'] == 'valid',
    ) for key, entry in completed.items()}
    records = dict(sorted(records.items()))
    rows_by_count = {}
    preserved = 0
    for task, membership in rows.items():
        counts = Counter()
        for row in membership:
            if row['base_has_3d']:
                info = records[row['key']]
                count = 1 + info['valid1'] + info['valid2']
            else:
                count = 0
                preserved += 1
            counts[count] += 1
        rows_by_count[task] = dict(counts)
    cost = [run for entry in completed.values() for run in entry['starts'].values()]
    summary = dict(
        status='COMPLETE', utc=utc(), elapsed_wall_seconds=time.monotonic() - started,
        cpu_worker_cap=workers, rdkit_threads=1, structures=len(completed),
        frozen_missing_3d_rows=preserved, rows_by_valid_conformer_count=rows_by_count,
        structures_by_valid_conformer_count=dict(Counter(
            1 + record['valid1'] + record['valid2'] for record in records.values()
        )),
        slot_outcomes={str(i): dict(Counter(e['starts'][str(i)]['outcome'] for e in completed.values()))
                       for i in SLOTS},
        slot_mmff_converged={str(i): sum(e['starts'][str(i)].get('mmff_converged', False)
                                        for e in completed.values()) for i in SLOTS},
        search_worker_cpu_seconds=sum(run['cpu_seconds'] for run in cost),
        search_wall_seconds_summed=sum(run['seconds'] for run in cost),
        per_search_wall_seconds=summary_stats([run['seconds'] for run in cost]),
        peak_sampled_worker_rss_kib=max(run['rss_sampled_peak_kib'] for run in cost),
        peak_worker_rss_high_water_kib=max(run['process_high_water_kib'] for run in cost),
    )
    write_json(OUT / 'summary.json', summary)
    temporary = OUT / 'index.pending.json'
    write_json(temporary, dict(schema='chainwindow-trimer-extra-slots-v1', status='COMPLETE',
                               records=records, rows=rows, summary=summary))
    temporary.rename(OUT / 'index.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=24)
    args = parser.parse_args()
    require_tmux()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or not 1 <= args.workers <= 24:
        raise ValueError('downstream audit must respect the joint CPU-only geometry cap')
    if any(path.is_symlink() for path in (OUT, *OUT.parents) if path != Path('/')):
        raise ValueError('unexpected symlink in downstream output hierarchy')
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=False)
    (OUT / 'records').mkdir()
    (OUT / 'source').mkdir()
    sources = [
        Path(__file__), ROOT / 'scripts/chainwindow_trimer_audit.py',
        ROOT / 'scripts/chainwindow_trimer_audit_geometry.py', ROOT / 'src/dataset/trimer_mcl.py',
        ROOT / 'src/dataset/canonical_periodic.py', ROOT / 'src/dataset/graph_data.py',
    ]
    for path in sources:
        shutil.copy2(path, OUT / 'source' / path.name)
    rows, unique, historical = prepared_rows()
    anchors = history_anchors(historical, unique)
    write_json(OUT / 'registration.json', dict(
        utc=utc(), pid=os.getpid(), argv=sys.argv, cwd=str(Path.cwd()), python=sys.executable,
        rdkit=rdBase.rdkitVersion, rdkit_threads=1, cpu_worker_cap=args.workers, gpu_workers=0,
        repeat_units=3, starts=SLOTS, preserved_frozen_base_slot=0,
        production_parameters=P, source_rows=str(ROW_SOURCE), source_rows_sha256=digest(ROW_SOURCE),
        frozen_base=str(BASE), frozen_historical_geometry=str(historical),
        historical_geometry_ledger_sha256=digest(historical / 'rows.sqlite'), resources=resources(),
        sources={p.name: digest(p) for p in sources},
        unique=[dict(key=key, smiles=unique[key], frozen0=anchors[key]) for key in sorted(unique)],
    ))
    print(f'{utc()} upstream recipe, first-valid ledger and 3646 frozen seeds verified', flush=True)
    completed = prepare_all(unique, anchors, historical, args.workers)
    publish(completed, rows, args.workers, start)
    print(f'{utc()} all 3646 unique geometries published', flush=True)


if __name__ == '__main__':
    main()
