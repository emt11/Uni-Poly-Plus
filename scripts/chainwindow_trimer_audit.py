"""Run a registered, label-free PI1M audit of three fixed Trimer searches."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors
import torch

from scripts.chainwindow_trimer_audit_geometry import (
    CANDIDATE_SEED, P, STARTS, measure_structure, summary_stats,
)
from src.dataset.ph_stability_cache import DEFAULT_SOURCE, N_ROWS, digest
from src.training.glt_dual_runtime import require_tmux


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/ua3d_chainwindow_20261211/trimer_only/geometry_r2'
DOMAIN = b'UA3D-CHAINWINDOW-20261211/trimer-only/pi1m\x00'
NPER = 16
STRATA = tuple(product(('1–12', '13+'), ('0–3', '4+'), ('0', '1+')))
METRICS = ('bond_angstrom', 'angle_degrees', 'torsion_circular_degrees')


def utc():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, record):
    with path.open('x') as stream:
        json.dump(record, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write('\n')


def structure_entry(raw, slot, row, key, rank):
    mol = Chem.MolFromSmiles(raw)
    if mol is None:
        raise ValueError(f'PI1M selected row does not parse: {row}')
    smiles = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    if sha256(smiles.encode()).digest() != key:
        raise ValueError(f'PI1M source row does not match qualified structure key: {row}')
    heavy = mol.GetNumHeavyAtoms()
    rot = rdMolDescriptors.CalcNumRotatableBonds(mol)
    rings = rdMolDescriptors.CalcNumRings(mol)
    stratum = ('1–12' if heavy <= 12 else '13+',
               '0–3' if rot <= 3 else '4+',
               '0' if rings == 0 else '1+')
    seed_lists = [
        [[CANDIDATE_SEED(smiles, start * P['max_rounds'] + r, c)
          for c in range(P['num_candidates_per_round'])]
         for r in range(P['max_rounds'])]
        for start in STARTS
    ]
    if len({seed for start in seed_lists for row_seeds in start for seed in row_seeds}) != 24:
        raise ValueError('candidate seed collision across registered starts')
    return dict(slot=slot, source_row=row, key=key.hex(), smiles=smiles, rank=rank,
                heavy_atoms=heavy, rotatable_bonds=rot, rings=rings, stratum=stratum,
                candidate_seeds=seed_lists)


def sample():
    source = DEFAULT_SOURCE
    metadata = json.loads((source / 'metadata.json').read_text())
    if (metadata['status'], metadata['records'], metadata['labels_cached']) != ('COMPLETE', N_ROWS, False):
        raise ValueError('PI1M qualification differs from planned sample source')
    keys = np.load(source / 'keys.npy', mmap_mode='r', allow_pickle=False)
    rows = np.load(source / 'source_rows.npy', mmap_mode='r', allow_pickle=False)
    if keys.shape != rows.shape or keys.shape != (N_ROWS,) or keys.dtype != np.dtype('V32'):
        raise ValueError('PI1M key and source row membership')
    direct = Path(metadata['source'])
    declaration = json.loads((direct / 'direct_source.json').read_text())
    if (declaration['kind'], declaration['conclusion']) != ('pi1m', 'PASS') or not (direct / '.frozen').is_file():
        raise ValueError('PI1M normalized structure source is not frozen')
    offsets = np.load(direct / 'record_offsets.npy', mmap_mode='r', allow_pickle=False)
    if offsets.shape != (declaration['source_rows'],) or offsets.dtype != np.int64:
        raise ValueError('PI1M normalized row offsets')
    hashes = np.fromiter((sha256(DOMAIN + key.tobytes()).digest() for key in keys),
                         dtype='V32', count=N_ROWS)
    strata = {key: [] for key in STRATA}
    with (direct / 'records.jsonl').open('rb') as stream:
        for rank, slot in enumerate(np.argsort(hashes, kind='stable')):
            row = int(rows[slot])
            key = keys[slot].tobytes()
            stream.seek(int(offsets[row]))
            declared = json.loads(stream.readline())
            if (declared['source_index'], declared['sample_key'], declared['pretrain_role']) != (row, key.hex(), 'train'):
                raise ValueError(f'qualified PI1M key and normalized source row disagree: {row}')
            entry = structure_entry(declared['normalized_smiles'], int(slot), row, key, rank)
            group = strata[entry['stratum']]
            if len(group) < NPER:
                group.append(entry)
            if all(len(g) == NPER for g in strata.values()):
                break
    entries = sorted((e for group in strata.values() for e in group), key=lambda e: e['rank'])
    if len({e['key'] for e in entries}) != 128 or len({e['smiles'] for e in entries}) != 128:
        raise ValueError('128 distinct entries in the prespecified strata are required')
    check = structure_entry('*C*', None, None, sha256(b'*C*').digest(), None)
    return entries, check, dict(qualified_rows=N_ROWS, normalized_source_rows=len(offsets),
                                examined_qualified_rows=rank + 1, sample_domain_hex=DOMAIN.hex(),
                                source_keys_sha256=digest(source / 'keys.npy'),
                                source_rows_sha256=digest(source / 'source_rows.npy'),
                                normalized_source=str(direct / 'records.jsonl'),
                                normalized_source_sha256=digest(direct / 'records.jsonl'),
                                normalized_source_offsets_sha256=digest(direct / 'record_offsets.npy'))


def run_one(entry):
    folder = OUT / 'structures'
    key = entry['key']
    write_json(folder / f'{key}.started.json', dict(pid=os.getpid(), utc=utc(), key=key))
    result, arrays = measure_structure(entry)
    if any(run['candidate_seeds'] != entry['candidate_seeds'][i]
           for i, run in enumerate(result['starts'])):
        raise ValueError('structure seed inventory does not match registration')
    with (folder / f'{key}.npz').open('xb') as stream:
        np.savez_compressed(stream, **arrays)
    result['archive_sha256'] = digest(folder / f'{key}.npz')
    write_json(folder / f'{key}.json', result)
    return result


def summarize(records):
    starts = [s for r in records for s in r['starts']]
    comparisons = [p for r in records for p in r['comparisons']]
    output = dict(
        structures=len(records), requested_searches=len(starts),
        outcomes=dict(Counter(s['outcome'] for s in starts)),
        coverage_at_least={str(k): sum(sum(s['outcome'] == 'valid' for s in r['starts']) >= k
                                       for r in records) for k in (1, 2, 3)},
        converged_searches=sum(s.get('mmff_converged', False) for s in starts),
        per_start={str(i): dict(Counter(r['starts'][i]['outcome'] for r in records))
                   for i in STARTS},
        comparisons=len(comparisons),
        mapped_window_rmsd_angstrom=summary_stats([p['mapped_window_rmsd_angstrom'] for p in comparisons]),
        central_after_window_alignment_rmsd_angstrom=summary_stats(
            [p['central_after_window_alignment_rmsd_angstrom'] for p in comparisons]),
        elapsed_worker_cpu_seconds=sum(s['cpu_seconds'] for s in starts),
        elapsed_search_wall_seconds_summed=sum(s['seconds'] for s in starts),
        per_search_wall_seconds=summary_stats([s['seconds'] for s in starts]),
        peak_sampled_worker_rss_kib=max(s['rss_sampled_peak_kib'] for s in starts),
        peak_worker_rss_high_water_kib=max(s['process_high_water_kib'] for s in starts),
    )
    site_fields = ('incident_bond_sites', 'central_angle_sites', 'cross_seam_torsion_sites')
    for metric, site_field in zip(METRICS, site_fields):
        output[metric] = dict(
            structures_with_topological_sites=sum(r['sites'][site_field] > 0 for r in records),
            structures_with_measured_site_differences=sum(
                any(p[metric]['valid_sites'] > 0 for p in r['comparisons']) for r in records),
            topological_site_pairs=sum(p[metric]['sites'] for p in comparisons),
            valid_site_pairs=sum(p[metric]['valid_sites'] for p in comparisons),
            pair_mean_abs_differences=summary_stats([p[metric]['absolute_difference']['mean']
                                                     for p in comparisons if p[metric]['valid_sites']]),
            pair_median_abs_differences=summary_stats([p[metric]['absolute_difference']['median']
                                                       for p in comparisons if p[metric]['valid_sites']]),
            pooled_site_mae=(sum(p[metric]['absolute_difference']['mean'] * p[metric]['valid_sites']
                                 for p in comparisons if p[metric]['valid_sites'])
                             / sum(p[metric]['valid_sites'] for p in comparisons))
            if any(p[metric]['valid_sites'] for p in comparisons) else None,
        )
    return output


def selected_summary(records):
    groups = defaultdict(list)
    for record in records:
        groups['all'].append(record)
        for name, value in zip(('heavy_atoms', 'rotatable_bonds', 'rings'), record['stratum']):
            groups[f'{name}/{value}'].append(record)
        groups['stratum/' + '/'.join(record['stratum'])].append(record)
    return {name: summarize(rows) for name, rows in groups.items()}


def setup(workers):
    require_tmux()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Trimer audit must make CUDA entirely invisible')
    if not 1 <= workers <= 12:
        raise ValueError('worker count exceeds CPU audit authorization')
    if any(path.is_symlink() for path in (OUT, *OUT.parents) if path != Path('/')):
        raise ValueError('unexpected symlink in output hierarchy')
    OUT.mkdir(exist_ok=False, parents=True)
    (OUT / 'structures').mkdir()
    (OUT / 'source').mkdir()
    sources = [
        Path(__file__).resolve(), Path(__file__).resolve().with_name('chainwindow_trimer_audit_geometry.py'),
        ROOT / 'src/dataset/trimer_mcl.py', ROOT / 'src/dataset/cache_spec.py',
        ROOT / 'src/dataset/canonical_periodic.py', ROOT / 'src/dataset/graph_data.py',
        ROOT / 'scripts/periodic_opt_features.py',
    ]
    for path in sources:
        shutil.copy2(path, OUT / 'source' / path.name)
    write_json(OUT / 'start.json', dict(
        utc=utc(), cwd=str(Path.cwd()), argv=sys.argv, pid=os.getpid(), cpu_workers=workers,
        gpu_workers=0, rdkit_threads=1, python=sys.executable, rdkit=rdBase.rdkitVersion,
        sources={str(p.relative_to(ROOT)): digest(p) for p in sources},
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    started = time.monotonic()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    setup(args.workers)
    entries, check, source = sample()
    write_json(OUT / 'sample.json', dict(
        utc=utc(), repeat_units=3, found=128, entries_per_stratum=NPER,
        strata=STRATA, starts=STARTS, source=source, structures=entries, mapping_example=check,
        production_parameters=P,
        selection='first 16 keys in each joint P-SMILES descriptor stratum by domain-separated SHA256',
        seed_policy='start 0 uses production Trimer candidate seeds; start 1 uses rounds 2–3 and start 2 rounds 4–5 in seed material only',
        sites={
            'incident_bond_sites': 'physical heavy bond touching central RU',
            'central_angle_sites': 'heavy bond angle with shared vertex in central RU',
            'cross_seam_torsion_sites': 'simple heavy four-atom path touching central RU and crossing a seam',
        },
    ))
    print(f'{utc()} Registered {len(entries)} PI1M structures plus *C*', flush=True)
    check_record = run_one(check)
    if check_record['sites'] != dict(incident_bond_sites=2, central_angle_sites=1, cross_seam_torsion_sites=0):
        raise ValueError('shared-boundary *C* path count mismatch')
    with np.load(OUT / 'structures' / f'{check["key"]}.npz', allow_pickle=False) as arrays:
        for name, expected in (
            ('base_atom_id', [0, 0, 0]), ('canonical_atom_id', [0, 0, 0]),
            ('ru_offset', [-1, 0, 1]), ('atomic_number', [6, 6, 6]),
            ('trimer_atom_index', [0, 1, 2]), ('physical_bonds', [[0, 1, 1], [1, 2, 1]]),
        ):
            if arrays[name].tolist() != expected:
                raise ValueError(f'shared-boundary *C* field mismatch: {name}')
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        # Large molecules take longer. Input membership and seeds are frozen above.
        entries.sort(key=lambda r: (-r['heavy_atoms'], r['rank']))
        futures = [pool.submit(run_one, entry) for entry in entries]
        try:
            for future in as_completed(futures):
                records.append(future.result())
                if len(records) % 16 == 0:
                    print(f'{utc()} Completed {len(records)}/128 PI1M structures', flush=True)
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    if {r['key'] for r in records} != {e['key'] for e in entries} or len(records) != 128:
        raise ValueError('audit did not return every preregistered structure')
    groups = selected_summary(records)
    write_json(OUT / 'summary.json', dict(
        status='COMPLETE', utc=utc(), elapsed_wall_seconds=time.monotonic() - started,
        cpu_workers=args.workers, search_deadline_seconds=P['hard_timeout_seconds'],
        alignment='proper Kabsch rotation with fixed atom IDs over all Trimer heavy atoms',
        units=dict(distance='angstrom', angle='degrees', memory='KiB'),
        groups=groups, mapping_example=dict(key=check['key'], **summarize([check_record])),
        estimate=dict(
            method='balanced-stratum mean search cost; actual population frequencies differ',
            sampled_cpu_seconds_per_first_start=sum(r['starts'][0]['cpu_seconds'] for r in records) / len(records),
            theoretical_nominal_seconds_per_search=P['hard_timeout_seconds'],
        ),
    ))
    print(f'{utc()} Trimer audit complete', flush=True)


if __name__ == '__main__':
    main()
