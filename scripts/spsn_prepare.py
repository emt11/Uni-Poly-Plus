"""Run a label-free structural audit, then optionally materialize model inputs."""
import argparse
import hashlib
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from src.dataset.spsn import DOWN, SCALES, TASKS, create_carrier, read, read_cohort, write
from src.dataset.ua3d_ph_r2 import StructureReader

READER = None


def initialize(project):
    global READER
    torch.set_num_threads(1)
    READER = StructureReader(project / DOWN)


def analyze(entry):
    key, smile, valid = entry
    start = time.monotonic()
    record = READER.get(key)
    if (record.normalized_smiles, record.final_geometry_status == 'PASS') != (smile, valid):
        raise ValueError(f'{key}: structure identity conflict')
    fields = create_carrier(record, valid)
    summary = dict(key=key, atoms=len(fields['x']), bonds=fields['ce'].shape[1] // 2, valid=valid)
    if valid:
        lengths = fields['lengths']
        triangle_lengths = lengths[fields['triangles']].max(axis=1)
        summary.update(
            heavy=len(fields['z']), edges=[int((lengths <= s).sum()) for s in SCALES],
            triangles=[int((triangle_lengths <= s).sum()) for s in SCALES], h1_bars=int(fields['bars']),
            h1_right_censored=int(fields['censored']), min_distance=float(lengths.min(initial=10.)),
            min_covalent=float(lengths[fields['kinds'] > 0].min(initial=10.)),
            max_covalent=float(lengths[fields['kinds'] > 0].max(initial=0.)),
            betti_sha=hashlib.sha256(fields['betti'].tobytes()).hexdigest(),
            rank_sha=hashlib.sha256(fields['rank'].tobytes()).hexdigest(),
            comparable_scales=bool(np.any(triangle_lengths > SCALES[0])),
        )
    summary['seconds'] = time.monotonic() - start
    return key, fields, summary


def stats(values):
    return [float(v) for v in np.quantile(values, [0., .5, .95, 1.])]


def structure_rows(project):
    """Use the structure-only index. No task JSONL or labels in this process."""
    path = project/'results/ua3d_path_degree_20261124/r1/inputs/rows.json'
    if hashlib.sha256(path.read_bytes()).hexdigest() != 'cd2495486cc90dc0e28aae5716cb5b869cced0cdb6d30576d36c73c5327c888a':
        raise ValueError('structure-only row index changed')
    source = read(path)
    cohort = {}
    for task in TASKS:
        rows = []
        for i, record in enumerate(source[task]):
            key = hashlib.sha256(record['smiles'].encode()).hexdigest()
            if ((record['task'], record['row'], record['key']) != (task, i, key)
                    or type(record['available']) is not bool):
                raise ValueError(f'row identity mismatch: {task}/{i}')
            rows.append((key, record['smiles'], record['available']))
        cohort[task] = rows
    return cohort


def topology_phase(args):
    raw = structure_rows(args.project)
    unique = {}
    for rows in raw.values():
        for key, smiles, valid in rows:
            if key in unique and unique[key] != (smiles, valid):
                raise ValueError('inconsistent shared structure')
            unique[key] = (smiles, valid)
    keys = sorted(unique, key=lambda k: hashlib.sha256(('SPSN feasibility r1/' + k).encode()).digest())
    keys = keys[:2048] if args.phase == 'audit' else keys
    entries = [(key, *unique[key]) for key in keys]
    start = time.monotonic()
    summaries = []
    if args.phase == 'materialize':
        (args.out / 'records').mkdir()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize, initargs=(args.project,)) as pool:
        for key, arrays, summary in pool.map(analyze, entries, chunksize=4):
            if args.phase == 'materialize':
                np.savez(args.out / 'records' / f'{key}.npz', **arrays)
            summaries.append(summary)
    valid = [x for x in summaries if x['valid']]
    work = max(len(x['triangles']) for x in valid)
    if work != len(SCALES):
        raise ValueError('unexpected scale count')
    report = dict(status='COMPLETE', structures=len(entries), available=len(valid), unique_cohort=len(unique),
                  sampled_by='SHA256(SPSN feasibility r1/ + project sample key)', workers=args.workers,
                  elapsed=time.monotonic()-start, summary=summaries, quantiles='minimum/median/p95/maximum',
                  atoms=stats([x['atoms'] for x in summaries]), bonds=stats([x['bonds'] for x in summaries]),
                  trimer_heavy_atoms=stats([x['heavy'] for x in valid]), scales=SCALES,
                  edges=[stats([x['edges'][i] for x in valid]) for i in range(len(SCALES))],
                  triangles=[stats([x['triangles'][i] for x in valid]) for i in range(len(SCALES))],
                  elapsed_per_structure=stats([x['seconds'] for x in summaries]),
                  h1_nonempty=sum(x['h1_bars'] > 0 for x in valid),
                  h1_right_censored=sum(x['h1_right_censored'] > 0 for x in valid),
                  betti_unique=len({x['betti_sha'] for x in valid}), rank_unique=len({x['rank_sha'] for x in valid}),
                  min_pair_distance=min(x['min_distance'] for x in valid),
                  minimum_bond=min(x['min_covalent'] for x in valid),
                  maximum_bond=max(x['max_covalent'] for x in valid))
    write(args.out / 'structure_audit.json', report)
    if args.phase == 'materialize':
        hashes = {key: hashlib.sha256((args.out/'records'/f'{key}.npz').read_bytes()).hexdigest() for key in keys}
        write(args.out / 'manifest.json', dict(status='COMPLETE', tasks=raw, record_sha256=hashes))


def task_phase(args):
    raw = read_cohort(args.project, labels=True)
    results = {}
    for task, rows in raw.items():
        split = read(args.project / 'data/splits/mips_paper5_outer' / f'{task}.json')
        labels = np.array([r[-1] for r in rows], np.float64)
        if not np.isfinite(labels).all():
            raise ValueError('invalid label')
        splits = []
        for fold in split['folds']:
            sizes = {}
            for role in ('train', 'validation', 'test'):
                indices = fold[f'{role}_indices']
                sizes[role] = len(indices)
                if role == 'train':
                    sizes['train_target_std'] = float(labels[indices].std())
            all_ids = [i for role in ('train','validation','test') for i in fold[f'{role}_indices']]
            if sorted(all_ids) != list(range(len(rows))):
                raise ValueError('overlap or omission in split')
            splits.append(sizes)
        results[task] = dict(rows=len(rows), missing_3d=sum(not r[2] for r in rows),
                             label_mean=float(labels.mean()), label_std=float(labels.std()),
                             label_quantiles=stats(labels), folds=splits)
    write(args.out/'tasks.json', results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('audit', 'materialize', 'tasks'))
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    if args.phase == 'tasks':
        task_phase(args)
    else:
        topology_phase(args)


if __name__ == '__main__':
    main()
