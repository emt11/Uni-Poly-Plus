"""Immutable fold, parent and resource contract for the trimer-only experiment."""

import hashlib
import json
import math
from pathlib import Path
import time

from scripts.path_degree_fold import CACHE, DOWN, SPLITS
from scripts.run_ua3d_base_ptmid_r1 import write

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'results/ua3d_chainwindow_20261211/trimer_only'
OUT = RUN / 'fit'
PLAN = 'UA3D-CHAINWINDOW-20261211/trimer_only'
SCHEMA = 'chainwindow-trimer-ft-r1'
MATERIALIZED = OUT / 'inputs'
TASKS = ('eea', 'egb', 'egc', 'ei', 'eps', 'nc', 'xc')
ARMS = ('single', 'up_to_three')
ORIGINAL_MISSING = {'egb': set(range(553, 560)), 'egc': {2894, *range(3226, 3233)}}
PARENT = ROOT / 'results/ua3d_ph_stability_20261210/r1/pt/A/pt42/attempt-01/output/deploy.pt'
PT_LEDGER = ROOT / 'results/ua3d_ph_stability_20261210/r3/jobs.json'
PARENT_SHA = 'f1cc0c721745091e87bf13ce1c53f139a66284bc623e23455e1c201d4261435e'
FORMAL_SHA = '264b5646c44036e0ba4bcc3797ff4dbce1fc1ea2411c60f44751a907dfaf99fb'
GPU = 2
GPU_UUID = 'GPU-31456dd5-a421-142b-644b-7a80f482dfb9'
GPU_LOCK = ROOT / 'results/ua3d_optimization_20261124/gpu_controller.lock'
STAGES = (('head', 10), ('joint', 60))
BATCH = 24
EPOCHS = sum(count for _, count in STAGES)
BASE = 0.804675462276949
DELTA = 0.010


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def name(unit):
    return f"{unit['arm']}/{unit['task']}/fold{unit['fold']}"


def structure_key(smiles):
    return hashlib.sha256(smiles.encode('utf-8')).hexdigest()


def roles(task, fold):
    return read(SPLITS / f'{task}.json')['folds'][fold]


def register():
    if (OUT / 'registration.json').exists():
        raise FileExistsError('trimer-finetuning registration is already immutable')
    old = read(PT_LEDGER)['accepted']['pt/A/pt42']
    if (old['exit'], old['sha256'], old['artifact'], old['pt_seed'], sha(PARENT)) != (0, PARENT_SHA, str(PARENT), 42, PARENT_SHA):
        raise ValueError('A/PT42 provenance or file hash differs')
    files = [DOWN / 'direct_source.json', DOWN / 'data.lmdb/data.mdb', CACHE / 'metadata.json',
             CACHE / 'rows.json', CACHE / 'graphs.lmdb/data.mdb']
    units = {}
    for task in TASKS:
        split_path = SPLITS / f'{task}.json'
        files.extend((split_path, DOWN / f'{task}.jsonl', ROOT / 'data/raw' / f'smi_{task}.csv'))
        split = read(split_path)
        folds = split['folds']
        expected = set(range(split['sample_count']))
        if split['validation_is_test'] or len(folds) != 5:
            raise ValueError(f'{task}: invalid paper5_outer metadata')
        test_union = []
        for fold, parts in enumerate(folds):
            role_lists = [parts[role + '_indices'] for role in ('train', 'validation', 'test')]
            joined = [row for part in role_lists for row in part]
            if len(joined) != len(expected) or set(joined) != expected or parts['fold'] != fold:
                raise ValueError(f'{task}/{fold}: split overlaps or leaves rows uncovered')
            for arm in ARMS:
                rows = dict(zip(('train', 'validation', 'test'), map(len, role_lists), strict=True))
                unit = dict(arm=arm, task=task, fold=fold, seed=42 + fold, task_rows=len(expected),
                            part_rows=rows, updates=EPOCHS * math.ceil(rows['train'] / BATCH))
                units[name(unit)] = unit
            test_union += role_lists[2]
        if len(test_union) != len(expected) or set(test_union) != expected:
            raise ValueError(f'{task}: TEST roles are not an exact five-fold partition')
    if len(units) != 70 or sum(u['part_rows']['test'] for u in units.values()) != 11750:
        raise ValueError('registered FT/TEST inventory differs')
    contract = dict(plan=PLAN, schema=SCHEMA, registered_at=time.time(), recipe='F_PD_N1_F0',
                    parent=dict(path=str(PARENT), sha256=PARENT_SHA, pt_seed=42, origin_exit=old['exit']),
                    protocol='paper5_outer', ft_seed='42+fold', batch=BATCH, stages=STAGES, property_dropout=.5,
                    workers=0, selection='earliest strict minimum validation RMSE with train-only scaler',
                    validation_controls_dispatch=False, device=dict(physical=GPU, uuid=GPU_UUID, max_ft_test=4),
                    test_freeze='all 70 FT complete and BEST SHA frozen before any TEST',
                    treatments=dict(single='original frozen 00 anchor', up_to_three='original frozen 00 plus the two registered independent ETKDGv3/MMFF94 starts on an open trimer; equal pooled hidden state averaging before norm3/A3'),
                    availability='original BASE mask fixed; retain all primary rows; omit only failed additional conformers',
                    primary='up_to_three', paired_subset='rows with >=2 conformers, same rows for both arms',
                    comparison=dict(reference_macro_r2=BASE, threshold_unrounded_delta=DELTA),
                    budget=dict(pt=0, ft=len(units), test=len(units), test_rows=11750,
                                epochs=EPOCHS * len(units),
                                updates=sum(unit['updates'] for unit in units.values()),
                                train_rows=EPOCHS*sum(u['part_rows']['train'] for u in units.values()),
                                validation_rows=EPOCHS*sum(u['part_rows']['validation'] for u in units.values())),
                    source_sha256={str(path.relative_to(ROOT)): sha(path) for path in files}, units=units)
    write(OUT / 'registration.json', contract)
    return contract


if __name__ == '__main__':
    register()
