"""Registered ADD256 endpoints, splits and paired treatments. No label access."""
import hashlib
import json
import os
from pathlib import Path
from scripts.chain_common import ROOT, TASKS, CACHE, SOURCE, require, read_json, sha256, write
from scripts.ph_stability_eval import SPLITS, HISTORICAL_BASE
from scripts.ph_stability_devices import GPU_UUIDS

NAME = 'ua3d_add_response_20261212/r1'
OUT, LOG = ROOT/'results'/NAME, ROOT/'logs'/NAME
PLAN = 'UA3D-ADD256-RESPONSE-OPT-20261212'
SCHEMA = 'add-response-ft-r1'
DEADLINE = 1797652835
HIST = ROOT/'results/ua3d_base_scratch3_20261116/r1/repairs/bootstrap_r2'
SOURCES = {'F': ROOT/'results/ua3d_optimization_20261124/26/r1',
           'R': ROOT/'results/ua3d_add256_scratch_20261208/r1-gpu2'}
ROOTS = (42, 142, 242, 342)
FUSIONS = ('G0', 'K0', 'GD', 'KD', 'KS')
ARMS = ('A50', 'A30', 'B30', 'A10', 'B50', 'B10', 'Q30') + FUSIONS
PAIRS = ('B30-A50', 'A30-A50', 'A10-A50', 'B30-B50', 'B10-B50', 'B50-A50', 'B30-A30',
         'B10-A10', 'Q30-A30', 'KD-A30', 'KD-GD', 'KD-K0', 'KD-KS', 'K0-G0', 'GD-G0')
FT = dict(align=.08, entropy=.08, joint_lr=.001, scheduler='restart',
          p2=0., p3=0., pfp=.2, phead=.5, fusion='gate')


def update(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, allow_nan=False, separators=(',', ':')) + '\n')
    os.replace(tmp, path)


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def groups(stage):
    if stage == 'p123':
        return [(a, s, seed) for a in ARMS for s in SOURCES for seed in (42, 43)]
    require(stage == 'p5', 'unknown stage')
    return [(a, f'P{root}', seed) for root in ROOTS for a in ('A50', 'A30', 'GD', 'KD')
            for seed in (42, 43)] + [('A50', 'P42repeat', 42), ('A50', 'P42replica', 42)]


def unit(arm, source, seed, task, fold):
    return f'{arm}/{source}/{seed}/{task}/{fold}'


def endpoints(source):
    if source in SOURCES:
        return SOURCES[source]/'pretrain/ADD256/attempt1', 42
    parent = 'P42' if source == 'P42repeat' else source
    require(parent in [f'P{s}' for s in ROOTS] + ['P42replica'], 'unknown PT parent')
    return OUT/'pretrain'/parent, 42 if parent == 'P42replica' else int(parent[1:])


def configuration(arm, source, seed, task, fold):
    pt, root = endpoints(source)
    require(task in TASKS and fold in range(5) and arm in ARMS and seed in (42,43), 'bad FT identity')
    gpu = (TASKS.index(task) + fold) % 4
    p = .3 if arm in FUSIONS else int(arm[1:])/100
    return dict(plan=PLAN, schema=SCHEMA, task=task, fold=fold, seed=seed, arm=arm, source=source,
                physical_gpu=gpu, uuid=GPU_UUIDS[gpu], pt=str(pt/'step10000.pt'), pt_seed=root,
                head=str(HIST/'initialization/R42_A/heads'/task/f'fold{fold}.pt'),
                head_seed=20261025 + 100*TASKS.index(task) + fold,
                scaler=str(HIST/'finetune/R42_A'/task/f'fold{fold}/scaler.json'),
                ft=dict(FT, phead=p), balanced=arm.startswith('B'), batch=24, workers=0,
                epochs=70, head_epochs=10, precision='FP32-DET', selection='earliest strict minimum valid RMSE',
                features=arm in FUSIONS, descriptor_seed=120226 if arm in FUSIONS else None)


def inventory(stage):
    return {unit(a,s,r,t,f): configuration(a,s,r,t,f) for a,s,r in groups(stage)
            for f in range(5) for t in ('egc','egb','xc','eps','nc','ei','eea')}


def test_rows(task, fold):
    return sorted(read_json(ROOT/SPLITS/f'{task}.json')['folds'][fold]['test_indices'])
