"""Fixed single-GPU protocol and physical fold assignments."""
from pathlib import Path

from scripts.base_optimization_r1_protocol import (
    CACHE, CFG as PREVIOUS, CODE, DOWN, FOLDS, HOME, MUTABLE, SPLITS, TASKS,
    commit, fold_key, read, sha, write,
)

CONFIG = CODE/'configs/ua3d_base_surface_protocol_r3.json'
CFG = read(CONFIG)
PLAN = CFG['plan']
REL = Path('ua3d_base_surface_protocol_20261210/r1')
OUT, LOG = HOME/'results'/REL, HOME/'logs'/REL
R2 = HOME/'results/ua3d_base_joint_20261210/r1'
R2_LOG = HOME/'logs/ua3d_base_joint_20261210/r1'
RICH = OUT/'rich_surface'
LEGACY = HOME/'results/ua3d_surface_fusion_20261208/r1/surface_tokens'
GPUS = tuple(CFG['gpu_devices'])
SEEDS = tuple(CFG['seeds'])
FIT = PREVIOUS['base_fit']
SURFACES = ('S4','S5')
PROTOCOLS = ('P1','P2','P3')


def assignments(arms, seeds):
    tasks = sorted(FOLDS,key=lambda p:(-read(SPLITS/f'{p[0]}.json')['sample_count'],p[0],p[1]))
    return [(f'{a}-seed{s}',t,f) for t,f in tasks for a in arms for s in seeds]


def recipe(name, task, fold, registry):
    arm,seed = name.rsplit('-seed',1)
    seed = int(seed)
    parts = arm.split('+')
    surface = next((a for a in SURFACES if a in parts),None)
    protocol = next((a for a in PROTOCOLS if a in parts),'R0')
    scaler = None
    if surface:
        old = {'S4':'S1','S5':'S2'}[surface]
        scaler = registry['surface_scalers'][f'{old}/{task}/{fold}']
    fit = FIT.copy()
    fit['root_seed'] = seed
    if protocol in ('P2','P3'):
        fit.update(align=0.,gate_entropy=0.)
    if protocol=='P3':
        fit.update(head_dropout=.1,weight_decay=.02)
        if task=='egc':
            fit.update(epochs=60,head_dropout=0.,weight_decay=0.)
        elif task=='xc':
            fit.update(head_dropout=.3,weight_decay=.0001,native_lr=.0002)
    return dict(name=name,task=task,fold=fold,root_seed=seed,seed=seed+fold,
        surface=({'S4':'S1','S5':'S2'}[surface] if surface else None),protocol=protocol,
        execution_commit=registry['execution_commit'],parent=registry['parents'][fold_key(task,fold)],fit=fit,
        objective='identity' if protocol=='P3' and task=='xc' else 'standard',
        selection='earliest strict minimum validation RMSE in original units',
        fold_statistics=scaler)


def unit_dir(phase,name,task,fold):
    return OUT/phase/name/task/f'fold{fold}'
