"""Immutable task, seed, and physical-run assignments for the joint campaign."""
from pathlib import Path

from scripts.base_optimization_r1_protocol import (
    CACHE, CFG as PREVIOUS, CODE, DOWN, FOLDS, HOME, MUTABLE, SPLITS, TASKS, commit, fold_key, read, sha, write,
)

CONFIG = CODE/'configs/ua3d_base_joint_r2.json'
CFG = read(CONFIG)
PLAN = CFG['plan']
REL = Path('ua3d_base_joint_20261210/r1')
OUT, LOG = HOME/'results'/REL, HOME/'logs'/REL
LEGACY = HOME/'results/ua3d_surface_fusion_20261208/r1/surface_tokens'
CONTROL_REPLAY = HOME/'results/ua3d_base_optimization_20261209/r1'
RICH = OUT/'rich_surface'
FIT = PREVIOUS['base_fit']
SEEDS = tuple(CFG['seeds'])
GPUS = tuple(CFG['gpu_devices'])
GROUPS = ('R0','S1','S2','S3','O1','O2','O3','S2-TASKLOSS')
PAIRS = (('S1','R0'),('S2','S1'),('S2','S3'),('S2','R0'),('O1','R0'),('O2','R0'),
         ('O3','R0'),('S2-TASKLOSS','S2'),('S2-TASKLOSS','R0'),('S2-TASKLOSS','O3'))
SPECIAL = ('eps','xc')


def physical(group, task, seed):
    if group in ('O1','O2','O3'):
        group = 'O1' if task == 'eps' and group in ('O1','O3') else (
            'O2' if task == 'xc' and group in ('O2','O3') else 'R0')
    if group == 'S2-TASKLOSS' and task not in SPECIAL:
        group = 'S2'
    return f'{group}-seed{seed}'


def matrix():
    return {group: {str(seed): {fold_key(t,f):physical(group,t,seed) for t,f in FOLDS}
                    for seed in SEEDS} for group in GROUPS}


def jobs():
    priority = ('R0','S2','S2-TASKLOSS','S3','S1','O1','O2')
    return [(f'{arm}-seed{seed}', task, fold)
            for task, fold in sorted(FOLDS, key=lambda pair: (
                -read(SPLITS/f'{pair[0]}.json')['sample_count'], pair[0], pair[1]))
            for arm in priority for seed in SEEDS
            if physical(arm,task,seed) == f'{arm}-seed{seed}' and (arm,seed) != ('R0',42)]


def recipe(name, task, fold, registry):
    arm, seed = name.rsplit('-seed',1)
    seed = int(seed)
    surface = 'S2' if arm == 'S2-TASKLOSS' else arm if arm in ('S1','S2','S3') else None
    objective = {'eps':'tail_mse','xc':'log1p'}.get(task,'standard') if arm in (
        'O1','O2','S2-TASKLOSS') else 'standard'
    return dict(name=name, task=task, fold=fold, root_seed=seed, seed=seed+fold, surface=surface,
                objective=objective, execution_commit=registry['execution_commit'],
                parent=registry['parents'][fold_key(task,fold)], fit=FIT,
                selection='earliest strict minimum validation RMSE in original units',
                fold_statistics=registry['surface_scalers'][f'{surface}/{task}/{fold}'] if surface else None)


def unit_dir(phase, name, task, fold):
    return OUT/phase/name/task/f'fold{fold}'
