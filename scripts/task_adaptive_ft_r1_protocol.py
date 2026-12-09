"""Task-level assignments over the verified BASE and R0 artifacts."""
from pathlib import Path

from scripts.base_optimization_r1_protocol import (
    CACHE, CFG as BASE, CODE, FOLDS, HOME, LOG as PRIOR_LOG, NATIVE, OUT as PRIOR,
    SHARED, SPLITS, commit, fold_key, phasespec, read,
)
from src.modules import ua3d_base_opt_r6 as r6

CONFIG = CODE/'configs/ua3d_task_adaptive_ft_r1.json'
CFG = read(CONFIG)
PLAN = CFG['plan']
REL = Path('ua3d_task_adaptive_ft_20261210/r1')
OUT, LOG = HOME/'results'/REL, HOME/'logs'/REL
REGISTRY, MANIFEST = OUT/'registry.json', OUT/'dispatch.json'
HANDOFF = OUT/'gpu_handoff.json'
PAUSE = OUT/'gpu_handoff_pause.json'
SEARCH = CFG['arms']
FIVE = range(5)


def specs(task):
    return {arm: phasespec(arm, **patch) for arm, patch in SEARCH[task].items()}


def devices():
    return tuple(read(HANDOFF)['physical_gpus']) if HANDOFF.exists() else (2,)


def execution_commits():
    return (read(REGISTRY)['execution_commit'], read(HANDOFF)['execution_commit']) if HANDOFF.exists() else (
        read(REGISTRY)['execution_commit'],)


def config(spec, task, fold):
    reg = read(REGISTRY)
    current = commit()
    if current != execution_commits()[-1]:
        raise ValueError('training SHA changed after registration')
    return dict(plan=PLAN, revision='r1', spec=spec, task=task, fold=fold,
                seed=spec['fit']['root_seed']+fold, execution_commit=current,
                parent=reg['parents'][fold_key(task, fold)], cache=str(CACHE), split=str(SPLITS),
                precision='FP32 DET', selection='earliest strict minimum validation RMSE',
                shared_trainable=list(SHARED), joint_trainable=list(NATIVE), architecture=r6.CONFIG)


def choose(task, arms):
    """Choose a pre-TEST task recipe with positive mean and majority paired-fold gain."""
    control = next(iter(SEARCH[task]))
    baseline = [u['val']['r2'] for u in arms[control].values()]
    rows = {}
    for arm, units in arms.items():
        deltas = [unit['val']['r2']-ref for unit, ref in zip(units.values(), baseline, strict=True)]
        gain = sum(deltas)/len(deltas)
        wins = sum(d > 0 for d in deltas)
        rows[arm] = dict(delta_mean_r2=gain, improved_folds=wins, fold_deltas=deltas,
                         qualified=gain > 0 and wins >= CFG['validation_min_positive_folds'])
    eligible = [arm for arm, row in rows.items() if row['qualified']]
    winner = min(eligible, key=lambda arm: (-rows[arm]['delta_mean_r2'],
                 specs(task)[arm]['fit']['epochs'], arm)) if eligible else control
    return winner, rows
