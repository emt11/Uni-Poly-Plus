"""Registered BASE optimization contract and immutable fold identities."""
from hashlib import file_digest
from pathlib import Path
import json
import os
import subprocess

from src.modules import ua3d_base_opt_r6 as r6
from src.training.ua3d_base_scratch3_r1 import write

CODE = Path(__file__).resolve().parents[1]
HOME = Path(os.environ.get('UNI_BASE_OPT_WORKSPACE', '/root/workspace/Uni-Poly-Plus-master'))
REL = Path('ua3d_base_optimization_20261209/r1')
OUT, LOG = HOME/'results'/REL, HOME/'logs'/REL
TASKS = ('eea', 'egb', 'egc', 'ei', 'eps', 'nc', 'xc')
FOLDS = tuple((task, fold) for task in TASKS for fold in range(5))
CFG = json.loads((CODE/'configs/ua3d_base_optimization_r1.json').read_text())
PLAN = CFG['plan']
PARENT = HOME/CFG['parent']
CONTROL = HOME/CFG['historical_control']
CONTROL_ARM = CFG['historical_control_arm']
CACHE = HOME/'results/ua3d_path_degree_20261124/r1/inputs'
DOWN = HOME/'data/processed/mcl_ph_r4_20260930/downstream_direct_01.staging'
SPLITS = HOME/'data/splits/mips_paper5_outer'
SHARED = ('A2.', 'A3.', 'Q2.', 'Q3.', 'fusion.', 'head.')
NATIVE = ('o8.layers.4.', 'o8.layers.5.', 'norm2.')
MUTABLE = SHARED + NATIVE
SCHEMA = 'ua3d-base-optimization-best-r1'
REGISTRY = OUT/'registry.json'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def commit():
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=CODE, text=True).strip()


def fold_key(task, fold):
    return f'{task}/{fold}'


def phasespec(name, source=None, **changes):
    value = CFG['base_fit'] if source is None else source['fit']
    return dict(id=name, fit={**value, **changes})


def regularization_specs():
    return [phasespec(name, head_dropout=values[0], weight_decay=values[1])
            for name, values in CFG['regularization'].items()]


def folder(phase, run, task, fold):
    return OUT/phase/run/task/f'fold{fold}'


def config(spec, task, fold):
    reg = read(REGISTRY)
    if commit() != reg['execution_commit']:
        raise ValueError('training SHA changed after registration')
    parent = reg['parents'][fold_key(task, fold)]
    return dict(plan=PLAN, revision='r1', spec=spec, task=task, fold=fold, seed=spec['fit']['root_seed']+fold,
                execution_commit=reg['execution_commit'], parent=parent, cache=str(CACHE), split=str(SPLITS),
                precision='FP32 DET', selection='earliest strict minimum validation RMSE',
                shared_trainable=list(SHARED), joint_trainable=list(NATIVE), architecture=r6.CONFIG)
