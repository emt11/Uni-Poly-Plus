"""Registered treatments and their shared native fine-tuning contract."""
from src.training import seed_policy
import os
from pathlib import Path
import torch

from scripts.path_degree_fold import ROOT, MID, SOURCE, CACHE, DOWN, SPLITS, TASKS, dataset
from scripts.periodic_opt_device import PHYSICAL
from scripts.run_ua3d_base_ptmid_r1 import read
from scripts import opt_local_fusion
from src.modules import ua3d_base_ptmid_r1 as mid
from src.dataset import ua3m_paperfuse as data

ITEM = os.environ['UNI_OPT_ITEM']
STUDIES = {
    '06': ('BASE', 'BROADCAST', 'PERMUTE', 'MATCH'),
}
ARMS = STUDIES[ITEM]
PRIMARY = ARMS[-1]
CONTROL = ARMS[0]
PLAN = f'UA3D-OPT-{ITEM}-20261124'
SCHEMA = f'ua3d-opt-{ITEM}-ft-r1'
DIRECTORY = Path('ua3d_optimization_20261124') / ITEM / 'r1'
OUT, LOG = ROOT/'results'/DIRECTORY, ROOT/'logs'/DIRECTORY
PAIRS = [(arm, CONTROL) for arm in ARMS[1:]] + [(PRIMARY, arm) for arm in ARMS[1:-1]]


def config(arm, task, fold, *, physical_gpu=PHYSICAL):
    cfg = dict(plan=PLAN, arm=arm, task=task, fold=fold, ft=mid.FT, seed=42,
                head=str(SOURCE/'initialization/R42_A/heads'/task/f'fold{fold}.pt'), pt=str(MID),
                batch=24, workers=0, epochs=70, head_epochs=10, physical_gpu=physical_gpu,
                source_inputs=str(CACHE), registration=str(OUT/'registration.md'),
                selection='earliest strict minimum validation RMSE', schema=SCHEMA)

    return seed_policy.fold_config(cfg)


def model(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return opt_local_fusion.LocalFusion(arm)


def initialize(pt, head, task, fold, arm):
    if seed_policy.ordinary():
        if (pt['schema'], pt['plan'], pt['alpha']) != (mid.MID_SCHEMA, mid.PLAN, .5):
            raise ValueError('midpoint source identity')
        result = model(arm)
        state = dict(pt['state_dict'])
        state.update({'fusion.' + k: v for k, v in pt['ft_fusion_state'].items()})
        state.update({k: v for k, v in result.state_dict().items()
                      if k.startswith(('head.', 'atom_local.', 'geom_local.', 'local_out.'))})
        mid.native.strict_module_state(result, state)
        return result
    base = mid.initialize_ft(pt, head, task, fold, 'MID50')
    result = model(arm)
    state = result.state_dict()
    state.update(base.state_dict())
    mid.native.strict_module_state(result, state)
    return result


def loader(ds, positions, shuffle=False, seed=42):
    stream = data.loader(ds, positions, shuffle, seed)
    stream.collate_fn = opt_local_fusion.collate
    return stream


optimizer = mid.base.optimizer_ft
