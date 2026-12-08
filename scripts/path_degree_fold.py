"""Train and evaluate individually frozen single-model BASE path variants."""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from scripts.path_degree_model import PathDegreeFuse, initialize
from scripts.native_path_prepare import ROOT
from scripts import base_modal_features as modal
from scripts.periodic_cell_fold import torch_write
from scripts.periodic_opt_device import initialize as device_init
from scripts.run_ua3d_base_ptmid_r1 import read, write
from src.dataset import ua3d_base_scratch3_r1 as data
from src.modules import ua3d_base_ptmid_r1 as mid
from src.modules.ua3d_stability import versions
from src.training.ua2d_a020_fp_fusion import scaler_validate, transform
from src.training.ua3d_base_scratch3_r1 import evaluate, seed_all
from src.training.ua3m_paperfuse import save_predictions

PLAN = 'UA3D-PATH-DEGREE-20261124-01'
SCHEMA = 'ua3d-path-degree-ft-r1'
MID = ROOT/'results/ua3d_base_ptmid_20261119/r1/initialization/midpoint.pt'
SOURCE = ROOT/'results/ua3d_base_scratch3_20261116/r1/repairs/bootstrap_r2'
TASKS = ('eea','egb','egc','ei','eps','nc','xc')


OUT = ROOT / 'results/ua3d_path_degree_20261124/r1'
CACHE = OUT / 'inputs'
SPLITS = ROOT / modal.INPUTS['source_split']
DOWN = ROOT / modal.INPUTS['source_downstream']
ARMS = ('C', 'CONST', 'DEGREE')


def dataset(task, fold, formal):
    return data.Data(task, fold, formal, DOWN, SPLITS, CACHE)


def config(arm, task, fold):
    return dict(plan=PLAN, arm=arm, task=task, fold=fold, ft=mid.FT, seed=42, pt=str(MID),
                head=str(SOURCE/'initialization/R42_A/heads'/task/f'fold{fold}.pt'),
                head_seed=20261025+100*TASKS.index(task)+fold, batch=24, workers=0,
                epochs=70, head_epochs=10, selection='earliest strict lowest validation RMSE',
                bins=1024, extra_logit_offset=-2., physical_gpu=2,
                new_parameters={'C':0, 'CONST':48, 'DEGREE':96}[arm],
                input_cache=str(CACHE), split=str(SPLITS), precision='FP32',
                topology='native C ordered 3/4-hop', init_long_correction=0.)


def run(phase, arm, task, fold, folder):
    folder.mkdir(parents=True, exist_ok=False)
    cfg = config(arm, task, fold)
    write(folder/'config.json', cfg)
    state = dict(phase=phase, started=time.time(), attempted=0, completed=0, train_rows=0,
                 validation_rows=0, test_rows=0, epochs=0)
    write(folder/'consumption.json', state)
    ds = None
    try:
        policy = device_init()
        write(folder/'runtime.json', dict(policy=policy, versions=versions()))
        seed_all()
        if phase == 'test':
            frozen = read(OUT/'frozen.json')
            unit = frozen['units'][f'{arm}/{task}/{fold}']
            if frozen['time'] >= state['started'] or unit['config'] != cfg:
                raise ValueError('formal freeze identity')
            pack = torch.load(unit['best'], map_location='cpu', weights_only=False, mmap=True)
            if (pack['schema'], pack['config'], pack['scaler'], pack['epoch'], pack['estimator']) != (
                    SCHEMA, cfg, unit['scaler'], unit['epoch'], 'BEST'):
                raise ValueError('frozen checkpoint identity')
            model = PathDegreeFuse(arm)
            mid.native.strict_module_state(model, pack['state_dict'])
            model.stage = 'joint'
            ds = dataset(task, fold, True)
            if ds.indices != unit['indices'] or ds.keys.tolist() != unit['keys'] or ds.smiles != unit['smiles']:
                raise ValueError('frozen TEST row/key/chemistry')
            scaler = unit['scaler']
            ds.targets = transform(ds.raw_targets, scaler)
            truth, pred, met = evaluate(model.to('cuda:0'), ds, data.loader(ds, ds.validation), scaler, state, 'test')
            save_predictions(folder/'predictions.npz', ds, truth, pred, smiles=np.asarray(ds.smiles))
            write(folder/'metrics.json', met)
        else:
            pt, head = (torch.load(p, map_location='cpu', weights_only=False, mmap=True)
                        for p in (cfg['pt'],cfg['head']))
            model = initialize(pt, head, task, fold, arm).to('cuda:0')
            del pt, head
            ds = dataset(task, fold, False)
            scaler = read(SOURCE/'finetune/R42_A'/task/f'fold{fold}/scaler.json')
            scaler_validate(ds.raw_targets, ds.train, scaler)
            ds.targets = transform(ds.raw_targets, scaler)
            train = data.loader(ds, ds.train, True, 42)
            val = data.loader(ds, ds.validation)
            seed_all()
            torch_write(folder/'rng_start.pt', dict(model_rng=mid.source.rng_state(), loader=train.generator.get_state()))
            best = math.inf
            with (folder/'history.jsonl').open('x', buffering=1) as log:
                for stage, epochs in [('head', 10), ('joint', 60)]:
                    opt, groups = mid.base.optimizer_ft(model, stage)
                    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, 10, eta_min=3e-5)
                                 if stage=='head' else torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, 10, eta_min=1e-6))
                    for _ in range(epochs):
                        model.train()
                        for batch in train:
                            state['attempted'] += 1
                            state['train_rows'] += len(batch.identity)
                            write(folder/'consumption.json', state)
                            opt.zero_grad(set_to_none=True)
                            loss, _ = model.training_loss(batch.to('cuda:0'))
                            if not torch.isfinite(loss):
                                raise FloatingPointError('nonfinite FT loss')
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                            opt.step()
                            state['completed'] += 1
                        scheduler.step()
                        _, _, met = evaluate(model, ds, val, scaler, state, 'validation')
                        state['epochs'] += 1
                        epoch = state['epochs']
                        if not math.isfinite(met['rmse']):
                            raise FloatingPointError('nonfinite validation RMSE')
                        common = dict(config=cfg, schema=SCHEMA, scaler=scaler, epoch=epoch,
                                      stage=stage, validation=met)
                        if met['rmse'] < best:
                            best = met['rmse']
                            torch_write(folder/'best.pt', dict(**common, estimator='BEST', state_dict=model.state_dict()))
                            write(folder/'best.json', common)
                        if epoch == 70:
                            torch_write(folder/'terminal.pt', dict(**common, estimator='terminal', state_dict=model.state_dict()))
                        log.write(json.dumps(dict(epoch=epoch, stage=stage, metrics=met, groups=groups,
                                                  next_lr=scheduler.get_last_lr()), allow_nan=False)+'\n')
                        write(folder/'consumption.json', state)
            if state['completed'] != 70 * len(train):
                raise ValueError('optimizer budget mismatch')
        state['complete'] = True
    finally:
        if ds is not None:
            ds.close()
        state['ended'] = time.time()
        write(folder/'consumption.json', state)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('phase', choices=('fit','test'))
    p.add_argument('arm', choices=ARMS)
    p.add_argument('task', choices=TASKS)
    p.add_argument('fold', type=int, choices=range(5))
    p.add_argument('folder', type=Path)
    a = p.parse_args()
    run(a.phase, a.arm, a.task, a.fold, a.folder)
