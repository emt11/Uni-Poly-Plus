"""Train and evaluate individually frozen single-model BASE path variants."""
from src.training import seed_policy
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from src.training.frozen_fold import check_frozen_rows, load_frozen_weights

from scripts.opt_protocol import (ARMS, OUT, PLAN, SCHEMA, config, dataset, initialize, loader, model as build_model, optimizer)
from scripts.opt_protocol import SOURCE, TASKS
from scripts import base_modal_features as modal
from scripts.periodic_cell_fold import torch_write
from scripts.periodic_opt_device import PHYSICAL, attempt_gpu, initialize as device_init
from scripts.run_ua3d_base_ptmid_r1 import read, write
from src.dataset import ua3d_base_scratch3_r1 as data
from src.modules import ua3d_base_ptmid_r1 as mid
from src.modules.ua3d_stability import versions
from src.training.ua2d_a020_fp_fusion import scaler_validate, transform
from src.training.ua3d_base_scratch3_r1 import evaluate, seed_all
from src.training.ua3m_paperfuse import save_predictions

def run(phase, arm, task, fold, folder):
    folder.mkdir(parents=True, exist_ok=False)
    state = dict(phase=phase, started=time.time(), attempted=0, completed=0, train_rows=0,
                 validation_rows=0, test_rows=0, epochs=0)
    write(folder/'consumption.json', state)
    ds = None
    try:
        frozen = read(OUT/'frozen.json') if phase == 'test' else None
        unit = frozen['units'][f'{arm}/{task}/{fold}'] if frozen is not None else None
        fit_gpu = attempt_gpu(unit['config']) if unit is not None else PHYSICAL
        cfg = config(arm, task, fold, physical_gpu=fit_gpu)
        write(folder/'config.json', cfg)
        policy = device_init()
        write(folder/'runtime.json', dict(policy=policy, versions=versions()))
        seed_all()
        if phase == 'test':
            if frozen['time'] >= state['started'] or unit['config'] != cfg:
                raise ValueError('formal freeze identity')
            model = build_model(arm)
            load_frozen_weights(model, unit, SCHEMA, cfg)
            model.stage = 'joint'
            ds = dataset(task, fold, True)
            check_frozen_rows(ds, unit)
            scaler = unit['scaler']
            ds.targets = transform(ds.raw_targets, scaler)
            truth, pred, met = evaluate(model.to('cuda:0'), ds, loader(ds, ds.validation), scaler, state, 'test')
            save_predictions(folder/'predictions.npz', ds, truth, pred, smiles=np.asarray(ds.smiles))
            write(folder/'metrics.json', met)
        else:
            pt = torch.load(cfg['pt'], map_location='cpu', weights_only=False, mmap=True)
            head = None if seed_policy.ordinary() else torch.load(
                cfg['head'], map_location='cpu', weights_only=False, mmap=True)
            model = initialize(pt, head, task, fold, arm).to('cuda:0')
            del pt, head
            ds = dataset(task, fold, False)
            scaler = read(SOURCE/'finetune/R42_A'/task/f'fold{fold}/scaler.json')
            scaler_validate(ds.raw_targets, ds.train, scaler)
            ds.targets = transform(ds.raw_targets, scaler)
            train = loader(ds, ds.train, True, 42)
            val = loader(ds, ds.validation)
            if not seed_policy.ordinary():
                seed_all()
            torch_write(folder/'rng_start.pt', dict(model_rng=mid.source.rng_state(), loader=train.generator.get_state()))
            best = math.inf
            with (folder/'history.jsonl').open('x', buffering=1) as log:
                for stage, epochs in [('head', 10), ('joint', 60)]:
                    opt, groups = optimizer(model, stage)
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
