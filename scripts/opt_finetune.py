"""Train one registered fold or evaluate its individually frozen BEST."""
from src.training import seed_policy
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from src.training.frozen_fold import check_frozen_rows, load_frozen_weights

from scripts.opt_registry import (ARMS, ITEM, OUT, SCHEMA, SOURCE, TASKS, build_model, config, dataset,
                                  initialize, layer_diagnostics, loader, optimizer)
from scripts.periodic_cell_fold import torch_write
from scripts.periodic_opt_device import PHYSICAL, attempt_gpu, initialize as device_init
from scripts.run_ua3d_base_ptmid_r1 import read, write
from src.modules import ua3d_base_ptmid_r1 as mid
from src.modules.ua3d_stability import versions
from src.training.ua2d_a020_fp_fusion import scaler_validate, transform
from src.training.ua3d_base_scratch3_r1 import evaluate, seed_all
from src.training.ua3m_paperfuse import save_predictions


def persist_batch_consumption(batches, state, path):
    for batch in batches:
        yield batch
        write(path,state)


def run(phase, arm, task, fold, folder, *, pt_directory=None):
    folder.mkdir(parents=True, exist_ok=False)
    state = dict(phase=phase, started=time.time(), attempted=0, completed=0, train_rows=0,
                 validation_rows=0, test_rows=0, epochs=0)
    write(folder/'consumption.json', state)
    ds = None
    try:
        frozen = read(OUT/'frozen.json') if phase == 'test' else None
        unit = frozen['units'][f'{arm}/{task}/{fold}'] if frozen is not None else None
        fit_gpu = attempt_gpu(unit['config']) if unit is not None else PHYSICAL
        cfg = config(arm, task, fold, physical_gpu=fit_gpu, pt_directory=pt_directory)
        write(folder/'config.json', cfg)
        policy = device_init()
        write(folder/'runtime.json', dict(policy=policy, versions=versions()))
        seed_all()
        if phase == 'test':
            if frozen['time'] >= state['started'] or unit['config'] != cfg:
                raise ValueError('formal freeze identity')
            model = build_model(arm)
            load_frozen_weights(model, unit, SCHEMA, cfg)
            if ITEM=='21':
                from scripts.opt_rank import merge
                merge(model,arm)
            model.stage = 'joint'
            ds = dataset(task, fold, True)
            check_frozen_rows(ds, unit)
            scaler = unit['scaler']
            ds.targets = transform(ds.raw_targets, scaler)
            gate_stats=None
            if ITEM=='07':
                from scripts.opt_group_gate import GateStats
                gate_stats=GateStats()
                model.fusion.register_forward_hook(gate_stats)
            if ITEM=='26':
                model.to('cuda:0')
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                timing_start=time.monotonic()
                inference_started_at=time.time()
            truth, pred, met = evaluate(model.to('cuda:0'), ds, loader(ds, ds.validation), scaler, state, 'test')
            if ITEM=='26':
                torch.cuda.synchronize()
                inference_ended_at=time.time()
                write(folder/'cost.json',dict(inference_seconds=time.monotonic()-timing_start,
                      inference_started_at=inference_started_at,inference_ended_at=inference_ended_at,
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(),rows=len(truth),
                      parameters=sum(p.numel() for p in model.parameters())))
            if gate_stats is not None:
                write(folder/'gate_groups.json',gate_stats.result())
            metadata=dict(smiles=np.asarray(ds.smiles))
            if ITEM in ('09','11'):
                from scripts.native_arap_model import structure_features
                counts=np.asarray([structure_features()[smiles][1] for smiles in ds.smiles],dtype=np.int8)
                metadata.update(conformer_count=counts,extra_available=np.asarray(unit['available'])&(counts>=2))
            save_predictions(folder/'predictions.npz',ds,truth,pred,**metadata)
            write(folder/'metrics.json', met)
            if ITEM=='25':
                model.stress=True
                state['stress_rows']=0
                progress=folder/'consumption.json'
                write(progress,state)
                stress_batches=persist_batch_consumption(loader(ds,ds.validation),state,progress)
                stress_y,stress_pred,extra=evaluate(model,ds,stress_batches,scaler,state,'stress')
                if not np.array_equal(stress_y,truth) or state['stress_rows']!=len(truth):
                    raise ValueError('stress evaluation rows')
                save_predictions(folder/'stress.npz',ds,stress_y,stress_pred,**metadata,used_geometry=np.zeros(len(truth),dtype=bool))
                write(folder/'stress_metrics.json',extra)
        else:
            pt = torch.load(cfg['pt'], map_location='cpu', weights_only=False, mmap=True)
            if pt.get('seed_policy') != cfg.get('pt_seed_policy'):
                raise ValueError('PT checkpoint seed policy differs from the selected source')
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
            average=None
            if ITEM=='24':
                from scripts.opt_ema import Estimate,Shadow
                average=Estimate(folder,config('EMA',task,fold))
            best = math.inf
            with (folder/'history.jsonl').open('x', buffering=1) as log:
                for stage, epochs in [('head', 10), ('joint', 60)]:
                    opt, groups = optimizer(model, stage, arm)
                    if average is not None and stage=='joint':
                        average.shadow=Shadow(model)
                    diagnostics = layer_diagnostics(model,opt,stage)
                    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, 10, eta_min=3e-5)
                                 if stage=='head' else torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, 10, eta_min=1e-6))
                    for _ in range(epochs):
                        model.train()
                        for step, batch in enumerate(train,1):
                            state['attempted'] += 1
                            state['train_rows'] += len(batch.identity)
                            write(folder/'consumption.json', state)
                            opt.zero_grad(set_to_none=True)
                            if ITEM in ('22','23'):
                                model.step_index(state['epochs'],step,len(train))
                            loss, _ = model.training_loss(batch.to('cuda:0'))
                            if not torch.isfinite(loss):
                                raise FloatingPointError('nonfinite FT loss')
                            loss.backward()
                            if diagnostics is not None and step==len(train):
                                gradients=diagnostics.gradients()
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                            opt.step()
                            if average is not None and average.shadow is not None:
                                average.shadow.update()
                            state['completed'] += 1
                        if diagnostics is not None:
                            with (folder/'layer_diagnostics.jsonl').open('a') as output:
                                output.write(json.dumps(diagnostics.epoch(state['epochs']+1,gradients),allow_nan=False)+'\n')
                        if ITEM in ('22','23','25'):
                            with (folder/'objective_diagnostics.jsonl').open('a') as output:
                                output.write(json.dumps(dict(epoch=state['epochs']+1,**model.epoch_diagnostics()),allow_nan=False)+'\n')
                        scheduler.step()
                        _, _, met = evaluate(model, ds, val, scaler, state, 'validation')
                        state['epochs'] += 1
                        epoch = state['epochs']
                        if not math.isfinite(met['rmse']):
                            raise FloatingPointError('nonfinite validation RMSE')
                        common = dict(config=cfg, schema=SCHEMA, scaler=scaler, epoch=epoch,
                                      stage=stage, validation=met)
                        if average is not None:
                            ema_met=met
                            if average.shadow is not None:
                                with torch.random.fork_rng(devices=[]):
                                    _,_,ema_met=evaluate(average.shadow.model,ds,val,scaler,state,'validation')
                            average.record(common,model,ema_met)
                            with (average.folder/'history.jsonl').open('a') as paired_log:
                                paired_log.write(json.dumps(dict(epoch=epoch,metrics=ema_met,shared_steps=state['completed']),allow_nan=False)+'\n')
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
