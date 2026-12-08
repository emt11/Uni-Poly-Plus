"""Exact BASE FT/validation and frozen single-model TEST workers."""
import json
import math
import os
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from src.modules import ua3d_base_ptmid_r1 as m
from src.modules.ua3d_stability import configure
from src.dataset import ua3d_base_scratch3_r1 as d
from src.training.ua2d_a020_fp_fusion import scaler_validate, transform
from src.training.ua3m_paperfuse import save_predictions
from src.training.ua3d_base_scratch3_r1 import checkpoint, evaluate, seed_all, write

ROOT = Path(__file__).resolve().parents[2]
from scripts.ptmid_config import load_config
CFG = load_config(ROOT)
OUT = ROOT/CFG['output']


def gpu_contract():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '0' or os.environ.get('WORLD_SIZE') != '1':
        raise ValueError('GPU0 world1 only')
    if torch.cuda.device_count() != 1 or 'GPU-'+str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-') != CFG['gpu_uuid']:
        raise ValueError('physical GPU0 UUID')


def unit_config(run, task, fold):
    arm = run.removesuffix('_REPRO')
    source = ROOT/CFG['source']
    return dict(plan=m.PLAN, revision=CFG['revision'], run=run, arm=arm, task=task, fold=fold,
        pt_seed=42, seed=42, head_seed=20261025+100*m.TASKS.index(task)+fold,
        pt=str(source/'pretrain/R42_A/deploy.pt' if arm == 'C0_GPU0' else ROOT/CFG.get('previous',CFG['output'])/'initialization/midpoint.pt'),
        head=str(source/'initialization/R42_A/heads'/task/f'fold{fold}.pt'),
        input_cache=CFG['readonly_downstream_cache'], model=m.source.source.CONFIG,
        ft=m.FT, batch=24, workers=0, epochs=70, head_epochs=10,
        precision='FP32', optimizer='original BASE grouped AdamW', sp_lambda=0.0, selection='strict min validation RMSE')


def train(run, task, fold, attempt=1):
    numerical = configure('DET')
    gpu_contract()
    seed_all()
    cfg = unit_config(run, task, fold)
    folder = OUT/'finetune'/run/task/f'fold{fold}'/f'attempt{attempt}'
    folder.mkdir(parents=True, exist_ok=False)
    write(folder/'config.json', cfg)
    state = dict(status='RUNNING', pid=os.getpid(), run=run, task=task, fold=fold,
        started_unix=time.time(), epochs_started=0, completed_epochs=0,
        attempted_updates=0, completed_updates=0, train_rows=0,
        validation_rows=0, gpu_peak_bytes=0)
    write(folder/'consumption.json', state)
    ds = None
    try:
        pt = torch.load(cfg['pt'], map_location='cpu', weights_only=False)
        head = torch.load(cfg['head'], map_location='cpu', weights_only=False)
        model = m.initialize_ft(pt, head, task, fold, cfg['arm'])
        del head
        ds = d.Data(task, fold, False, ROOT/CFG['source_downstream'], ROOT/CFG['source_split'], ROOT/CFG['readonly_downstream_cache'])
        scaler = json.loads((ROOT/CFG['source']/'finetune/R42_A'/task/f'fold{fold}/scaler.json').read_text())
        scaler_validate(ds.raw_targets, ds.train, scaler)
        ds.targets = transform(ds.raw_targets, scaler)
        write(folder/'scaler.json', scaler)
        model.to('cuda:0')
        write(folder/'initialization.json', dict(config=cfg, strict_conversion=True,
            numerical=numerical, loader_generator_seed=42, train_rows=len(ds.train), validation_rows=len(ds.validation)))
        del pt
        validation = d.loader(ds, ds.validation)
        training = d.loader(ds, ds.train, True, 42)
        expected = 70*len(training)
        seed_all()
        checkpoint(folder/'rng_start.pt', m.source.rng_state())
        best_rmse = math.inf
        best = None
        with (folder/'history.jsonl').open('x') as history:
            for stage, epochs in (('head', 10), ('joint', 60)):
                if stage == 'joint':
                    wait_for_gpu(folder, state)
                opt, groups = m.base.optimizer_ft(model, stage)
                scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10, eta_min=3e-5)
                    if stage == 'head' else torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=10, T_mult=1, eta_min=1e-6))
                for se in range(epochs):
                    tick = time.monotonic()
                    epoch = state['completed_epochs']+1
                    state.update(epochs_started=epoch, stage=stage)
                    write(folder/'consumption.json', state)
                    model.train()
                    losses = []
                    diagnostics = []
                    grad_norms = []
                    group_norms = []
                    rates = [g['lr'] for g in opt.param_groups]
                    for batch in training:
                        batch = batch.to('cuda:0')
                        state['attempted_updates'] += 1
                        state['train_rows'] += len(batch.y)
                        if state['attempted_updates'] > expected:
                            raise ValueError('FT unit update budget')
                        write(folder/'consumption.json', state)
                        opt.zero_grad(set_to_none=True)
                        loss, parts = model.training_loss(batch)
                        if not torch.isfinite(loss):
                            raise FloatingPointError('FT loss nonfinite')
                        loss.backward()
                        group_norms.append(torch.stack([
                            torch.linalg.vector_norm(torch.stack([p.grad.detach().norm(2)
                                for p in group['params'] if p.grad is not None]), 2)
                            for group in opt.param_groups]).cpu().tolist())
                        grad_norms.append(float(torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)))
                        diagnostics.append({**{k:float(v) for k,v in parts.items()},
                            'weighted_align':float(parts['align'])*.08,
                            'weighted_entropy':-float(parts['entropy'])*.08,
                            'gate_mean':model.last_diagnostics['gate_mean'].cpu().tolist(),
                            'gate_entropy':float(model.last_diagnostics['gate_entropy'])})
                        opt.step()
                        state['completed_updates'] += 1
                        write(folder/'consumption.json', state)
                        losses.append(float(loss.detach()))
                    scheduler.step()
                    state['validation_started'] = epoch
                    y, pred, met = evaluate(model, ds, validation, scaler, state, 'validation')

                    mean_loss = float(np.mean(losses))
                    if met['rmse'] < best_rmse:
                        best_rmse = met['rmse']
                        best = dict(epoch=epoch, stage=stage, **met)
                        temp = folder/'best.pt.tmp'
                        torch.save(dict(schema=m.FT_SCHEMA, plan=m.PLAN, run=run, config=cfg,
                            estimator='BEST', state_dict=m.source.clone_tree(model.state_dict()), scaler=scaler, **best), temp)
                        os.replace(temp, folder/'best.pt')
                        save_predictions(folder/'validation_best.npz', ds, y, pred, epoch=epoch)
                    rec = dict(epoch=epoch, stage=stage, stage_epoch=se+1,
                        mean_loss=mean_loss, validation=met, learning_rates=rates,
                        optimizer_groups=groups, diagnostics={k:np.mean([x[k] for x in diagnostics],axis=0).tolist() for k in diagnostics[0]}, gradient_norm=float(np.mean(grad_norms)), optimizer_group_gradient_norms=np.mean(group_norms,axis=0).tolist(), seconds=time.monotonic()-tick,
                        gpu_peak_bytes=torch.cuda.max_memory_allocated())
                    history.write(json.dumps(rec, allow_nan=False)+'\n')
                    history.flush()
                    state['completed_epochs'] = epoch
                    state['gpu_peak_bytes'] = rec['gpu_peak_bytes']
                    write(folder/'consumption.json', state)
                    print(json.dumps(dict(run=run, task=task, fold=fold, **rec)), flush=True)
        if state['completed_epochs'] != 70 or state['completed_updates'] != expected:
            raise ValueError('FT incomplete')
        write(folder/'metrics.json', dict(status='COMPLETE', BEST=best, scaler=scaler, config=cfg))
        state.update(status='COMPLETE', ended_unix=time.time())
        write(folder/'consumption.json', state)
    except BaseException:
        state.update(status='FAILED', error=traceback.format_exc(), ended_unix=time.time())
        write(folder/'consumption.json', state)
        raise
    finally:
        if ds is not None:
            ds.close()


def test(run, task, fold, attempt=1):
    numerical = configure('DET')
    gpu_contract()
    folder = OUT/'formal'/run/task/f'fold{fold}'/f'attempt{attempt}'
    folder.mkdir(parents=True, exist_ok=False)
    state = dict(status='RUNNING', pid=os.getpid(), run=run, task=task, fold=fold,
                 test_rows=0, started_unix=time.time())
    write(folder/'consumption.json', state)
    ds = None
    try:
        frozen = json.loads((OUT/'selection/final_frozen.json').read_text())
        key = f'{run}/{task}/{fold}'
        entry = frozen['units'][key]
        canonical = resolve_unit(run, task, fold)
        if entry['path'] != canonical['best'] or entry['config'] != canonical['config']:
            raise ValueError('frozen canonical BEST identity')
        pack = torch.load(entry['path'], map_location='cpu', weights_only=False)
        if pack['schema'] != m.FT_SCHEMA or pack['plan'] != m.PLAN or pack['config'] != entry['config'] or pack['scaler'] != entry['scaler'] or pack['epoch'] != entry['epoch']:
            raise ValueError('frozen checkpoint schema/config/scaler/epoch')
        model = m.ft_model(entry['config']['arm'])
        m.native.strict_module_state(model, pack['state_dict'])
        model.stage = 'joint'
        ds = d.Data(task, fold, True, ROOT/CFG['source_downstream'], ROOT/CFG['source_split'], ROOT/CFG['readonly_downstream_cache'])
        if ds.indices != entry['test_indices'] or ds.keys.tolist() != entry['test_keys']:
            raise ValueError('frozen TEST row/key')
        ds.targets = transform(ds.raw_targets, pack['scaler'])
        model.to('cuda:0')
        y, pred, met = evaluate(model, ds, d.loader(ds, ds.validation), pack['scaler'], state, 'test')
        save_predictions(folder/'predictions.npz', ds, y, pred)
        write(folder/'metrics.json', dict(status='COMPLETE', estimator_config=entry['config'],
            runner_revision=CFG['revision'], scaler=pack['scaler'], best_epoch=pack['epoch'], **met))
        state.update(status='COMPLETE', ended_unix=time.time(), gpu_peak_bytes=torch.cuda.max_memory_allocated())
        write(folder/'consumption.json', state)
    except BaseException:
        state.update(status='FAILED', error=traceback.format_exc(), ended_unix=time.time())
        write(folder/'consumption.json', state)
        raise
    finally:
        if ds is not None:
            ds.close()


def resolve_unit(run, task, fold, registry=None):
    registry = registry if registry is not None else json.loads((OUT/'registry/canonical.json').read_text())
    entry = registry['units'][f'{run}/{task}/{fold}']
    if (entry['config']['run'], entry['config']['task'], entry['config']['fold']) != (run, task, fold):
        raise ValueError('canonical alias identity')
    return entry


def wait_for_gpu(folder, state):
    import subprocess
    while True:
        row = subprocess.check_output(['nvidia-smi', '-i', '0', '--query-gpu=uuid,memory.free',
            '--format=csv,noheader,nounits'], text=True, timeout=10).strip().split(', ')
        if row[0] != CFG['gpu_uuid']:
            raise ValueError('GPU0 stage identity')
        free = int(row[1])*2**20
        peaks = json.loads((OUT/'gpu_peaks.json').read_text())
        peak = peaks['current_worker_bytes'] or peaks['ft_bytes']
        threshold = max(8*2**30, 1.25*peak+2*2**30) if peak else 8*2**30
        state.update(admission_phase='head_to_joint', free_gpu_bytes=free, admission_threshold=threshold)
        write(folder/'consumption.json', state)
        if free >= threshold:
            write(folder/'joint_admission.json', dict(time_unix=time.time(), free_gpu_bytes=free,
                threshold=threshold, sampled_nvml_peak_bytes=peak))
            return
        time.sleep(5)
