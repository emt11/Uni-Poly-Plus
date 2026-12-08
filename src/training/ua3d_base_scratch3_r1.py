"""Exact BASE FT/validation and frozen single-model TEST workers."""
import json
import math
import os
import random
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from src.modules import ua3d_base_scratch3_r1 as m
from src.modules.ua3d_stability import configure
from src.dataset import ua3d_base_scratch3_r1 as d
from src.training.ua2d_a020_fp_fusion import scaler_validate, transform
from src.training.ua2d_p10k_nofp_align import metrics
from src.training.ua3m_paperfuse import save_predictions

ROOT = Path(__file__).resolve().parents[2]
CFG = json.loads((ROOT/'configs/ua3d_base_scratch3_r1_gpu2.json').read_text())
OUT = ROOT/CFG['output']


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    os.replace(temp, path)


def checkpoint(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as f:
        torch.save(value, f)


def seed_all():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)


def gpu_contract():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '2' or os.environ.get('WORLD_SIZE') != '1':
        raise ValueError('GPU2 world1 only')
    if torch.cuda.device_count() != 1 or 'GPU-'+str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-') != CFG['gpu_uuid']:
        raise ValueError('physical GPU2 UUID')


def unit_config(run, task, fold):
    return dict(plan=m.PLAN, revision='r1', run=run, task=task, fold=fold,
        pt_seed=42, seed=42, head_seed=20261025+100*m.TASKS.index(task)+fold,
        pt=str(OUT/'pretrain'/run/'deploy.pt'), head=str(OUT/'initialization'/run/'heads'/task/f'fold{fold}.pt'),
        input_cache=CFG['readonly_downstream_cache'], model=m.source.CONFIG,
        ft=m.FT, batch=24, workers=0, epochs=70, head_epochs=10,
        precision='FP32', optimizer='original BASE', selection='strict min validation RMSE')


def evaluate(model, ds, loader, scaler, state, kind):
    model.eval()
    y, pred = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to('cuda:0')
            p, _, _ = model.predict(batch)
            if not torch.isfinite(p).all():
                raise FloatingPointError(kind+' prediction nonfinite')
            y.append(batch.y.view(-1).cpu().numpy())
            pred.append(p.cpu().numpy())
            state[kind+'_rows'] += len(p)
    truth = transform(np.concatenate(y), scaler, True)
    prediction = transform(np.concatenate(pred), scaler, True)
    return truth, prediction, metrics(truth, prediction)


def train(run, task, fold):
    configure('DET')
    gpu_contract()
    seed_all()
    cfg = unit_config(run, task, fold)
    folder = OUT/'finetune'/run/task/f'fold{fold}'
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
        if pt.get('run') != run:
            raise ValueError('PT from another chain')
        model = m.initialize_ft(pt, head, task, fold)
        checkpoint(folder/'initial_state.pt', dict(plan=m.PLAN, run=run, task=task, fold=fold,
            seed=42, state_dict=m.clone_tree(model.state_dict())))
        del pt, head
        ds = d.Data(task, fold, False, ROOT/CFG['source_downstream'], ROOT/CFG['source_split'], ROOT/CFG['readonly_downstream_cache'])
        scaler_fit = StandardScaler().fit(ds.raw_targets[ds.train].reshape(-1, 1))
        scaler = dict(mean=scaler_fit.mean_.tolist(), scale=scaler_fit.scale_.tolist(), fit='train', transform='standard')
        scaler_validate(ds.raw_targets, ds.train, scaler)
        ds.targets = transform(ds.raw_targets, scaler)
        write(folder/'scaler.json', scaler)
        model.to('cuda:0')
        validation = d.loader(ds, ds.validation)
        training = d.loader(ds, ds.train, True, 42)
        expected = 70*len(training)
        seed_all()
        best_rmse = math.inf
        best = None
        with (folder/'history.jsonl').open('x') as history:
            for stage, epochs in (('head', 10), ('joint', 60)):
                opt, groups = m.base.optimizer_ft(model, stage)
                scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10, eta_min=3e-5)
                    if stage == 'head' else torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=10, T_mult=1, eta_min=1e-6))
                for se in range(epochs):
                    if time.time() >= json.loads((OUT/'clock.json').read_text())['ft_deadline_unix']:
                        raise TimeoutError('FT deadline')
                    tick = time.monotonic()
                    epoch = state['completed_epochs']+1
                    state.update(epochs_started=epoch, stage=stage)
                    write(folder/'consumption.json', state)
                    model.train()
                    losses = []
                    rates = [g['lr'] for g in opt.param_groups]
                    for batch in training:
                        batch = batch.to('cuda:0')
                        state['attempted_updates'] += 1
                        state['train_rows'] += len(batch.y)
                        if state['attempted_updates'] > expected:
                            raise ValueError('FT unit update budget')
                        opt.zero_grad(set_to_none=True)
                        loss, parts = model.training_loss(batch)
                        if not torch.isfinite(loss):
                            raise FloatingPointError('FT loss nonfinite')
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                        opt.step()
                        state['completed_updates'] += 1
                        losses.append(float(loss.detach()))
                    scheduler.step()
                    state['validation_started'] = epoch
                    y, pred, met = evaluate(model, ds, validation, scaler, state, 'validation')
                    save_predictions(folder/f'validation_epoch{epoch:03d}.npz', ds, y, pred, epoch=epoch)
                    if met['rmse'] < best_rmse:
                        best_rmse = met['rmse']
                        best = dict(epoch=epoch, stage=stage, **met)
                        checkpoint(folder/f'best_epoch{epoch:03d}.pt', dict(schema=m.FT_SCHEMA,
                            plan=m.PLAN, run=run, config=cfg, estimator='BEST',
                            state_dict=m.clone_tree(model.state_dict()), scaler=scaler, **best))
                        write(folder/'best_current.json', dict(**best, path=str(folder/f'best_epoch{epoch:03d}.pt')))
                    rec = dict(epoch=epoch, stage=stage, stage_epoch=se+1,
                        mean_loss=float(np.mean(losses)), validation=met, learning_rates=rates,
                        optimizer_groups=groups, seconds=time.monotonic()-tick,
                        gpu_peak_bytes=torch.cuda.max_memory_allocated())
                    history.write(json.dumps(rec, allow_nan=False)+'\n')
                    history.flush()
                    state['completed_epochs'] = epoch
                    state['gpu_peak_bytes'] = rec['gpu_peak_bytes']
                    write(folder/'consumption.json', state)
                    print(json.dumps(dict(run=run, task=task, fold=fold, **rec)), flush=True)
        if state['completed_epochs'] != 70 or state['completed_updates'] != expected:
            raise ValueError('FT incomplete')
        os.link(json.loads((folder/'best_current.json').read_text())['path'], folder/'best.pt')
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


def test(run, task, fold):
    configure('DET')
    gpu_contract()
    cfg = unit_config(run, task, fold)
    folder = OUT/'formal'/run/task/f'fold{fold}'
    folder.mkdir(parents=True, exist_ok=False)
    state = dict(status='RUNNING', pid=os.getpid(), run=run, task=task, fold=fold,
                 test_rows=0, started_unix=time.time())
    write(folder/'consumption.json', state)
    ds = None
    try:
        frozen = json.loads((OUT/'freeze.json').read_text())
        key = f'{run}/{task}/{fold}'
        entry = frozen['units'][key]
        source = OUT/'finetune'/run/task/f'fold{fold}'
        if entry['path'] != str(source/'best.pt') or entry['config'] != cfg:
            raise ValueError('frozen BEST identity')
        pack = torch.load(source/'best.pt', map_location='cpu', weights_only=False)
        if pack['schema'] != m.FT_SCHEMA or pack['config'] != cfg or pack['scaler'] != entry['scaler'] or pack['epoch'] != entry['epoch']:
            raise ValueError('frozen checkpoint schema')
        model = m.base.BaseOptFuse(False, ft=m.FT)
        m.native.strict_module_state(model, pack['state_dict'])
        model.stage = 'joint'
        ds = d.Data(task, fold, True, ROOT/CFG['source_downstream'], ROOT/CFG['source_split'], ROOT/CFG['readonly_downstream_cache'])
        if ds.indices != entry['test_indices'] or ds.keys.tolist() != entry['test_keys']:
            raise ValueError('frozen TEST row/key')
        ds.targets = transform(ds.raw_targets, pack['scaler'])
        model.to('cuda:0')
        y, pred, met = evaluate(model, ds, d.loader(ds, ds.validation), pack['scaler'], state, 'test')
        save_predictions(folder/'predictions.npz', ds, y, pred)
        write(folder/'metrics.json', dict(status='COMPLETE', config=cfg, scaler=pack['scaler'],
            best_epoch=pack['epoch'], **met))
        state.update(status='COMPLETE', ended_unix=time.time(), gpu_peak_bytes=torch.cuda.max_memory_allocated())
        write(folder/'consumption.json', state)
    except BaseException:
        state.update(status='FAILED', error=traceback.format_exc(), ended_unix=time.time())
        write(folder/'consumption.json', state)
        raise
    finally:
        if ds is not None:
            ds.close()
