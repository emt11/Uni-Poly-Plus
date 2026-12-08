"""Fit or formally evaluate one registered periodic-cell property model on physical GPU0."""

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from scripts import base_modal_features as modal
from scripts.base_physhead_eval import seed_all, split_for
from scripts.periodic_cell_model import ARMS, CellRegressor, materialize
from scripts.periodic_cell_report import PLAN, TASKS, checkpoint_identity
from scripts.prepare_periodic_cell import CellStore
from src.dataset import ua3d_base_scratch3_r1 as data
from src.modules import ua3d_base_ptmid_r1 as mid
from src.modules.ua3d_stability import rng_state, versions
from src.training.ua2d_a020_fp_fusion import scaler_validate, transform
from src.training.ua2d_p10k_nofp_align import metrics

SCHEMA = 'ua3d-periodic-cell-single-r1'
DEVICE = 'cuda:0'
EPOCHS, BATCH = 30, 24
CONFIG = dict(seed=42, batch=BATCH, epochs=EPOCHS, optimizer='AdamW', lr=5e-4, lr_min=5e-5,
              weight_decay=.01, betas=[.9, .999], eps=1e-8, scheduler='cosine_per_epoch',
              loss='standardized_mse', best='minimum_original_validation_rmse_earliest',
              dropout=mid.FT['phead'], precision='float32', active='head', init='matched_MID50_BEST',
              order='seed42_cpu_randperm_per_epoch', version=SCHEMA)


def write(path, obj):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, allow_nan=False, indent=2) + '\n')
    temp.replace(path)


def torch_write(path, obj):
    temp = path.with_suffix('.tmp')
    torch.save(obj, temp)
    temp.replace(path)


def cpu_state(module):
    return {k: v.detach().to('cpu', copy=True) for k, v in module.state_dict().items()}


def dataset(task, fold, formal):
    c = modal.INPUTS
    return data.Data(task, fold, formal, modal.ROOT / c['source_downstream'],
                     modal.ROOT / c['source_split'], modal.ROOT / c['readonly_downstream_cache'])


def traverse(model, ds, positions, arm, store, *, predictions=False, progress=None):
    values, availability = [], []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(positions), BATCH):
            group = positions[start:start+BATCH]
            batch = materialize(ds, group, arm, store)
            if batch.identity != [ds.smiles[j] for j in group]:
                raise ValueError('batch identity drift')
            if progress:
                progress('attempted_rows', len(group))
            availability.append(batch.availability.numpy().copy())
            batch = batch.to(DEVICE)
            result = model(batch) if predictions else model.features(batch)
            expected = (len(group),) if predictions else (len(group), 256)
            if result.dtype != torch.float32 or tuple(result.shape) != expected or not torch.isfinite(result).all():
                raise FloatingPointError('forward shape, dtype or finiteness')
            values.append(result.cpu())
            if progress:
                progress('completed_rows', len(group))
    return torch.cat(values), np.concatenate(availability)


def submit_predictions(raw, positions, pred_std, scaler):
    y = raw[positions]
    pred = transform(pred_std.detach().cpu().numpy(), scaler, inverse=True)
    if y.ndim != 1 or y.shape != pred.shape or not np.isfinite(pred).all():
        raise ValueError('row/label/prediction schema mismatch')
    return pred, metrics(y, pred)


def fit(args, ds, store, parent, prog):
    model = CellRegressor(modal._load_mid50(args.task, args.fold, parent), args.arm)
    scaler = scaler_validate(ds.raw_targets, ds.train, parent['scaler'])
    ds.targets = transform(ds.raw_targets, scaler)
    train, train_mask = traverse(model, ds, ds.train, args.arm, store)
    val, val_mask = traverse(model, ds, ds.validation, args.arm, store)
    train, val = train.to(DEVICE), val.to(DEVICE)
    target = torch.tensor(ds.targets[ds.train], device=DEVICE, dtype=torch.float32)
    seed_all()
    rng = torch.Generator().manual_seed(CONFIG['seed'])
    head = model.backbone.head
    optimizer = torch.optim.AdamW(head.parameters(), lr=CONFIG['lr'], weight_decay=CONFIG['weight_decay'],
                                  betas=tuple(CONFIG['betas']), eps=CONFIG['eps'])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=CONFIG['lr_min'])
    best, best_head, best_prediction = None, None, None
    steps = math.ceil(len(train) / BATCH)
    torch_write(args.out / 'rng_start.pt', dict(global_rng=rng_state(), loader_generator=rng.get_state()))
    with (args.out / 'history.jsonl').open('x') as history:
        for epoch in range(EPOCHS + 1):
            loss_sum = 0.
            epoch_lr = optimizer.param_groups[0]['lr']
            if epoch:
                model.train()
                order = torch.randperm(len(train), generator=rng)
                for ids in order.split(BATCH):
                    ids = ids.to(DEVICE)
                    optimizer.zero_grad(set_to_none=True)
                    prediction = model.readout(train[ids])
                    loss = F.mse_loss(prediction, target[ids])
                    if not torch.isfinite(loss):
                        raise FloatingPointError('nonfinite training loss')
                    loss.backward()
                    if any(p.grad is None or not torch.isfinite(p.grad).all() for p in head.parameters()):
                        raise FloatingPointError('invalid head gradients')
                    prog['attempted_updates'] += 1
                    optimizer.step()
                    prog['completed_updates'] += 1
                    loss_sum += loss.item() * len(ids)
                schedule.step()
            model.eval()
            with torch.no_grad():
                # Preserve the formal prediction batch shape in epoch-zero/BEST selection.
                pred_std = torch.cat([model.readout(part) for part in val.split(BATCH)])
            pred, score = submit_predictions(ds.raw_targets, ds.validation, pred_std, scaler)
            if best is None or score['rmse'] < best['rmse']:
                best = dict(**score, epoch=epoch, step=prog['completed_updates'])
                best_head = cpu_state(head)
                best_prediction = pred.copy()
            record = dict(epoch=epoch, step=prog['completed_updates'], lr=epoch_lr,
                          next_lr=optimizer.param_groups[0]['lr'], validation=score,
                          train_loss=loss_sum / len(train) if epoch else None, best_epoch=best['epoch'])
            history.write(json.dumps(record, allow_nan=False) + '\n')
            history.flush()
            prog['completed_epoch'] = epoch
            write(args.out / 'progress.json', prog)
    if prog['completed_updates'] != EPOCHS * steps:
        raise RuntimeError('incomplete head training')
    state = cpu_state(model.backbone)
    if not all(torch.isfinite(v).all() for v in state.values() if v.is_floating_point()):
        raise FloatingPointError('nonfinite checkpoint')
    common = dict(schema=SCHEMA, plan=PLAN, config=CONFIG, task=args.task, fold=args.fold,
                  arm=args.arm, seed=42, scaler=scaler, source_checkpoint=parent['path'])
    torch_write(args.out / 'final.pt', dict(**common, kind='final', epoch=EPOCHS, step=steps * EPOCHS,
                                            state_dict=state))
    state.update({'head.' + k: v for k, v in best_head.items()})
    torch_write(args.out / 'best.pt', dict(**common, kind='best', epoch=best['epoch'], step=best['step'],
                                           state_dict=state))
    torch_write(args.out / 'rng_final.pt', dict(global_rng=rng_state(), loader_generator=rng.get_state()))
    val_positions = ds.validation
    np.savez(args.out / 'validation_best.npz', indices=np.asarray(ds.indices)[val_positions],
             keys=ds.keys[val_positions], smiles=np.asarray(ds.smiles)[val_positions],
             availability=val_mask, y_true=ds.raw_targets[val_positions], y_pred=best_prediction)
    return dict(arm=args.arm, task=args.task, fold=args.fold, seed=42, epoch=best['epoch'],
                final_epoch=EPOCHS, updates=prog['completed_updates'], best_step=best['step'],
                scaler=scaler, source_checkpoint=parent['path'], checkpoint=str(args.out / 'best.pt'),
                validation_rmse=best['rmse'], train_rows=len(train), validation_rows=len(val),
                train_3d_rows=int(train_mask[:, 1].sum()), validation_3d_rows=int(val_mask[:, 1].sum()))


def frozen_unit(args, parent, started):
    frozen = json.loads(args.frozen.read_text())
    if frozen['plan'] != PLAN or frozen['frozen_unix'] > started or len(frozen['units']) != 210:
        raise ValueError('incomplete or late freeze')
    unit = frozen['units'][f'{args.arm}/{args.task}/{args.fold}']
    if ((unit['arm'], unit['task'], unit['fold']) != (args.arm, args.task, args.fold)
            or unit['scaler'] != parent['scaler'] or unit['source_checkpoint'] != parent['path']
            or unit['file'] != checkpoint_identity(unit['path'])
            or unit['indices'] != parent['test_indices'] or unit['keys'] != parent['test_keys']):
        raise ValueError('frozen single-model/row manifest drift')
    return unit


def test(args, ds, store, unit, prog):
    if ds.indices != unit['indices'] or ds.keys.tolist() != unit['keys']:
        raise ValueError('formal rows differ from freeze')
    pack = torch.load(unit['path'], map_location='cpu', mmap=True, weights_only=False)
    expected = dict(schema=SCHEMA, plan=PLAN, config=CONFIG, arm=args.arm, task=args.task, fold=args.fold,
                    scaler=unit['scaler'], source_checkpoint=unit['source_checkpoint'], epoch=unit['epoch'],
                    seed=42, step=unit['best_step'], kind='best')
    if any(pack[k] != v for k, v in expected.items()):
        raise ValueError('frozen checkpoint schema or metadata mismatch')
    backbone = mid.ft_model('MID50')
    mid.native.strict_module_state(backbone, pack['state_dict'])
    backbone.stage = 'joint'
    model = CellRegressor(backbone.to(DEVICE), args.arm)
    def advance(field, n):
        prog[field] += n
        write(args.out / 'progress.json', prog)

    values, available = traverse(model, ds, ds.validation, args.arm, store, predictions=True, progress=advance)
    pred, score = submit_predictions(ds.raw_targets, ds.validation, values, unit['scaler'])
    np.savez(args.out / 'predictions.npz', indices=np.asarray(ds.indices), keys=ds.keys,
             smiles=np.asarray(ds.smiles), y_true=ds.raw_targets, y_pred=pred, availability=available)
    return dict(arm=args.arm, task=args.task, fold=args.fold, seed=42, metrics=score,
                rows=len(values), epoch=unit['epoch'], checkpoint=unit['path'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['fit', 'test'])
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--task', choices=TASKS, required=True)
    parser.add_argument('--fold', type=int, choices=range(5), required=True)
    parser.add_argument('--geometry', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--frozen', type=Path)
    args = parser.parse_args()
    if (args.frozen is not None) != (args.phase == 'test'):
        parser.error('--frozen is required exactly for test')
    started = time.time()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    prog = dict(phase=args.phase, attempted_updates=0, completed_updates=0, completed_epoch=-1,
                attempted_rows=0, completed_rows=0)
    write(args.out / 'progress.json', prog)
    try:
        policy = modal.initialize()
        seed_all()
        torch.cuda.reset_peak_memory_stats()
        key = f'MID50/{args.task}/{args.fold}'
        parent = modal._parent_units()[key]
        unit = frozen_unit(args, parent, started) if args.phase == 'test' else None
        split = split_for(args.task, args.fold)
        write(args.out / 'config.json', dict(plan=PLAN, recipe=CONFIG, arm=args.arm,
              task=args.task, fold=args.fold, policy=policy, dependencies=versions(), source_checkpoint=parent['path'],
              geometry=str(args.geometry.resolve()), phase=args.phase, started_unix=started))
        store = None if args.arm == 'TRIMER' else CellStore(args.geometry)
        ds = dataset(args.task, args.fold, unit is not None)
        try:
            if unit is None:
                for name, positions in [('train', ds.train), ('validation', ds.validation)]:
                    if [ds.indices[j] for j in positions] != split[name + '_indices']:
                        raise ValueError('training split order mismatch')
                info = fit(args, ds, store, parent, prog)
            else:
                info = test(args, ds, store, unit, prog)
        finally:
            ds.close()
        torch.cuda.synchronize()
        info.update(started_unix=started, ended_unix=time.time(), gpu_peak_bytes=torch.cuda.max_memory_reserved())
        write(args.out / 'metrics.json', info)
    finally:
        prog['closed'] = True
        write(args.out / 'progress.json', prog)


if __name__ == '__main__':
    main()
