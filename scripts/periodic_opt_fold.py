"""Fit or formally evaluate a single matched periodic-adapter model for one task/fold."""

import argparse
from contextlib import contextmanager
import fcntl
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from scripts import base_modal_features as modal
from scripts.periodic_opt_device import initialize
from scripts.base_physhead_eval import seed_all, split_for
from scripts.periodic_cell_fold import (BATCH, EPOCHS, DEVICE, cpu_state, dataset, torch_write,
                                        write, CONFIG as ORIGINAL_RECIPE)
from scripts.periodic_cell_report import TASKS, checkpoint_identity
from scripts.periodic_opt_model import ARMS, WIDTHS, HIDDEN, FoldInputs, PeriodicRegressor
from src.dataset import ua3d_base_scratch3_r1 as data
from src.modules import ua3d_base_ptmid_r1 as mid
from src.modules.ua3d_stability import rng_state, versions
from src.training.ua2d_a020_fp_fusion import scaler_validate, transform
from src.training.ua2d_p10k_nofp_align import metrics

PLAN = 'UA3D-PERIODIC-OPT-20261123-01'
SCHEMA = 'ua3d-periodic-adapter-single-r1'
ROOT = modal.ROOT / 'results/ua3d_periodic_opt_20261123/r1'
CONFIG = dict(ORIGINAL_RECIPE, active='head_and_two_atom_adapters', version=SCHEMA,
              local_input_dims=list(WIDTHS), local_hidden=HIDDEN, pooling='mean_RU_atoms',
              last_layer_init='zeros', attachment='add_to_native_before_gate', descriptor_map=ARMS)


@contextmanager
def cache_lock(path):
    with path.open('a+b') as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        yield


def native_split(ds, role, positions, backbone, parent, frozen_unix=None):
    """Only z is reused across arms. No predictions or target values are persisted in this cache."""
    if role not in ('test', 'train', 'validation') or (role == 'test') != (frozen_unix is not None):
        raise ValueError('invalid native cache access phase')
    task, fold = parent['config']['task'], parent['config']['fold']
    directory = ROOT / 'native' / task / f'fold{fold}'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'{role}.npz'
    rows = np.asarray(ds.indices, dtype=np.int64)[positions]
    keys = ds.keys[positions]
    smiles = np.asarray(ds.smiles)[positions]
    available = np.asarray([[True, ds.cache.mapping[task][int(row)]['available'], True] for row in rows],
                           dtype=bool)
    identity = dict(schema=SCHEMA, plan=PLAN, role=role, fold=fold, task=task, frozen_unix=frozen_unix,
                    source_checkpoint=parent['path'], source_epoch=parent['epoch'],
                    source_file=checkpoint_identity(parent['path']))
    with cache_lock(path.with_suffix('.lock')):
        if not path.exists():
            started_unix = time.time()
            blocks = []
            offset = 0
            backbone.eval()
            with torch.no_grad():
                for batch in data.loader(ds, positions):
                    n = len(batch.identity)
                    if batch.identity != smiles[offset:offset+n].tolist() or not np.array_equal(
                            batch.availability.numpy(), available[offset:offset+n]):
                        raise ValueError('native cache batch identity drift')
                    z, _, _ = backbone.encode_modalities(batch.to(DEVICE))
                    blocks.append(torch.stack(z, dim=1).cpu().numpy())
                    offset += n
                    ds.cache.memory.clear()
            if offset != len(positions):
                raise ValueError('incomplete frozen native encoding')
            z = np.concatenate(blocks)
            if (z.dtype != np.float32 or z.shape != (len(rows), 3, 256) or not np.isfinite(z).all()
                    or np.any(z[~available])):
                raise ValueError('invalid fresh native features')
            # Unique temporary permits an engineering retry after a killed writer.
            temp = path.with_suffix(f'.{os.getpid()}.tmp')
            with temp.open('xb') as fh:
                np.savez(fh, z=z, availability=available, keys=keys, indices=rows,
                         smiles=smiles, metadata=json.dumps(identity),
                         started_unix=started_unix, ended_unix=time.time())
            os.replace(temp, path)
        else:
            with np.load(path, allow_pickle=False) as pack:
                created, ended = float(pack['started_unix']), float(pack['ended_unix'])
                if (not 0 < created <= ended <= time.time() or (frozen_unix is not None and created < frozen_unix)
                        or json.loads(pack['metadata'].item()) != identity or not np.array_equal(pack['indices'], rows)
                        or not np.array_equal(pack['keys'], keys) or not np.array_equal(pack['smiles'], smiles)
                        or not np.array_equal(pack['availability'], available)):
                    raise ValueError('cached native identity drift')
                z = pack['z']
            if (z.dtype != np.float32 or z.shape != (len(rows), 3, 256) or not np.isfinite(z).all()
                    or np.any(z[~available])):
                raise ValueError('invalid saved native features')
    return dict(z=z, availability=available, keys=keys, indices=rows, smiles=smiles, raw_y=ds.raw_targets[positions])


def trainables(model):
    return torch.nn.ModuleDict(dict(head=model.backbone.head, adapters=model.adapters))


@torch.no_grad()
def evaluate(model, features, scaler, progress=None):
    model.eval()
    values = []
    for offset in range(0, len(features), BATCH):
        ids = np.arange(offset, min(offset+BATCH, len(features)))
        batch = features.batch(ids)
        if progress:
            progress('attempted_rows', len(ids))
        values.append(model(*batch).cpu().numpy())
        if progress:
            progress('completed_rows', len(ids))
    raw = transform(np.concatenate(values), scaler, inverse=True)
    return raw, metrics(features.native['raw_y'], raw)


def fit(args, ds, store, parent, model, progress):
    scaler = scaler_validate(ds.raw_targets, ds.train, parent['scaler'])
    def inputs(role, positions):
        raw = native_split(ds, role, positions, model.backbone, parent)
        return FoldInputs(raw, store, args.arm, DEVICE)

    train = inputs('train', ds.train)
    val = inputs('validation', ds.validation)
    y = torch.from_numpy(transform(train.native['raw_y'], scaler)).to(device=DEVICE, dtype=torch.float32)
    active = trainables(model)
    optimizer = torch.optim.AdamW(active.parameters(), lr=CONFIG['lr'], weight_decay=CONFIG['weight_decay'],
                                  betas=tuple(CONFIG['betas']), eps=CONFIG['eps'])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=CONFIG['lr_min'])
    seed_all()
    rng = torch.Generator().manual_seed(CONFIG['seed'])
    torch_write(args.out / 'rng_start.pt', dict(global_rng=rng_state(), loader_generator=rng.get_state()))
    best, best_state, best_pred = None, None, None
    steps = math.ceil(len(train) / BATCH)
    with (args.out / 'history.jsonl').open('x') as history:
        for epoch in range(EPOCHS + 1):
            epoch_lr = optimizer.param_groups[0]['lr']
            total_loss = 0.
            if epoch:
                model.train()
                for ids in torch.randperm(len(train), generator=rng).split(BATCH):
                    batch = train.batch(ids.numpy())
                    optimizer.zero_grad(set_to_none=True)
                    pred = model(*batch)
                    loss = F.mse_loss(pred, y[ids.to(DEVICE)])
                    if not torch.isfinite(loss):
                        raise FloatingPointError('nonfinite periodic-adapter training loss')
                    loss.backward()
                    if any(p.grad is None or not torch.isfinite(p.grad).all() for p in active.parameters()):
                        raise FloatingPointError('missing or nonfinite periodic-adapter gradient')
                    progress['attempted_updates'] += 1
                    optimizer.step()
                    progress['completed_updates'] += 1
                    total_loss += loss.item() * len(ids)
                schedule.step()
            pred, score = evaluate(model, val, scaler)
            if best is None or score['rmse'] < best['rmse']:
                best = dict(**score, epoch=epoch, step=progress['completed_updates'])
                best_pred, best_state = pred.copy(), cpu_state(active)
            epoch_info = dict(epoch=epoch, step=progress['completed_updates'], lr=epoch_lr,
                              next_lr=optimizer.param_groups[0]['lr'], validation=score, best_epoch=best['epoch'],
                              train_loss=total_loss / len(train) if epoch else None)
            history.write(json.dumps(epoch_info, allow_nan=False) + '\n')
            history.flush()
            progress['completed_epoch'] = epoch
            write(args.out / 'progress.json', progress)
    if progress['completed_updates'] != EPOCHS * steps:
        raise ValueError('incomplete periodic-adapter training')
    common = dict(plan=PLAN, schema=SCHEMA, config=CONFIG, arm=args.arm, task=args.task, fold=args.fold,
                  scaler=scaler, seed=CONFIG['seed'], source_checkpoint=parent['path'],
                  source_file=checkpoint_identity(parent['path']))
    torch_write(args.out / 'best.pt', dict(**common, kind='best', epoch=best['epoch'], step=best['step'],
                                           state_dict=best_state))
    final_state = cpu_state(active)
    if any(not torch.isfinite(v).all() for v in final_state.values()):
        raise FloatingPointError('nonfinite final periodic-adapter checkpoint')
    torch_write(args.out / 'final.pt', dict(**common, kind='final', epoch=EPOCHS, step=EPOCHS * steps,
                                            state_dict=final_state))
    np.savez(args.out / 'validation_best.npz', **val.predictions(best_pred))
    torch_write(args.out / 'rng_final.pt', dict(global_rng=rng_state(), loader_generator=rng.get_state()))
    return dict(arm=args.arm, task=args.task, fold=args.fold, epoch=best['epoch'], best_step=best['step'],
                seed=CONFIG['seed'], updates=progress['completed_updates'], final_epoch=EPOCHS, scaler=scaler,
                source_checkpoint=parent['path'], checkpoint=str(args.out / 'best.pt'), validation_rmse=best['rmse'],
                train_rows=len(train), validation_rows=len(val), train_3d_rows=int(train.native['availability'][:, 1].sum()),
                validation_3d_rows=int(val.native['availability'][:, 1].sum()))


def selected(args, parent, started):
    frozen = json.loads(args.frozen.read_text())
    if frozen['plan'] != PLAN or frozen['frozen_unix'] > started or len(frozen['units']) != 245:
        raise ValueError('incomplete or late TEST freeze')
    unit = frozen['units'][f'{args.arm}/{args.task}/{args.fold}']
    if ((unit['arm'], unit['task'], unit['fold']) != (args.arm, args.task, args.fold)
            or unit['scaler'] != parent['scaler'] or unit['source_checkpoint'] != parent['path']
            or unit['file'] != checkpoint_identity(unit['path'])
            or unit['indices'] != parent['test_indices'] or unit['keys'] != parent['test_keys']):
        raise ValueError('frozen adapters or TEST row identity mismatch')
    return frozen['frozen_unix'], unit


def test(args, ds, store, parent, model, progress, frozen_unix, unit):
    if ds.indices != unit['indices'] or ds.keys.tolist() != unit['keys']:
        raise ValueError('formal rows differ from freeze')
    pack = torch.load(unit['path'], map_location='cpu', mmap=True, weights_only=False)
    expected = dict(plan=PLAN, schema=SCHEMA, config=CONFIG, arm=args.arm, task=args.task, fold=args.fold,
                    scaler=unit['scaler'], seed=CONFIG['seed'], source_checkpoint=parent['path'],
                    source_file=checkpoint_identity(parent['path']), epoch=unit['epoch'], step=unit['best_step'], kind='best')
    if any(pack[k] != v for k, v in expected.items()):
        raise ValueError('frozen checkpoint metadata drift')
    mid.native.strict_module_state(trainables(model), pack['state_dict'])
    raw = native_split(ds, 'test', ds.validation, model.backbone, parent, frozen_unix=frozen_unix)
    inputs = FoldInputs(raw, store, args.arm, DEVICE)

    def count(field, n):
        progress[field] += n
        write(args.out / 'progress.json', progress)

    pred, score = evaluate(model, inputs, unit['scaler'], progress=count)
    np.savez(args.out / 'predictions.npz', **inputs.predictions(pred))
    return dict(arm=args.arm, task=args.task, fold=args.fold, seed=CONFIG['seed'], metrics=score,
                rows=len(inputs), epoch=unit['epoch'], checkpoint=unit['path'])


def main():
    from scripts.prepare_periodic_opt import FeatureStore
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
    progress = dict(phase=args.phase, attempted_updates=0, completed_updates=0, completed_epoch=-1,
                    attempted_rows=0, completed_rows=0)
    write(args.out / 'progress.json', progress)
    try:
        policy = initialize()
        seed_all()
        torch.cuda.reset_peak_memory_stats()
        parent = modal._parent_units()[f'MID50/{args.task}/{args.fold}']
        selection = selected(args, parent, started) if args.phase == 'test' else None
        split = split_for(args.task, args.fold)
        write(args.out / 'config.json', dict(plan=PLAN, recipe=CONFIG, arm=args.arm, task=args.task, fold=args.fold,
              phase=args.phase, policy=policy, dependencies=versions(), source_checkpoint=parent['path'],
              geometry=str(args.geometry.resolve()), started_unix=started))
        store = FeatureStore(args.geometry)
        backbone = modal._load_mid50(args.task, args.fold, parent)
        # Adapter initializations use the same seed in each arm, independent of parent construction.
        seed_all()
        model = PeriodicRegressor(backbone, args.arm).to(DEVICE)
        ds = dataset(args.task, args.fold, selection is not None)
        try:
            if selection is None:
                for name, positions in [('train', ds.train), ('validation', ds.validation)]:
                    if [ds.indices[i] for i in positions] != split[name + '_indices']:
                        raise ValueError('native train/validation split order mismatch')
                result = fit(args, ds, store, parent, model, progress)
            else:
                result = test(args, ds, store, parent, model, progress, *selection)
        finally:
            ds.close()
        torch.cuda.synchronize()
        result.update(started_unix=started, ended_unix=time.time(), gpu_peak_bytes=torch.cuda.max_memory_reserved())
        write(args.out / 'metrics.json', result)
    finally:
        progress['closed'] = True
        write(args.out / 'progress.json', progress)


if __name__ == '__main__':
    main()
