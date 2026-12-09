"""One deterministic fine-tuning, control-gap, or frozen TEST worker."""
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

from scripts.base_optimization_r1_protocol import (
    CACHE, CFG, DOWN, LOG, MUTABLE, NATIVE, OUT, PLAN, SCHEMA, SHARED, SPLITS,
    config, fold_key, folder, phasespec, read, sha, write,
)
from scripts.periodic_opt_device import PHYSICAL, UUID, UUIDS, initialize
from src.dataset.ua3d_base_scratch3_r1 import Data
from src.dataset.ua3m_paperfuse import collate
from src.modules import ua3d_base_opt_r6 as r6
from src.training.glt_dual_runtime import require_tmux, restore_rng, rng_state, save_checkpoint
from src.training.ua2d_a020_fp_fusion import scaler_validate, transform
from src.training.ua3d_base_scratch3_r1 import evaluate
from src.training.ua3m_paperfuse import save_predictions, seed_all


class MatchedBase(r6.BaseOptFuse):
    """Use the archived BASE-795-FT freeze modes with the original model."""
    def __init__(self, fit):
        super().__init__(False, ft={**r6.DEFAULT_FT, 'phead': fit['head_dropout'],
                                  'pfp': fit['fp_dropout'], 'align': fit['align'],
                                  'entropy': fit['gate_entropy']})

    def train(self, mode=True):
        super().train(mode)
        self.encoder3d.eval()
        self.norm3.eval()
        self.fp_encoder.eval()
        return self


def load_parent(model, cfg):
    parent = cfg['parent']
    if sha(parent['path']) != parent['sha256']:
        raise ValueError('fixed parent checkpoint SHA mismatch')
    pack = torch.load(parent['path'], map_location='cpu', mmap=True, weights_only=False)
    if (pack['schema'], pack['estimator'], pack['epoch'], pack['config'], pack['scaler']) != (
            'ua3d-base-retrain-ft-r1', 'BEST', parent['epoch'], parent['config'], parent['scaler']):
        raise ValueError('fixed parent checkpoint identity')
    r6.strict_module_state(model, pack['state_dict'])
    return pack['scaler']


def loader(ds, indices, fit, *, seed=None):
    return torch.utils.data.DataLoader(
        torch.utils.data.Subset(ds, indices), batch_size=fit['batch'], shuffle=seed is not None,
        num_workers=0, drop_last=False, collate_fn=collate,
        generator=torch.Generator().manual_seed(seed) if seed is not None else None)


def optimizer_ft(model, stage, fit, *, extra_shared=()):
    model.stage = stage
    shared_lr = fit['head_lr'] if stage == 'head' else fit['regression_lr']
    shared = SHARED + extra_shared
    for key, tensor in model.named_parameters():
        tensor.requires_grad_(key.startswith(shared) or (stage == 'joint' and key.startswith(NATIVE)))
    groups = []
    if stage == 'joint':
        groups.append(('native_2d', NATIVE, fit['native_lr']))
    if stage == 'head' or fit['projection_lr'] == fit['gate_lr'] == shared_lr:
        groups.append(('modal_fusion_head', shared, shared_lr))
    else:
        groups.extend([
            ('projection', ('A2.', 'A3.'), fit['projection_lr']),
            ('alignment_projection', ('Q2.', 'Q3.'), shared_lr),
            ('gate', ('fusion.',), fit['gate_lr']),
            ('regression_head', ('head.',), shared_lr),
        ])
    groups = [dict(name=name, lr=lr, params=[p for key, p in model.named_parameters()
               if p.requires_grad and key.startswith(prefix)]) for name, prefix, lr in groups]
    ids = [id(p) for group in groups for p in group['params']]
    if len(ids) != len(set(ids)) or set(ids) != {id(p) for p in model.parameters() if p.requires_grad}:
        raise ValueError('optimizer parameter coverage mismatch')
    opt = torch.optim.AdamW(groups, weight_decay=fit['weight_decay'])
    return opt, [dict(name=g['name'], lr=g['lr'], parameters=sum(p.numel() for p in g['params']))
                 for g in groups]


def scheduler_for(stage, optimizer, fit):
    if stage == 'head':
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, fit['head_epochs'], eta_min=3e-5)
    return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, 10, T_mult=1, eta_min=1e-6)


def mutable_state(model):
    return {k: v for k, v in model.state_dict().items() if k.startswith(MUTABLE)}


def apply_mutable(model, tensors):
    state = model.state_dict()
    if set(tensors) != {key for key in state if key.startswith(MUTABLE)}:
        raise ValueError('incomplete mutable checkpoint')
    state.update(tensors)
    r6.strict_module_state(model, state)


def pack_read(path):
    return torch.load(path, map_location='cpu', mmap=True, weights_only=False)


def save_best(dest, entry, model, ds, truth, prediction):
    save_checkpoint(dest/'best.pt', {**entry, 'mutable_state': mutable_state(model)})
    save_predictions(dest/'validation_best.npz', ds, truth, prediction, epoch=entry['epoch'])
    write(dest/'best.json', entry)


def copy_best(source, dest, cfg):
    pack = pack_read(source/'best.pt')
    entry = {**read(source/'best.json'), 'config': cfg}
    save_checkpoint(dest/'best.pt', {**entry, 'mutable_state': pack['mutable_state']})
    shutil.copyfile(source/'validation_best.npz', dest/'validation_best.npz')
    write(dest/'best.json', entry)
    return entry


def save_train_predictions(destination, ds, truth, pred):
    rows = [ds.indices[i] for i in ds.train]
    np.savez(destination/'train_best.npz', y_true=truth, y_pred=pred,
             indices=np.asarray(rows), sample_keys=ds.keys[ds.train])


def evaluate_train(best, ds, model, scaler, fit, state, *, save_train=False):
    pack = pack_read(best/'best.pt')
    apply_mutable(model, pack['mutable_state'])
    truth, pred, stats = evaluate(model, ds, loader(ds, ds.train, fit), scaler, state, 'train_eval')
    write(best/'train_at_best.json', stats)
    if save_train:
        save_train_predictions(best, ds, truth, pred)


def fit_fold(cfg, ds, dest, state, continuation, *, save_train=False):
    fit = cfg['spec']['fit']
    seed_all(cfg['seed'])
    model = MatchedBase(fit)
    scaler = load_parent(model, cfg)
    scaler_validate(ds.raw_targets, ds.train, scaler)
    ds.targets = transform(ds.raw_targets, scaler)
    model.to('cuda:0')
    train = loader(ds, ds.train, fit, seed=cfg['seed'])
    val = loader(ds, ds.validation, fit)
    seed_all(cfg['seed'])
    inherited_epochs = 0
    best_rmse = math.inf
    inherited_history = ''
    continuation_pack = None
    if continuation:
        source = Path(continuation['path'])
        checkpoint = source/'resume70.pt'
        if sha(checkpoint) != continuation['sha256']:
            raise ValueError('epoch prefix state changed')
        continuation_pack = pack_read(checkpoint)
        if (continuation_pack['epochs'], continuation_pack['config']['parent'],
                continuation_pack['config']['seed']) != (70, cfg['parent'], cfg['seed']):
            raise ValueError('epoch prefix parent or seed mismatch')
        origin = continuation_pack['config']['spec']['fit'].copy()
        origin['epochs'] = fit['epochs']
        if origin != fit:
            raise ValueError('epoch continuation changes the prefix recipe')
        apply_mutable(model, continuation_pack['mutable_state'])
        inherited_epochs = 70
        best = copy_best(source, dest, cfg)
        best_rmse = best['validation']['rmse']
        inherited_history = (source/'history.jsonl').read_text()
        state['epochs'] = 70
    state['inherited_epochs'] = inherited_epochs
    with (dest/'history.jsonl').open('x', buffering=1) as journal:
        journal.write(inherited_history)
        stages = (('head', fit['head_epochs']), ('joint', fit['epochs']-fit['head_epochs']))
        for stage, stage_epochs in stages:
            if inherited_epochs and stage == 'head':
                continue
            state['stage'] = stage
            optimizer, groups = optimizer_ft(model, stage, fit)
            scheduler = scheduler_for(stage, optimizer, fit)
            start = 1
            if continuation_pack is not None:
                optimizer.load_state_dict(continuation_pack['optimizer'])
                scheduler.load_state_dict(continuation_pack['scheduler'])
                restore_rng(continuation_pack['rng'])
                train.generator.set_state(continuation_pack['generator'])
                start = 70-fit['head_epochs']+1
                continuation_pack = None
            for stage_epoch in range(start, stage_epochs+1):
                model.train()
                rates = [g['lr'] for g in optimizer.param_groups]
                losses = []
                for batch in train:
                    state['attempted_updates'] += 1
                    state['train_rows'] += len(batch.y)
                    write(dest/'consumption.json', state)
                    optimizer.zero_grad(set_to_none=True)
                    loss, _ = model.training_loss(batch.to('cuda:0'))
                    if not torch.isfinite(loss):
                        raise FloatingPointError('nonfinite BASE FT loss')
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), fit['gradient_clip'], error_if_nonfinite=True)
                    optimizer.step()
                    state['completed_updates'] += 1
                    losses.append(float(loss.detach()))
                scheduler.step()
                truth, pred, scores = evaluate(model, ds, val, scaler, state, 'validation')
                state['epochs'] += 1
                epoch = state['epochs']
                if not all(math.isfinite(v) for v in scores.values()):
                    raise FloatingPointError('nonfinite validation metric')
                if scores['rmse'] < best_rmse:
                    best_rmse = scores['rmse']
                    save_best(dest, dict(schema=SCHEMA, config=cfg, scaler=scaler, epoch=epoch, stage=stage,
                                        validation=scores, estimator='BEST'), model, ds, truth, pred)
                journal.write(json.dumps(dict(epoch=epoch, stage=stage, stage_epoch=stage_epoch,
                    learning_rates=rates, optimizer_groups=groups, mean_train_loss=float(np.mean(losses)),
                    validation=scores), allow_nan=False)+'\n')
                write(dest/'consumption.json', state)
                if epoch == 70 and fit['epochs'] == 70 and cfg['spec']['id'] in ('R0','R1','R2','R3','R4','R5','B16','B32'):
                    save_checkpoint(dest/'resume70.pt', dict(config=cfg, epochs=70,
                        mutable_state=mutable_state(model), optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(), rng=rng_state(), generator=train.generator.get_state()))
                if cfg['spec']['id'] == 'E110' and epoch == 90:
                    prefix = dest/'prefix90'
                    prefix.mkdir(exist_ok=False)
                    copy_best(dest, prefix, {**cfg, 'spec':phasespec('E90', cfg['spec'], epochs=90)})
    actual_epochs = fit['epochs']-inherited_epochs
    if (state['attempted_updates'], state['completed_updates'], state['train_rows'], state['validation_rows']) != (
            actual_epochs*len(train), actual_epochs*len(train), actual_epochs*len(ds.train), actual_epochs*len(ds.validation)):
        raise ValueError('incomplete FT or incorrect prefix budget')
    evaluate_train(dest, ds, model, scaler, fit, state, save_train=save_train)
    if cfg['spec']['id'] == 'E110':
        evaluate_train(dest/'prefix90', ds, model, scaler, fit, state)


def load_elected(model, cfg, unit):
    if sha(unit['best']) != unit['sha256']:
        raise ValueError('elected checkpoint SHA mismatch')
    pack = pack_read(unit['best'])
    if pack['config'] != unit['checkpoint_config'] or pack['epoch'] != unit['epoch'] or pack['estimator'] != 'BEST':
        raise ValueError('elected checkpoint identity mismatch')
    if pack['scaler'] != cfg['parent']['scaler']:
        raise ValueError('elected scaler mismatch')
    if unit['reused']:
        r6.strict_module_state(model, pack['state_dict'])
    else:
        load_parent(model, cfg)
        apply_mutable(model, pack['mutable_state'])
    return pack['scaler']


def run(phase, name, task, fold, *, out=OUT, configure=config, save_train=False, devices=(2,)):
    require_tmux()
    if PHYSICAL not in devices or UUID != UUIDS[str(PHYSICAL)]:
        raise ValueError('worker GPU is outside the registered physical device map')
    manifest = read(out/'dispatch.json')
    selected = manifest[phase][name]
    spec = selected['task_specs'][task] if 'task_specs' in selected else selected['spec']
    cfg = configure(spec, task, fold)
    unit_id = fold_key(task, fold)
    destination = out/phase/name/task/f'fold{fold}'
    destination.mkdir(parents=True, exist_ok=False)
    write(destination/'config.json', cfg)
    state = dict(status='RUNNING', start_time=time.time(), pid=os.getpid(), physical_gpu=PHYSICAL,
        gpu_uuid=UUID, epochs=0, attempted_updates=0, completed_updates=0, train_rows=0,
        validation_rows=0, test_rows=0, train_eval_rows=0)
    write(destination/'consumption.json', state)
    ds = None
    try:
        state['device'] = initialize()
        ds = Data(task, fold, phase == 'test', DOWN, SPLITS, CACHE)
        if phase == 'fit':
            if (out/'frozen.json').exists():
                raise ValueError('FT after formal freeze')
            fit_fold(cfg, ds, destination, state, selected.get('continuations', {}).get(unit_id),
                     save_train=save_train)
        else:
            unit = selected['units'][unit_id]
            if phase == 'test':
                frozen = read(out/'frozen.json')
                if (frozen['time'] >= state['start_time'] or frozen['units'][name][unit_id] != unit
                        or (ds.indices, ds.keys.tolist(), ds.smiles) != (unit['indices'], unit['keys'], unit['smiles'])):
                    raise ValueError('TEST checkpoint or row identity outside freeze')
            seed_all(cfg['seed'])
            model = MatchedBase(cfg['spec']['fit'])
            scaler = load_elected(model, cfg, unit)
            ds.targets = transform(ds.raw_targets, scaler)
            ids = ds.validation if phase == 'test' else ds.train
            kind = 'test' if phase == 'test' else 'train_eval'
            truth, pred, score = evaluate(model.to('cuda:0'), ds, loader(ds, ids, cfg['spec']['fit']),
                                          scaler, state, kind)
            if phase == 'test':
                save_predictions(destination/'predictions.npz', ds, truth, pred, smiles=np.asarray(ds.smiles),
                                 epoch=unit['epoch'], best_sha256=unit['sha256'])
            elif save_train:
                save_train_predictions(destination, ds, truth, pred)
            write(destination/'metrics.json', score)
        state['status'] = 'COMPLETE'
    except BaseException:
        state['status'] = 'FAILED'
        raise
    finally:
        if ds is not None:
            ds.close()
        state.update(end_time=time.time(), peak_cuda_bytes=torch.cuda.max_memory_allocated())
        write(destination/'consumption.json', state)


if __name__ == '__main__':
    phase, name, task, fold = sys.argv[1:]
    run(phase, name, task, int(fold))
