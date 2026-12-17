"""Execute one trimer-only BASE fold or its frozen TEST on physical GPU 2."""

import argparse
import json
import math
import os
from pathlib import Path
import time
import traceback

import numpy as np
from sklearn.preprocessing import StandardScaler
import torch

from scripts.chainwindow_trimer_fit_data import SLOTS, TrimerFold, loader
from scripts.chainwindow_trimer_fit_registry import (
    EPOCHS, FORMAL_SHA, GPU, GPU_UUID, MATERIALIZED, OUT, PARENT, PARENT_SHA, PLAN, RUN, SCHEMA, STAGES,
    name, read, sha, write,
)
from scripts import ph_stability_worker as original
from src.modules import ua3d_base_opt_r6 as r6
from src.modules import ph_stability as models
from src.training.glt_dual_runtime import require_tmux, save_checkpoint
from src.training.ua2d_a020_fp_fusion import scaler_validate, transform
from src.training.ua2d_p10k_nofp_align import metrics
from src.training.ua3m_paperfuse import seed_all

DEVICE = 'cuda:0'


class TrimerAverage(r6.BaseOptFuse):
    def encode_3d(self, data, labels=None):
        bonds, pooled, valid = super().encode_3d(data, labels)
        if not any(hasattr(data, f'supplement_{slot}') for slot in SLOTS):
            return bonds, pooled, valid
        counts = pooled.new_ones((len(pooled), 1))
        if labels is not None or self.pretraining or not bool(valid.all()):
            raise ValueError('supplemental Trimer views require an available frozen FT anchor')
        for slot in SLOTS:
            view = getattr(data, f'supplement_{slot}', None)
            if view is None:
                continue
            rows = getattr(data, f'supplement_rows_{slot}')
            if view.bond_type.device != pooled.device or rows.device != pooled.device:
                raise ValueError('supplemental batch device differs from anchor')
            _, hidden, present = super().encode_3d(view)
            if not bool(present.all()) or hidden.shape != (len(rows), pooled.shape[1]):
                raise ValueError('supplemental batch validity or shape differs')
            pooled = pooled.index_copy(0, rows, pooled[rows] + hidden)
            counts.index_add_(0, rows, counts.new_ones((len(rows), 1)))
        # PaperFuse.encode_modalities applies norm3 then A3 to this single value per sample.
        return bonds, pooled / counts, valid


def model_for(unit, *, parent=None, formal=None):
    seed_all(unit['seed'])
    task, fold = unit['task'], unit['fold']
    if unit['arm'] == 'single':
        model = models.base_regressor(.5, task, fold, 42)
    elif unit['arm'] == 'up_to_three':
        model = TrimerAverage(False, ft=r6.DEFAULT_FT)
        model.head = models.property_head(.5, task, fold, 42)
    else:
        raise ValueError('unknown registered Trimer arm')
    if parent is not None:
        if (parent.get('schema'), parent.get('plan'), parent.get('arm'), parent.get('pt_seed'),
            parent.get('step'), parent.get('recipe'), parent.get('config'), parent.get('pt_config'),
            parent.get('stream', {}).get('counters')) != (
                original.SCHEMA, original.PLAN, 'A', 42, 10000, 'F_PD_N1_F0', r6.CONFIG,
                models.BASE_PT, [60000] * 3):
            raise ValueError('deployment parent differs from registered PH-STABILITY A/PT42')
        r6.ft_state(parent, model)
    if formal is not None:
        r6.strict_module_state(model, formal)
        model.stage = 'joint'
    return model


def verify_registered_inputs(registration):
    if sha(PARENT) != PARENT_SHA or registration['parent']['sha256'] != PARENT_SHA:
        raise ValueError('registered PT deployment SHA differs')
    return torch.load(PARENT, map_location='cpu', mmap=True, weights_only=True)


def evaluate(model, ds, scaler, ledger, kind, record):
    model.eval()
    predictions = []
    with torch.inference_mode():
        for batch in loader(ds, ds.validation):
            ledger[kind + '_rows'] += len(batch.identity)
            if kind == 'test':
                record()
            estimate = model(batch.to(DEVICE))
            if not torch.isfinite(estimate).all():
                raise FloatingPointError(f'nonfinite {kind} prediction')
            predictions.append(estimate.cpu().numpy())
    truth = ds.raw_targets[ds.validation]
    prediction = transform(np.concatenate(predictions).astype(np.float64), scaler, inverse=True)
    scores = metrics(truth, prediction)
    if not all(map(math.isfinite, scores.values())):
        raise FloatingPointError(f'nonfinite {kind} summary')
    return truth, prediction, scores


def fit(unit, output, identity, reg, ledger, record):
    model = model_for(unit, parent=verify_registered_inputs(reg)).to(DEVICE)
    ds = TrimerFold(unit)
    try:
        if (len(ds.train), len(ds.validation)) != tuple(unit['part_rows'][role] for role in ('train', 'validation')):
            raise ValueError('registered train/validation counts differ')
        scaler = StandardScaler().fit(ds.raw_targets[ds.train].reshape(-1, 1))
        scaler = dict(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(), fit='train', transform='standard')
        scaler_validate(ds.raw_targets, ds.train, scaler)
        if scaler != read(OUT / 'preflight.json')['fold_train_scalers'][f"{unit['task']}/fold{unit['fold']}"]:
            raise ValueError('worker scaler differs from the registered training-only CPU scaler')
        ds.targets = transform(ds.raw_targets, scaler)
        train = loader(ds, ds.train, shuffle=True, seed=unit['seed'])
        if EPOCHS * len(train) != unit['updates']:
            raise ValueError('registered optimizer consumption differs')
        seed_all(unit['seed'])
        best_score = math.inf
        with (output / 'history.jsonl').open('x', buffering=1) as history:
            for stage, count in STAGES:
                optimizer, groups = models.optimizer_for_ft(model, stage)
                scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10, eta_min=3e-5)
                             if stage == 'head' else torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                                 optimizer, T_0=10, T_mult=1, eta_min=1e-6))
                for _ in range(count):
                    model.train()
                    rates = scheduler.get_last_lr()
                    losses = []
                    for batch in train:
                        ledger['attempted_updates'] += 1
                        ledger['train_rows'] += len(batch.identity)
                        record()
                        optimizer.zero_grad(set_to_none=True)
                        loss, _ = model.training_loss(batch.to(DEVICE))
                        if not torch.isfinite(loss):
                            raise FloatingPointError('nonfinite BASE FT loss')
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                        optimizer.step()
                        ledger['completed_updates'] += 1
                        losses.append(float(loss.detach()))
                        record()
                    scheduler.step()
                    _, _, scores = evaluate(model, ds, scaler, ledger, 'validation', record)
                    ledger['epochs'] += 1
                    epoch = ledger['epochs']
                    if scores['rmse'] < best_score:
                        best_score = scores['rmse']
                        best = dict(identity=identity, estimator='BEST', epoch=epoch,
                                    validation=scores, scaler=scaler)
                        save_checkpoint(output / 'best.pt', dict(best, state_dict=model.state_dict()))
                        write(output / 'best.json', best)
                    history.write(json.dumps(dict(epoch=epoch, stage=stage, rates=rates, groups=groups,
                                                   validation=scores, train_loss=np.mean(losses)),
                                             allow_nan=False) + '\n')
                    record()
        if tuple(ledger[key] for key in ('epochs', 'attempted_updates', 'completed_updates',
                                        'train_rows', 'validation_rows')) != (
                EPOCHS, unit['updates'], unit['updates'], EPOCHS * len(ds.train), EPOCHS * len(ds.validation)):
            raise ValueError('incomplete FT optimizer updates or row consumption')
    finally:
        ds.close()


def test(unit, output, identity, ledger, record):
    frozen = read(OUT / 'frozen.json')
    selected = frozen['units'][name(unit)]
    path = Path(selected['artifact'])
    if frozen['time'] >= ledger['started'] or len(frozen['units']) != 70 or sha(path) != selected['sha256']:
        raise ValueError('all-BEST freeze time, inventory or file identity differs')
    pack = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
    if pack['identity'] != identity or pack['estimator'] != 'BEST' or pack['epoch'] != selected['epoch']:
        raise ValueError('frozen BASE checkpoint identity mismatch')
    model = model_for(unit, formal=pack['state_dict']).to(DEVICE)
    ds = TrimerFold(unit, formal=True)
    try:
        if len(ds) != unit['part_rows']['test']:
            raise ValueError('registered formal TEST row count differs')
        scaler = pack['scaler']
        ds.targets = transform(ds.raw_targets, scaler)
        truth, prediction, scores = evaluate(model, ds, scaler, ledger, 'test', record)
        counts = np.asarray([int(ds.metadata[row]['C0']) + len(ds.metadata[row]['slots']) for row in ds.indices], dtype=np.int8)
        if ledger['test_rows'] != len(ds):
            raise ValueError('incomplete TEST row consumption')
        np.savez_compressed(output / 'predictions.npz', row=ds.indices, truth=truth,
                            pred=prediction, key=ds.keys, smiles=ds.smiles, available_conformers=counts)
        write(output / 'metrics.json', dict(**scores, rows=len(ds), epoch=pack['epoch'], checkpoint_sha=selected['sha256']))
    finally:
        ds.close()


def runtime_sources():
    found = original.runtime_source_paths()
    # runtime_source_paths includes the current executable via sys.modules['__main__'].
    return {path: sha(original.ROOT / path) for path in found}


def run(job_file):
    job = read(job_file)
    reg = read(OUT / 'registration.json')
    unit = reg['units'][job['unit']]
    if sha(OUT / 'registration.json') != job['registration_sha256'] or sha(MATERIALIZED / 'manifest.json') != job['input_sha256']:
        raise ValueError('FT registration or materialized input binding changed')
    if job['formal_registration_sha256'] != FORMAL_SHA or sha(RUN / 'formal_registration.json') != FORMAL_SHA:
        raise ValueError('formal Trimer registration changed')
    stamp = read(OUT / 'source_snapshot.json')
    for path, expected in stamp.items():
        if sha(original.ROOT / path) != expected:
            raise ValueError(f'registered source changed: {path}')
    output = job_file.parent / 'output'
    output.mkdir()
    started = time.time()
    ledger = dict(plan=PLAN, pid=os.getpid(), started=started, status='RUNNING',
                  stage=job['stage'], unit=job['unit'], gpu_uuid=GPU_UUID, physical_gpu=GPU,
                  epochs=0, attempted_updates=0, completed_updates=0, validation_rows=0, train_rows=0, test_rows=0)

    def record():
        write(output / 'consumption.json', dict(ledger, timestamp=time.time()))

    record()
    try:
        require_tmux()
        if os.environ.get('CUDA_VISIBLE_DEVICES') != GPU_UUID:
            raise ValueError('physical GPU2 must be exposed by exact CUDA UUID')
        ledger['runtime'] = original.gpu_contract()
        identity = dict(plan=PLAN, schema=SCHEMA, registration_sha256=job['registration_sha256'],
                        input_sha256=job['input_sha256'], unit=unit, parent_sha256=PARENT_SHA)
        if job['stage'] == 'ft':
            fit(unit, output, identity, reg, ledger, record)
        elif job['stage'] == 'test':
            test(unit, output, identity, ledger, record)
        else:
            raise ValueError('only FT and frozen TEST are registered')
        ledger['status'] = 'COMPLETE'
    except BaseException:
        ledger.update(status='FAILED', error=traceback.format_exc())
        raise
    finally:
        ledger['ended'] = time.time()
        if torch.cuda.is_initialized():
            ledger['peak_cuda_bytes'] = torch.cuda.max_memory_allocated()
            ledger['peak_cuda_reserved_bytes'] = torch.cuda.max_memory_reserved()
        record()


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job_file', type=Path)
    run(cli.parse_args().job_file)
