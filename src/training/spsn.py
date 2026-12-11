"""One registered supervised training or frozen evaluation unit."""
import argparse
from pathlib import Path
import hashlib
import math
import os
import random
import time

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from src.dataset.spsn import DOWN, collate, read, write
from src.dataset.ua2d_a020_fp_fusion import source_rows
from src.modules.spsn import Regressor
from src.training.ua2d_p10k_nofp_align import metrics


ARMS = ('R1','R2','R3','R4','A1','A2','A3','A4','A5')
BASELINE = 0.804675462276949


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def deterministic(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def device(job):
    if not os.environ.get('TMUX'):
        raise RuntimeError('training requires a dedicated tmux window')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != job['gpu_uuid'] or torch.cuda.device_count() != 1:
        raise RuntimeError('physical GPU visibility differs from the registered assignment')
    prop = str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')
    if f'GPU-{prop}' != job['gpu_uuid']:
        raise RuntimeError('physical GPU identity differs')
    return torch.device('cuda:0')


def input_for(job):
    project, root = Path(job['project']), Path(job['input'])
    manifest_path = root / 'manifest.json'
    if sha(manifest_path) != job['input_manifest_sha256']:
        raise ValueError('model data manifest SHA differs')
    manifest = read(manifest_path)
    task, fold = job['task'], job['fold']
    rows = manifest['tasks'][task]
    split_file = project/'data/splits/mips_paper5_outer'/f'{task}.json'
    if sha(split_file) != job['split_sha256']:
        raise ValueError('split hash differs')
    parts = read(split_file)['folds'][fold]
    roles = ('train', 'validation') if job['stage'] == 'ft' else ('test',)
    parts = {name: np.asarray(parts[f'{name}_indices'], np.int64) for name in roles}
    allowed = np.sort(np.concatenate(list(parts.values())))
    keys, observed, smiles = source_rows(task, allowed.tolist(), project/DOWN, split_file.parent)
    if list(zip(keys, smiles)) != [(rows[i][0], rows[i][1]) for i in allowed]:
        raise ValueError('split source and structural input identities differ')
    target = np.zeros(len(rows), np.float64)
    target[allowed] = observed
    structures = {}
    for idx in allowed:
        key = rows[idx][0]
        if key in structures:
            continue
        path = root/'records'/f'{key}.npz'
        if sha(path) != manifest['record_sha256'][key]:
            raise ValueError(f'carrier digest differs for {key}')
        with np.load(path, allow_pickle=False) as data:
            structures[key] = dict(data)
        if ('z' in structures[key]) != rows[idx][2]:
            raise ValueError(f'geometry availability differs for {key}')
    return rows, parts, target, structures


def batches(indices, records, structures, batch_size, target_device):
    for start in range(0, len(indices), batch_size):
        sub = indices[start:start + batch_size]
        values = collate([structures[records[i][0]] for i in sub])
        yield sub, {k: v.to(target_device) if torch.is_tensor(v) else v for k, v in values.items()}


@torch.inference_mode()
def evaluate(model, ids, data, batch_size, target_device, mean, scale):
    rows, _, y, structures = data
    model.eval()
    res = []
    summaries = {}
    for indices, packed in batches(ids, rows, structures, batch_size, target_device):
        pred, aux = model(packed, diagnose=True)
        if not torch.isfinite(pred).all():
            raise FloatingPointError('nonfinite evaluation prediction')
        res.extend(pred.cpu().double().numpy() * scale + mean)
        for key, value in aux.items():
            values = value[packed['available']] if value.ndim else value[None]
            if not torch.isfinite(values).all():
                raise FloatingPointError('nonfinite diagnostic')
            summaries.setdefault(key, []).append(values.cpu().numpy())
    diagnostics = {key: np.concatenate(v).mean(axis=0).tolist() for key, v in summaries.items()
                   if sum(len(x) for x in v)}
    return np.asarray(res), metrics(y[ids], np.asarray(res)), diagnostics


def fit(job, output, model, data, target_device, ledger):
    rows, parts, y, structures = data
    train, val = parts['train'], parts['validation']
    scaler = StandardScaler().fit(y[train].reshape(-1, 1))
    mean, scale = float(scaler.mean_[0]), float(scaler.scale_[0])
    normalized = torch.tensor((y - mean) / scale, dtype=torch.float32, device=target_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=job['lr'], weight_decay=.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, job['epochs'], eta_min=job['lr'] / 20)
    rng = np.random.default_rng(job['seed'])
    best_rmse = math.inf
    with (output/'history.jsonl').open('x', buffering=1) as history:
        import json
        for epoch in range(1, job['epochs'] + 1):
            model.train()
            losses, gradients = [], []
            for indices, packed in batches(rng.permutation(train), rows, structures, job['batch'], target_device):
                ledger['attempted_updates'] += 1
                ledger['train_rows'] += len(indices)
                optimizer.zero_grad(set_to_none=True)
                pred = model(packed)
                loss = torch.nn.functional.mse_loss(pred, normalized[indices])
                if not torch.isfinite(loss):
                    raise FloatingPointError('nonfinite training loss')
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                optimizer.step()
                grad_loss = torch.stack([loss.detach(), norm.detach()]).cpu().tolist()
                losses.append(grad_loss[0])
                gradients.append(grad_loss[1])
                ledger['completed_updates'] += 1
            _, scores, diagnostics = evaluate(model, val, data, job['batch'], target_device, mean, scale)
            ledger['epochs'] += 1
            ledger['validation_rows'] += len(val)
            entry = dict(epoch=epoch, validation=scores, diagnostics=diagnostics,
                         learning_rate=scheduler.get_last_lr()[0], mean_loss=float(np.mean(losses)),
                         mean_gradient=float(np.mean(gradients)), max_gradient=max(gradients))
            if scores['rmse'] < best_rmse:
                best_rmse = scores['rmse']
                temp = output/'best.tmp'
                torch.save(dict(state_dict=model.state_dict(), identity=job['identity'],
                                scaler=[mean,scale], epoch=epoch, rmse=best_rmse), temp)
                temp.replace(output/'best.pt')
                write(output/'best.json', entry)
            history.write(json.dumps(entry, allow_nan=False) + '\n')
            write(output/'consumption.json', ledger)
            scheduler.step()


def test(job, output, model, data, target_device, ledger):
    if sha(job['checkpoint']) != job['checkpoint_sha256']:
        raise ValueError('frozen checkpoint digest differs')
    checkpoint = torch.load(job['checkpoint'], map_location='cpu', weights_only=True)
    if checkpoint['identity'] != job['identity']:
        raise ValueError('frozen checkpoint model identity differs')
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    ids = data[1]['test']
    pred, scores, diagnostics = evaluate(model, ids, data, job['batch'], target_device, *checkpoint['scaler'])
    rows, _, y, _ = data
    np.savez(output/'predictions.npz', row=ids, y_true=y[ids], y_pred=pred,
             key=np.asarray([rows[i][0] for i in ids]), geometry=np.asarray([rows[i][2] for i in ids]))
    ledger['test_rows'] += len(ids)
    write(output/'metrics.json', dict(scores=scores, diagnostics=diagnostics, epoch=checkpoint['epoch']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path)
    job = read(parser.parse_args().job)
    output = Path(job['output'])
    output.mkdir(exist_ok=False, parents=True)
    ledger = dict(status='RUNNING', gpu_uuid=job['gpu_uuid'], attempted_updates=0, completed_updates=0,
                  train_rows=0, validation_rows=0, test_rows=0, epochs=0, start=time.time())
    write(output/'consumption.json', ledger)
    try:
        torch.set_num_threads(1)
        target_device = device(job)
        deterministic(job['seed'])
        model = Regressor(job['arm']).to(target_device)
        ledger['parameters'] = sum(p.numel() for p in model.parameters())
        data = input_for(job)
        action = fit if job['stage'] == 'ft' else test
        action(job, output, model, data, target_device, ledger)
        ledger['status'] = 'COMPLETE'
    except BaseException:
        ledger['status'] = 'FAILED'
        raise
    finally:
        ledger['end'] = time.time()
        if torch.cuda.is_initialized():
            ledger['peak_cuda_reserved'] = torch.cuda.max_memory_reserved()
        write(output/'consumption.json', ledger)


if __name__ == '__main__':
    main()
