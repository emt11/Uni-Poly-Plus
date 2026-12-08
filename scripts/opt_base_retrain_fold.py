"""Fine-tune one fresh BASE fold, or evaluate its globally frozen BEST."""
from src.training import seed_policy
import argparse
import json
import math
import os
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from scripts.opt_base_retrain import CACHE, OUT, PLAN, RECIPE, SPLITS, TASKS
from scripts.opt_base_retrain_pt import load_pt_package
from scripts.opt_prepare_pt import headroom
from scripts.opt_queue import wait_until
from scripts.path_degree_fold import dataset
from scripts.periodic_opt_device import PHYSICAL, PHYSICAL_GPUS, UUID, gpu, require_cuda
from scripts.run_ua3d_base_ptmid_r1 import read, write
from src.dataset.ua3d_base_scratch3_r1 import loader
from src.modules import ua3d_base_opt_r6 as r6
from src.modules.ua3d_stability import numerical_state
from src.training.glt_dual_runtime import require_tmux, rng_state, save_checkpoint
from src.training.ua2d_a020_fp_fusion import scaler_validate, transform
from src.training.ua3d_base_scratch3_r1 import evaluate
from src.training.ua3m_paperfuse import save_predictions, seed_all

SCHEMA = 'ua3d-base-retrain-ft-r1'


def config(task, fold):
    cfg = dict(plan=PLAN, recipe=RECIPE, task=task, fold=fold, seed=42+fold,
                head_seed=20261025+100*TASKS.index(task)+fold, pt=str(OUT/'pretrain/deploy.pt'),
                head=str(OUT/'initialization/heads'/task/f'fold{fold}.pt'), ft=r6.DEFAULT_FT,
                cache=str(CACHE), split=str(SPLITS), epochs=70, head_epochs=10, batch=24,
                workers=0, precision='FP32', architecture=r6.CONFIG)

    return seed_policy.fold_config(cfg)


def fit(cfg, ds, folder, state):
    seed_all(cfg['seed'])
    package = load_pt_package(Path(cfg['pt']), 10000)
    model = r6.BaseOptFuse(False, ft=cfg['ft'])
    r6.ft_state(package, model)
    if not seed_policy.ordinary():
        head = torch.load(cfg['head'], map_location='cpu', weights_only=False, mmap=True)
        if any(head.get(k) != cfg[k] for k in ('plan', 'recipe', 'task', 'fold')) or head['seed'] != cfg['head_seed']:
            raise ValueError('fold-specific regression head identity')
        r6.strict_module_state(model.head, head['state_dict'])
    del package
    fitted = StandardScaler().fit(ds.raw_targets[ds.train].reshape(-1, 1))
    scaler = dict(mean=fitted.mean_.tolist(), scale=fitted.scale_.tolist(), fit='train', transform='standard')
    scaler_validate(ds.raw_targets, ds.train, scaler)
    ds.targets = transform(ds.raw_targets, scaler)
    write(folder/'scaler.json', scaler)
    model.to('cuda:0')
    train, val = loader(ds, ds.train, True, cfg['seed']), loader(ds, ds.validation)
    if not seed_policy.ordinary():
        seed_all(cfg['seed'])
    save_checkpoint(folder/'rng_start.pt', dict(model=rng_state(), loader=train.generator.get_state()))
    best = math.inf
    with (folder/'history.jsonl').open('x', buffering=1) as history:
        for stage, epochs in (('head', 10), ('joint', 60)):
            state['stage'] = stage
            optimizer, groups = r6.optimizer_ft(model, stage)
            scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10, eta_min=3e-5)
                         if stage == 'head' else torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                             optimizer, T_0=10, T_mult=1, eta_min=1e-6))
            for stage_epoch in range(1, epochs+1):
                model.train()
                rates = [g['lr'] for g in optimizer.param_groups]
                losses = []
                for batch in train:
                    state['attempted_updates'] += 1
                    state['train_rows'] += len(batch.y)
                    write(folder/'consumption.json', state)
                    optimizer.zero_grad(set_to_none=True)
                    loss, _ = model.training_loss(batch.to('cuda:0'))
                    if not torch.isfinite(loss):
                        raise FloatingPointError('nonfinite BASE FT loss')
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                    optimizer.step()
                    state['completed_updates'] += 1
                    losses.append(float(loss.detach()))
                scheduler.step()
                truth, prediction, scores = evaluate(model, ds, val, scaler, state, 'validation')
                if not all(math.isfinite(v) for v in scores.values()):
                    raise FloatingPointError('nonfinite BASE validation metric')
                state['epochs'] += 1
                epoch = state['epochs']
                entry = dict(schema=SCHEMA, config=cfg, scaler=scaler, epoch=epoch, stage=stage, validation=scores)
                if scores['rmse'] < best:
                    best = scores['rmse']
                    save_checkpoint(folder/'best.pt', dict(**entry, estimator='BEST', state_dict=model.state_dict()))
                    save_predictions(folder/'validation_best.npz', ds, truth, prediction, epoch=epoch)
                    write(folder/'best.json', entry)
                if epoch == 70:
                    save_checkpoint(folder/'terminal.pt', dict(**entry, estimator='terminal', state_dict=model.state_dict()))
                    save_checkpoint(folder/'rng_terminal.pt', dict(model=rng_state(), loader=train.generator.get_state()))
                history.write(json.dumps(dict(epoch=epoch, stage=stage, stage_epoch=stage_epoch,
                              learning_rates=rates, optimizer_groups=groups, mean_train_loss=float(np.mean(losses)),
                              validation=scores), allow_nan=False)+'\n')
                write(folder/'consumption.json', state)
    if (state['attempted_updates'], state['completed_updates'], state['train_rows'], state['validation_rows']) != (
            70*len(train), 70*len(train), 70*len(ds.train), 70*len(ds.validation)):
        raise ValueError('incomplete BASE fine-tuning fold')


def frozen_unit(cfg, started):
    frozen = read(OUT/'frozen.json')
    if (frozen['plan'] != PLAN or frozen['recipe'] != RECIPE or frozen['time'] >= started or
            set(frozen['units']) != {f'{t}/{f}' for t in TASKS for f in range(5)}):
        raise ValueError('incomplete or late BASE freeze')
    unit = frozen['units'][f"{cfg['task']}/{cfg['fold']}"]
    if unit['config'] != cfg or Path(unit['best']) != OUT/'fit'/cfg['task']/f"fold{cfg['fold']}"/'best.pt':
        raise ValueError('wrong frozen BASE fold')
    return unit


def formal_test(cfg, unit, ds, folder, state):
    if seed_policy.ordinary():
        seed_all(cfg['seed'])
    pack = torch.load(unit['best'], map_location='cpu', weights_only=False, mmap=True)
    if (pack['schema'], pack['estimator'], pack['config'], pack['scaler'], pack['epoch'], pack['stage']) != (
            SCHEMA, 'BEST', cfg, unit['scaler'], unit['epoch'], unit['stage']):
        raise ValueError('frozen BASE checkpoint identity')
    if (ds.indices, ds.keys.tolist(), ds.smiles) != (unit['indices'], unit['keys'], unit['smiles']):
        raise ValueError('frozen BASE TEST row/key/chemistry')
    model = r6.BaseOptFuse(False, ft=cfg['ft'])
    r6.strict_module_state(model, pack['state_dict'])
    del pack
    scaler = unit['scaler']
    ds.targets = transform(ds.raw_targets, scaler)
    y, pred, scores = evaluate(model.to('cuda:0'), ds, loader(ds, ds.validation), scaler, state, 'test')
    if state['test_rows'] != len(unit['indices']) or not all(math.isfinite(v) for v in scores.values()):
        raise ValueError('incomplete baseline TEST predictions')
    save_predictions(folder/'predictions.npz', ds, y, pred, smiles=np.asarray(ds.smiles), epoch=unit['epoch'])
    write(folder/'metrics.json', scores)


def run(phase, task, fold, *, test_folder=None):
    if test_folder is not None and phase != "test":
        raise ValueError("only a frozen evaluation can use a separate destination")
    require_tmux()
    if len(PHYSICAL_GPUS) != 1:
        raise ValueError('each BASE FT or TEST fold requires a single assigned physical GPU')
    if read(OUT/'pretrain/consumption.json')['status'] != 'COMPLETE':
        raise RuntimeError('incomplete fresh BASE PT endpoint')
    wait_until(lambda: headroom() and gpu()['free'] >= 12*2**30)
    torch.set_num_threads(2)
    require_cuda()
    cfg = config(task, fold)
    started = time.time()
    unit = frozen_unit(cfg, started) if phase == 'test' else None
    if phase == 'fit' and (OUT/'frozen.json').exists():
        raise RuntimeError('baseline already frozen')
    folder = test_folder if test_folder is not None else OUT/phase/task/f'fold{fold}'
    folder.mkdir(parents=True, exist_ok=False)
    write(folder/'config.json', cfg)
    state = dict(phase=phase, status='RUNNING', started=started, gpu_uuid=UUID, physical_gpu=PHYSICAL, pid=os.getpid(),
                 numerical=numerical_state(), attempted_updates=0, completed_updates=0, epochs=0,
                 test_rows=0, train_rows=0, validation_rows=0)
    write(folder/'consumption.json', state)
    ds = None
    try:
        ds = dataset(task, fold, phase == 'test')
        if phase == 'fit':
            fit(cfg, ds, folder, state)
        else:
            formal_test(cfg, unit, ds, folder, state)
        state['status'] = 'COMPLETE'
    except BaseException:
        state.update(status='FAILED', error=traceback.format_exc())
        raise
    finally:
        if ds is not None:
            ds.close()
        state.update(ended=time.time(), peak_cuda_bytes=torch.cuda.max_memory_allocated())
        write(folder/'consumption.json', state)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('fit', 'test'))
    parser.add_argument('task', choices=TASKS)
    parser.add_argument('fold', type=int, choices=range(5))
    args = parser.parse_args()
    run(args.phase, args.task, args.fold)
