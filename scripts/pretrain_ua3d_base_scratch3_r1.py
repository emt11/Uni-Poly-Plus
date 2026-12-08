#!/usr/bin/env python3
"""One fresh 10,000-update BASE PT trajectory on physical GPU2."""
import json
import multiprocessing as mp
import os
import random
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from src.modules import ua3d_base_scratch3_r1 as m
from src.modules.ua3d_stability import configure
from src.dataset import ua3d_base_scratch3_r1 as d
from src.training.ua2d_p10k_nofp_align import pt_learning_rate
from src.training.ua3m_paperfuse import window_objective

CFG = json.loads((ROOT/'configs/ua3d_base_scratch3_r1_gpu2.json').read_text())
OUT = ROOT/CFG['output']


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    os.replace(tmp, path)


def checkpoint(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as f:
        torch.save(value, f)


def seed_all():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)


def main(run):
    if run not in m.RUNS or os.environ.get('CUDA_VISIBLE_DEVICES') != '2' or os.environ.get('WORLD_SIZE') != '1':
        raise ValueError('PT run/GPU2/world1 contract')
    configure('DET')
    if torch.cuda.device_count() != 1 or 'GPU-'+str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-') != CFG['gpu_uuid']:
        raise ValueError('physical GPU2 UUID')
    seed_all()
    folder = OUT/'pretrain'/run
    folder.mkdir(parents=True, exist_ok=False)
    state = dict(status='RUNNING', run=run, pid=os.getpid(), attempted_updates=0,
                 completed_updates=0, consumed_micros=0, presentations=0, started_unix=time.time())
    write(folder/'consumption.json', state)
    prepared = mp.get_context('spawn').Value('q', 0)
    loader = None
    try:
        initial = torch.load(OUT/'initialization'/run/'step0.pt', map_location='cpu', weights_only=False)
        if initial['plan'] != m.PLAN or initial['seed'] != 42 or initial['step'] != 0 or initial['run'] != run:
            raise ValueError('run-local step0')
        model = m.PTModel(42)
        m.source.strict_module_state(model, initial['state_dict'])
        fusion = initial['ft_fusion_state']
        model.to('cuda:0')
        seed_all()
        opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0., betas=(.9, .999), eps=1e-8)
        ds = d.PTData(ROOT/CFG['readonly_template_cache'], prepared)
        loader = torch.utils.data.DataLoader(ds, batch_size=None, num_workers=4, prefetch_factor=1,
            multiprocessing_context='spawn', worker_init_fn=d.pt_initializer, collate_fn=d.pt_collate,
            pin_memory=True, generator=torch.Generator().manual_seed(42))
        iterator = iter(loader)
        write(folder/'config.json', dict(plan=m.PLAN, run=run, seed=42, model=m.source.CONFIG,
            pt=m.PT, initial=str(OUT/'initialization'/run/'step0.pt'),
            physical_gpu=2, logical_device='cuda:0', gpu_uuid=CFG['gpu_uuid'],
            batch=1008, microbatch=168, accumulation=6, workers=4, prefetch=1,
            precision='BF16 forward FP32 loss and optimizer', optimizer='AdamW 2e-4 wd0',
            schedule='two continuous 5K; global ALIGN warmup 1000'))
        with (folder/'history.jsonl').open('x') as history:
            for update in range(10000):
                if time.time() >= json.loads((OUT/'clock.json').read_text())['pt_deadline_unix']:
                    raise TimeoutError('PT deadline')
                tick = time.monotonic()
                state['attempted_updates'] += 1
                write(folder/'consumption.json', state)
                model.completed_updates = update
                weights = model.weights()
                totals = {k: torch.zeros(()) for k in weights}
                batches = []
                for micro in range(6):
                    item = next(iterator)
                    if item.trace['micro_index'] != update*6+micro:
                        raise ValueError('PT ordered micro index')
                    state['consumed_micros'] += 1
                    state['presentations'] += 168
                    data, labels = item.data, item.labels
                    counts = model.target_counts(d.raw.pt_batch(data, labels), labels)
                    for k in totals:
                        totals[k] += counts[k]
                    batches.append((data, labels))
                totals = {k: v.to('cuda:0', non_blocking=True) for k, v in totals.items()}
                lr = pt_learning_rate(update)
                for group in opt.param_groups:
                    group['lr'] = lr
                opt.zero_grad(set_to_none=True)
                losses = []
                for data, labels in batches:
                    data = data.to('cuda:0', non_blocking=True)
                    labels = {k: v.to('cuda:0', non_blocking=True) if torch.is_tensor(v) else v for k, v in labels.items()}
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        result = model.pretrain_result(d.raw.pt_batch(data, labels), labels)
                    with torch.autocast('cuda', enabled=False):
                        loss = window_objective(result, weights, totals)
                    if not torch.isfinite(loss):
                        raise FloatingPointError('PT nonfinite loss')
                    loss.backward()
                    losses.append(float(loss.detach()))
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                state['completed_updates'] += 1
                model.completed_updates = state['completed_updates']
                state['prefetched_presentations'] = prepared.value
                state['gpu_peak_bytes'] = torch.cuda.max_memory_allocated()
                write(folder/'consumption.json', state)
                rec = dict(step=update+1, lr=lr, loss=sum(losses), grad_norm=float(norm),
                           stream=model.stream_state(), seconds=time.monotonic()-tick,
                           gpu_peak_bytes=state['gpu_peak_bytes'])
                history.write(json.dumps(rec, allow_nan=False)+'\n')
                history.flush()
                if (update+1) % 100 == 0:
                    print(json.dumps(rec), flush=True)
                if update+1 in (5000, 10000):
                    pack = dict(schema=m.PT_SCHEMA, plan=m.PLAN, run=run, step=update+1,
                        seed=42, seed_fields=m.seed_fields(42), config=m.source.CONFIG,
                        state_dict=m.clone_tree(model.state_dict()), ft_fusion_state=fusion,
                        stream=model.stream_state(), optimizer=m.clone_tree(opt.state_dict()),
                        rng=m.rng_state(), loader_rng=loader.generator.get_state().clone(),
                        fp_prediction=False, historical_tensor_reads=0)
                    checkpoint(folder/f'step{update+1}.pt', pack)
                    if update+1 == 10000:
                        checkpoint(folder/'deploy.pt', pack)
        state.update(status='COMPLETE', ended_unix=time.time(), prefetched_presentations=prepared.value)
        write(folder/'consumption.json', state)
    except BaseException:
        state.update(status='FAILED', ended_unix=time.time(), error=traceback.format_exc(),
                     prefetched_presentations=prepared.value)
        write(folder/'consumption.json', state)
        raise
    finally:
        if loader is not None:
            del loader


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('usage: pretrain_ua3d_base_scratch3_r1.py RUN')
    main(sys.argv[1])
