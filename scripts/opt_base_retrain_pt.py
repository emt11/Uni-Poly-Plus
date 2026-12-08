"""Run the fresh 10K F_PD_N1_F0 pretraining trajectory on the restored PI1M pool."""
from src.training import seed_policy
import json
import multiprocessing as mp
import os
import shutil
import signal
import time
import traceback
from pathlib import Path

import torch

from scripts.base_retrain_paths import RUN_ID
from scripts.opt_base_retrain import OUT, PLAN, PT, PT_SCHEMA, RECIPE, TEMPLATES, require_completed_screen, snapshot_training_modules
from scripts.opt_pt_parallel import clip_grad_norm
from scripts.periodic_opt_device import DATA_PARALLEL, PHYSICAL_GPUS, gpu, metadata, place_model, require_cuda
from scripts.opt_prepare_pt import headroom
from scripts.opt_queue import wait_until
from scripts.pretrain_ua3d_base_scratch3_r1 import checkpoint
from scripts.run_ua3d_base_ptmid_r1 import read, write
from src.dataset import ua3d_base_scratch3_r1 as data
from src.dataset.ua3d_base_gate_fp_r3 import BoundedPTData
from src.modules import ua3d_base_opt_r6 as r6
from src.modules.ua3d_stability import clone_tree, numerical_state, versions
from src.training.glt_dual_runtime import require_tmux, rng_state
from src.training.ua2d_p10k_nofp_align import pt_learning_rate
from src.training.ua3m_paperfuse import seed_all, window_objective


def validate_pt_source(package, step):
    required = dict(plan=PLAN, recipe=RECIPE, schema=PT_SCHEMA, config=r6.CONFIG,
                    step=step, seed=42, pt_config=PT)
    if any(package.get(key) != value for key, value in required.items()):
        raise ValueError('fresh BASE PT identity mismatch')
    expected_stream = dict(policy='disjoint_modal_v1', B=r6.native.RNG_BASE, counters=[6*step]*3,
                           forward_domain=[0, 60000], terminal_counter=60000)
    if package.get('stream') != expected_stream:
        raise ValueError('PT modal RNG counters or source mismatch')


def load_pt_package(path, step):
    package = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    validate_pt_source(package, step)
    return package


def load_pt_model(path, step):
    package = load_pt_package(path, step)
    model = r6.BaseOptFuse(True, pt=PT)
    r6.strict_module_state(model, package['state_dict'])
    model.restore_stream(package['stream'])
    model.completed_updates = step
    return model


def read_window(iterator, model, update, ledger, sampling):
    packets = []
    totals = {key: torch.zeros(()) for key in model.weights()}
    for j in range(6):
        packet = next(iterator)
        trace = packet.trace
        micro = 6*update+j
        if (trace['micro_index'], trace['start_position'], trace['seed'],
                len(trace['source_rows']), len(trace['logical_slots']), len(packet.labels['identity'])) != (
                micro, micro*168, 42, 168, 168, 168):
            raise ValueError(f'PI1M presentation order or batch size at micro {micro}')
        batch = data.raw.pt_batch(packet.data, packet.labels)
        counts = model.target_counts(batch, packet.labels)
        if counts.keys() != totals.keys():
            raise ValueError('r6 mask/ALIGN target inventory')
        for k in totals:
            totals[k] += counts[k]
        sampling.write(json.dumps(trace, separators=(',', ':'))+'\n')
        packets.append(packet)
        ledger['microbatches'] += 1
        ledger['presentations'] += 168
    sampling.flush()
    return packets, {k: v.to('cuda:0') for k, v in totals.items()}


def train_window(model, packets, totals, optimizer, update, replicas=None):
    weights = model.weights()
    lr = pt_learning_rate(update)
    for group in optimizer.param_groups:
        group['lr'] = lr
    optimizer.zero_grad(set_to_none=True)
    sums = {k: torch.zeros((), device='cuda:0') for k in weights}
    if replicas is not None:
        _, _, sums = replicas.backward([(packet.data, packet.labels) for packet in packets], update, weights, totals)
    for packet in (packets if replicas is None else ()):
        graph = packet.data.to('cuda:0', non_blocking=True)
        labels = {k: v.to('cuda:0', non_blocking=True) if torch.is_tensor(v) else v
                  for k, v in packet.labels.items()}
        batch = data.raw.pt_batch(graph, labels)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            result = model.pretrain_result(batch, labels)
        with torch.autocast('cuda', enabled=False):
            loss = window_objective(result, weights, totals)
        if not torch.isfinite(loss):
            raise FloatingPointError('nonfinite r6 PT objective')
        loss.backward()
        for k in sums:
            sums[k] += result['sums'][k].detach().float()
    if len(PHYSICAL_GPUS) > 1:
        norm = clip_grad_norm(model.parameters())
    else:
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    model.completed_updates = update+1
    return dict(step=update+1, lr=lr, weights=weights, grad_norm=float(norm),
                target_counts={k: int(v) for k, v in totals.items()},
                raw_sums={k: float(v) for k, v in sums.items()}, stream=model.stream_state())


def run():
    require_tmux()
    if not RUN_ID:
        require_completed_screen()
    source = OUT/'initialization/step0.pt'
    if not source.is_file() or read(source.parent/'inputs.json')['plan'] != PLAN:
        raise RuntimeError('BASE initialization is incomplete')
    wait_until(lambda: headroom() and all(gpu(card)['free'] >= 24*2**30 for card in PHYSICAL_GPUS))
    torch.set_num_threads(2)
    require_cuda()
    folder = OUT/'pretrain'
    folder.mkdir(exist_ok=False)
    telemetry = folder/'workers'
    telemetry.mkdir()
    for filename in ('opt_base_retrain.py', 'opt_base_retrain_pt.py', 'periodic_opt_device.py', 'opt_pt_parallel.py'):
        shutil.copy2(Path(__file__).with_name(filename), folder/filename)
    placement = metadata()
    snapshot_training_modules(folder)
    ledger = dict(plan=PLAN, recipe=RECIPE, status='RUNNING', pid=os.getpid(), started=time.time(),
                  gpu_uuid=placement['uuid'], attempted_updates=0, completed_updates=0,
                  microbatches=0, presentations=0, **placement)
    context = mp.get_context('spawn')
    prepared = context.Value('q', 0)
    iterator = None
    replicas = None

    def record():
        ledger['prepared_presentations'] = prepared.value
        ledger['timestamp'] = time.time()
        write(folder/'consumption.json', ledger)

    def record_peaks():
        ledger['peak_cuda_bytes_by_device'] = {
            str(card): torch.cuda.max_memory_allocated(index) for index, card in enumerate(PHYSICAL_GPUS)}

    def terminate(sig, _frame):
        raise RuntimeError(f'PT interrupted by signal {sig}')

    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    record()
    try:
        seed_all(42)
        model = load_pt_model(source, 0)
        write(folder/'config.json', dict(plan=PLAN, recipe=RECIPE, initial=str(source),
              cache=str(TEMPLATES), pt=PT, seed=42, parameters=sum(p.numel() for p in model.parameters()),
              updates=10000, microbatch=168, accumulation=6, stream=model.stream_state(),
              numerical=numerical_state(), versions=versions(),
              precision='BF16 encoder / FP32 objective', runtime=model.runtime_contract(),
              loader_seed=42, worker_threads=1, workers=4, prefetch_factor=1, **placement,
              **({'seed_policy':seed_policy.ORDINARY, 'augmentation_rng':'worker'} if seed_policy.ordinary() else {})))
        if DATA_PARALLEL:
            from scripts.opt_pt_replicas import ReplicatedPT
            shutil.copy2(Path(__file__).with_name('opt_pt_replicas.py'), folder)
            replicas = ReplicatedPT(model)
        else:
            place_model(model)
        record_peaks()
        record()
        if not seed_policy.ordinary():
            seed_all(42)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.,
                                      betas=(.9, .999), eps=1e-8)
        dataset = BoundedPTData(TEMPLATES, prepared, telemetry)
        dataset.worker_augmentation = seed_policy.ordinary()
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=None, num_workers=4,
            prefetch_factor=1, multiprocessing_context=context, worker_init_fn=data.pt_initializer,
            collate_fn=data.pt_collate, pin_memory=True, generator=torch.Generator().manual_seed(42))
        iterator = iter(loader)
        with (folder/'history.jsonl').open('x', buffering=1) as history, (folder/'sampling.jsonl').open('x') as sampling:
            for update in range(10000):
                tick = time.monotonic()
                ledger['attempted_updates'] += 1
                record()
                packets, totals = read_window(iterator, model, update, ledger, sampling)
                record()
                result = train_window(model, packets, totals, optimizer, update, replicas)
                if replicas is not None:
                    ledger['micro_indices_by_gpu'] = [[6*update+j for j in indices] for indices in replicas.last_assignment]
                ledger['completed_updates'] += 1
                if (update+1) % 100 == 0:
                    record_peaks()
                record()
                result.update(seconds=time.monotonic()-tick, peak_cuda_bytes=torch.cuda.max_memory_allocated())
                history.write(json.dumps(result, allow_nan=False)+'\n')
                del packets, totals
        if next(iterator, None) is not None or (
                ledger['attempted_updates'], ledger['completed_updates'], ledger['microbatches'],
                ledger['presentations'], prepared.value, model.counters) != (
                10000, 10000, 60000, 10080000, 10080000, [60000]*3):
            raise ValueError('incomplete fresh baseline PT budget or RNG stream')
        terminal = dict(plan=PLAN, recipe=RECIPE, seed=42, schema=PT_SCHEMA, config=r6.CONFIG,
                        pt_config=PT, step=10000, stream=model.stream_state(), state_dict=clone_tree(model.state_dict()))
        checkpoint(folder/'deploy.pt', terminal)
        checkpoint(folder/'resume.pt', dict(**terminal, optimizer=clone_tree(optimizer.state_dict()),
                   rng=rng_state(), loader_rng=loader.generator.get_state(), next_micro_index=60000,
                   next_global_position=10080000, schedule_position=10000, automatic_resume=False))
        ledger['status'] = 'COMPLETE'
    except BaseException:
        ledger.update(status='FAILED', error=traceback.format_exc())
        raise
    finally:
        if replicas is not None:
            replicas.close()
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if iterator is not None:
            iterator._shutdown_workers()
        ledger['ended'] = time.time()
        if 'peak_cuda_bytes_by_device' in ledger:
            record_peaks()
        record()


if __name__ == '__main__':
    run()
