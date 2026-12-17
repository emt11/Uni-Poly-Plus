"""Physical-device policy and single-device worker entry for PH-STABILITY r3."""

import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

from scripts.ph_stability import ROOT, environment as legacy_environment, require_tmux
from scripts.ph_stability_eval import FOLDS, TASKS


GPU_UUIDS = {
    0: 'GPU-d57d4b9e-0c37-7854-f08b-7bf43759717c',
    1: 'GPU-c5a42592-e8f2-78f6-c1f9-e3da2a0ea4ec',
    2: 'GPU-31456dd5-a421-142b-644b-7a80f482dfb9',
    3: 'GPU-665c4372-2ad2-31f1-7b34-8ec763ef6b38',
}
PT_GPU = {
    ('A', 42): 2, ('A', 142): 2, ('A', 242): 0,
    ('C', 42): 1, ('C', 142): 3, ('C', 242): 0,
    ('D', 42): 1,
    ('E', 42): 1, ('E', 142): 3, ('E', 242): 0,
}


def assigned_gpu(unit):
    """Pin matched downstream folds to one device across treatments and seeds."""
    stage = unit.get('stage')
    if stage == 'pt':
        key = unit.get('arm'), unit.get('pt_seed')
        if type(key[1]) is int and key in PT_GPU:
            return PT_GPU[key]
    elif stage in ('ft', 'test'):
        task, fold = unit.get('task'), unit.get('fold')
        if task in TASKS and type(fold) is int and fold in FOLDS:
            return (TASKS.index(task) + fold) % len(GPU_UUIDS)
    raise ValueError('unregistered r3 physical GPU assignment')


def _device_uuid(gpu):
    if type(gpu) is not int or gpu not in GPU_UUIDS:
        raise ValueError('unknown r3 physical GPU index')
    return GPU_UUIDS[gpu]


def environment(gpu):
    env = legacy_environment()
    env.update(CUDA_VISIBLE_DEVICES=_device_uuid(gpu), UNI_OPT_PHYSICAL_GPU=str(gpu))
    return env


def resource_samples(out, logs):
    """Snapshot all four device UUIDs and the shared host admission resources."""
    query = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,uuid,memory.total,memory.used,memory.free,utilization.gpu',
         '--format=csv,noheader,nounits'], text=True, timeout=10)
    meminfo = Path('/proc/meminfo').read_text(encoding='utf-8').splitlines()
    mem = {key: int(line.split()[1]) * 1024 for line in meminfo
           if (key := line.split(':', 1)[0]) in ('MemTotal', 'MemAvailable')}
    pressure = Path('/proc/pressure/io').read_text(encoding='utf-8').splitlines()
    full = next(line for line in pressure if line.startswith('full '))
    full_avg10 = float(next(token for token in full.split() if token.startswith('avg10=')).split('=')[1])
    shm = shutil.disk_usage('/dev/shm')
    shared = {
        'time': time.time(), 'host_total': mem['MemTotal'], 'host_available': mem['MemAvailable'],
        'cpu_load_1m': os.getloadavg()[0], 'cpu_count': len(os.sched_getaffinity(0)),
        'io_full_avg10': full_avg10, 'disk_free': min(shutil.disk_usage(out).free, shutil.disk_usage(logs).free),
        'shm_total': shm.total, 'shm_free': shm.free,
    }
    samples = {}
    for line in query.splitlines():
        physical, uuid, total, used, free, utilization = map(str.strip, line.split(','))
        physical = int(physical)
        if uuid != _device_uuid(physical) or physical in samples:
            raise RuntimeError(f'physical GPU {physical} UUID or inventory mismatch: {uuid}')
        samples[physical] = dict(shared, physical_gpu=physical, uuid=uuid,
                                 gpu_total=int(total) * 2**20, gpu_used=int(used) * 2**20,
                                 gpu_free=int(free) * 2**20, gpu_utilization_pct=int(utilization))
    if samples.keys() != GPU_UUIDS.keys():
        raise RuntimeError('incomplete r3 physical GPU inventory')
    return samples


def validate_placement(job):
    gpu = job.get('physical_gpu')
    expected_uuid = _device_uuid(gpu)
    if job.get('gpu_uuid') != expected_uuid or assigned_gpu(job) != gpu:
        raise ValueError('r3 job physical GPU, UUID, or registered assignment mismatch')
    if job['stage'] in ('ft', 'test') and 'ft_seed' in job:
        if type(job['ft_seed']) is not int or job['ft_seed'] != job['ft_root'] + job['fold']:
            raise ValueError('r3 job FT seed differs from registered root plus fold')
    return gpu, expected_uuid


def gpu_contract(gpu):
    from scripts import ph_stability_worker as worker

    expected = _device_uuid(gpu)
    if (os.environ.get('CUDA_VISIBLE_DEVICES') != expected or os.environ.get('WORLD_SIZE') != '1'
            or os.environ.get('CUDA_DEVICE_ORDER') != 'PCI_BUS_ID'):
        raise RuntimeError('PH-STABILITY r3 requires exact UUID visibility, PCI_BUS_ID ordering, and world size 1')
    if worker.seed_policy.ordinary():
        raise RuntimeError('PH-STABILITY r3 requires the registered BASE isolated initialization streams')
    numerical = worker.configure('DET')
    if worker.torch.cuda.device_count() != 1:
        raise RuntimeError('visible CUDA device count differs from the r3 single-device contract')
    actual = str(worker.torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')
    if 'GPU-' + actual != expected:
        raise RuntimeError(f'logical cuda:0 actual GPU-{actual} differs from registered GPU{gpu} {expected}')
    return numerical


def run_worker(job):
    from scripts import ph_stability_worker as worker

    job = worker.validate_job(job)
    gpu, uuid = validate_placement(job)
    output = Path(job['output'])
    output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    ledger = dict(schema=worker.SCHEMA, plan=worker.PLAN, stage=job['stage'], arm=job['arm'], status='RUNNING',
                  pid=os.getpid(), started=started, started_unix=started, physical_gpu=gpu, gpu_uuid=uuid,
                  attempted_updates=0, completed_updates=0, microbatches=0, presentations=0,
                  prepared_presentations=0, epochs=0, train_rows=0, validation_rows=0, test_rows=0)

    def record():
        ledger['timestamp'] = time.time()
        worker.write(output / 'consumption.json', ledger)

    def interrupted(signum, _frame):
        raise InterruptedError(f'worker interrupted by signal {signum}')

    record()
    worker.write(output / 'config.json', job)
    previous = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        worker._expired(job)
        require_tmux()
        ledger['numerical'] = gpu_contract(gpu)
        routines = {'pt': worker.train_pt, 'ft': worker.fit_fold, 'test': worker.test_fold}
        routines[job['stage']](job, output, ledger, record)
        ledger['status'] = 'COMPLETE'
    except BaseException:
        ledger.update(status='FAILED', error=traceback.format_exc())
        raise
    finally:
        try:
            ended = time.time()
            ledger.update(ended=ended, ended_unix=ended, runtime_source_paths=worker.runtime_source_paths())
            if worker.torch.cuda.is_initialized():
                ledger['peak_cuda_bytes'] = worker.torch.cuda.max_memory_allocated()
            record()
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


def _proc_start_ticks(pid):
    try:
        stat = Path(f'/proc/{pid}/stat').read_text(encoding='utf-8')
    except FileNotFoundError:
        return None
    return int(stat.rsplit(')', 1)[1].split()[19])


def _sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _durable_json(path, payload, *, reserve=False):
    destination = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with destination.open('x', encoding='utf-8') as handle:
        json.dump(payload, handle, ensure_ascii=False, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    if reserve:
        try:
            os.link(destination, path)
        finally:
            destination.unlink()
    else:
        os.replace(destination, path)
    _sync_directory(path.parent)


def execute_with_receipt(job_path, receipt, running):
    """Preserve wrapper and worker identities and the signed kernel return code."""
    if receipt.exists():
        raise FileExistsError('r3 worker exit receipt already exists')
    wrapper_pid = os.getpid()
    identity = dict(pid=None, wrapper_pid=wrapper_pid, proc_start_ticks=None,
                    wrapper_start_ticks=_proc_start_ticks(wrapper_pid), started=time.time(),
                    boot_id=Path('/proc/sys/kernel/random/boot_id').read_text(encoding='utf-8').strip())
    worker = None
    interrupted = None

    def stop(sig, _frame):
        nonlocal interrupted
        interrupted = sig
        if worker is not None:
            worker.send_signal(sig)

    previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        _durable_json(running, identity, reserve=True)
        if interrupted is not None:
            _durable_json(receipt, {'launch_state': 'NOT_STARTED', 'launch_error': f'signal {interrupted}',
                                    'exit': None, 'end': time.time()})
            return 128 + interrupted
        command = [sys.executable, '-m', 'scripts.ph_stability_devices', 'worker', '--job-json', str(job_path)]
        try:
            worker = subprocess.Popen(command, cwd=ROOT)
        except OSError as exc:
            _durable_json(receipt, {'launch_state': 'NOT_STARTED', 'launch_error': repr(exc),
                                    'exit': None, 'end': time.time()})
            return 125
        try:
            identity.update(pid=worker.pid, proc_start_ticks=_proc_start_ticks(worker.pid))
            _durable_json(running, identity)
        finally:
            if interrupted is not None:
                worker.send_signal(interrupted)
            exit_code = worker.wait()
            _durable_json(receipt, {'launch_state': 'EXITED', 'exit': exit_code, 'end': time.time()})
        return 128 - exit_code if exit_code < 0 else exit_code
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='command', required=True)
    worker = subparsers.add_parser('worker')
    worker.add_argument('--job-json', type=Path, required=True)
    receipt = subparsers.add_parser('receipt')
    for name in ('job', 'receipt', 'running'):
        receipt.add_argument(name, type=Path)
    args = parser.parse_args(argv)
    if args.command == 'worker':
        run_worker(json.loads(args.job_json.read_text(encoding='utf-8')))
        return 0
    return execute_with_receipt(args.job, args.receipt, args.running)


if __name__ == '__main__':
    sys.exit(main())
