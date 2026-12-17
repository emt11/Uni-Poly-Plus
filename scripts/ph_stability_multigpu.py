"""Continue the r2 scientific matrix with one four-GPU scheduler."""
import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from scripts import ph_stability as base
from scripts import ph_stability_reduced as reduced
from scripts import ph_stability_devices as devices

ROOT = base.ROOT
PARENT = ROOT / 'results/ua3d_ph_stability_20261210'
LEGACY = PARENT / 'r1'
OUT = PARENT / 'r3'
LOGS = ROOT / 'logs/ua3d_ph_stability_20261210/r3'


def registration(cohort, fingerprints):
    saved = base.read_json(LEGACY / reduced.REGISTRY)
    scientific = reduced.registration(cohort, fingerprints)
    if any(saved.get(k) != value for k, value in scientific.items()):
        raise ValueError('original scientific registration differs')
    reg = {k: v for k, v in saved.items() if k not in ('physical_gpu', 'gpu_uuid', 'concurrent_workers')}
    return dict(reg, matrix_revision='r3', scientific_revision='r2', physical_gpus=list(devices.GPU_UUIDS),
                gpu_uuids={str(k): v for k, v in devices.GPU_UUIDS.items()}, log_dir=str(LOGS),
                predecessor_registration_sha256=base.sha256(LEGACY / reduced.REGISTRY),
                per_gpu_limits={'pt': 2, 'ft_or_test': 4}, independent_single_device_jobs=True,
                placement={u['id']: devices.assigned_gpu(u) for stage in base.STAGES for u in reg['units'][stage]})


def read_process(pid):
    path = Path('/proc') / str(pid)
    stat = (path / 'stat').read_text().rsplit(')', 1)[1].split()
    return {'pid': pid, 'parent': int(stat[1]), 'session': int(stat[3]), 'tick': int(stat[19]),
            'argv': [os.fsdecode(a) for a in (path / 'cmdline').read_bytes().split(b'\0') if a],
            'cwd': str((path / 'cwd').resolve())}


def holds_lease(proc, lock):
    """Check the predecessor's actual flock FD, not just an open file or PID."""
    try:
        if read_process(proc['pid'])['tick'] != proc['tick']:
            return False
        folder = Path('/proc') / str(proc['pid'])
        for fd in (folder / 'fd').iterdir():
            try:
                if fd.resolve() == lock and 'FLOCK  ADVISORY  WRITE' in (folder / 'fdinfo' / fd.name).read_text():
                    return True
            except FileNotFoundError:
                continue
    except (FileNotFoundError, ProcessLookupError):
        return False
    return False


def identities(legacy, jobs):
    status = base.read_json(legacy / 'status.json')['running']
    current = next(a for a in jobs['attempts'] if a['id'] == status['id'] and a.get('exit') is None)
    wrapper = read_process(status['wrapper_pid'])
    worker = read_process(base.read_json(Path(current['running']))['pid'])
    owner = read_process(wrapper['parent'])
    handover = base.read_json(legacy / reduced.HANDOVER)
    waiter = read_process(handover['successor_pid'])
    if (worker['argv'] != current['worker_command'] or wrapper['argv'] != current['wrapper_command']
            or worker['parent'] != wrapper['pid'] or worker['session'] != wrapper['session']
            or wrapper['session'] == owner['session'] or wrapper['pid'] != wrapper['session']
            or not holds_lease(wrapper, base.GPU_LOCK) or handover['state'] != 'WAITING_FOR_ORIGINAL_WRITER'
            or current['id'] != 'pt/A/pt142' or any(p['cwd'] != str(ROOT) for p in (owner, waiter, worker, wrapper))):
        raise ValueError('legacy worker or control ownership changed')
    for p, module in ((owner, 'scripts.ph_stability'), (waiter, 'scripts.ph_stability_reduced')):
        argv = p['argv']
        if argv[argv.index('-m')+1:argv.index('-m')+3] != [module, 'run'] or argv[argv.index('--out')+1] != str(legacy):
            raise ValueError('unexpected legacy scheduler identity')
    return {'owner': owner, 'waiter': waiter, 'worker': worker, 'wrapper': wrapper, 'unit': current['id']}


def retire_process(proc, sig, receipt_path, expected_code):
    """Signal only the verified scheduler PID, never its tmux session or training worker."""
    if not receipt_path.exists():
        # System Python provides Linux pidfds. The MTS Python was built without their os bindings.
        check = """
import json, os, signal, sys
from pathlib import Path
p=json.loads(sys.argv[1])
s=int(sys.argv[2])
fd=os.pidfd_open(p['pid'])
d=Path('/proc')/str(p['pid'])
assert int((d/'stat').read_text().rsplit(')',1)[1].split()[19]) == p['tick']
assert (d/'cmdline').read_bytes().split(b'\\0')[:-1] == [os.fsencode(i) for i in p['argv']]
assert str((d/'cwd').resolve()) == p['cwd']
status=dict(x.split(':',1) for x in (d/'status').read_text().splitlines() if ':' in x)
assert not any(int(status[k],16) & (1 << (s-1)) for k in ('SigCgt','SigIgn','SigBlk'))
signal.pidfd_send_signal(fd,s)
"""
        subprocess.run(['/usr/bin/python3', '-I', '-c', check, json.dumps(proc), str(int(sig))], check=True)
    for _ in range(100):
        if receipt_path.exists():
            code = int(receipt_path.read_text().strip())
            if code != expected_code:
                raise ValueError(f'unexpected control exit {code} for {proc["pid"]}')
            return code
        time.sleep(.1)
    raise RuntimeError(f'no shell exit receipt for predecessor {proc["pid"]}')


@contextmanager
def transfer_lease(legacy_wrapper):
    """The inherited worker holds the shared lease until the kernel grants it to r3."""
    with base.GPU_LOCK.open('a') as handle:
        guardian = None
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            # The waiter and every new receipt wrapper inherit the SAME open file description.
            # A controller exit cannot cancel the queued lease transfer while workers survive.
            fd = handle.fileno()
            command = 'import fcntl,sys; fcntl.flock(int(sys.argv[1]), fcntl.LOCK_EX)'
            guardian = subprocess.Popen([sys.executable, '-c', command, str(fd)],
                                        pass_fds=(fd,), start_new_session=True, cwd=ROOT)

        def admission():
            if guardian is None or guardian.poll() == 0:
                return True
            if guardian.returncode is not None:
                raise RuntimeError(f'lease transfer process exited {guardian.returncode}')
            return holds_lease(legacy_wrapper, base.GPU_LOCK)

        yield handle.fileno(), admission


def atomic_keep(path, content):
    if path.is_file():
        if base.read_json(path) != content:
            raise ValueError(f'conflicting retained record {path}')
    else:
        base.write_json(path, content)


def verify_inherited_sources(jobs):
    for accepted in jobs['accepted'].values():
        snapshot = LEGACY / 'source_snapshot' / accepted['source_snapshot']
        files = base.read_json(snapshot / 'source.json')['files']
        for name in jobs['runtime_source_sets'][accepted['runtime_source_set']]:
            if base.sha256(ROOT / name) != files[name] or base.sha256(snapshot / name) != files[name]:
                raise ValueError(f'inherited scientific worker source differs: {name}')


def run(cohort, inputs):
    from scripts.ph_stability_pool import run_pool

    base.require_tmux()
    if OUT.resolve() != OUT or LOGS.resolve() != LOGS:
        raise ValueError('r3 output paths cannot be redirected')
    OUT.mkdir(exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    reg = registration(cohort, inputs)
    guard = OUT / 'handover.json'
    with ExitStack() as stack:
        writer = stack.enter_context(base.lock(OUT / 'writer.lock'))
        samples = devices.resource_samples(OUT, LOGS)
        if any(samples[g]['uuid'] != uuid for g, uuid in devices.GPU_UUIDS.items()):
            raise ValueError('physical card swap before handover')
        atomic_keep(OUT / 'registration.json', reg)
        old = base.read_json(LEGACY / 'registration.json')
        orig_logs = Path(old['log_dir'])
        if guard.exists():
            h = base.read_json(guard)
        else:
            jobs = base.read_json(LEGACY / 'jobs.json')
            reduced.validate_prior(LEGACY, reduced.registration(cohort, inputs), old, jobs)
            verify_inherited_sources(jobs)
            base.load_cache(Path(old['target_cache']['path']), verify=True)
            ids = identities(LEGACY, jobs)
            h = dict(state='PREPARED', time=time.time(), original_start=reg['started'], predecessor=ids,
                     inherited_worker_pid=ids['worker']['pid'], inherited_wrapper_pid=ids['wrapper']['pid'],
                     r3_registration_sha256=base.sha256(OUT / 'registration.json'))
            base.write_json(guard, h)
        if h['r3_registration_sha256'] != base.sha256(OUT / 'registration.json'):
            raise ValueError('r3 handover no longer matches registration')
        ids = h['predecessor']
        lease, lease_ok = stack.enter_context(transfer_lease(ids['wrapper']))
        if h['state'] != 'ACTIVE':
            if not lease_ok():
                raise RuntimeError('global scheduler lock has an unrelated owner')
            h['successor_exit'] = retire_process(ids['waiter'], signal.SIGTERM, orig_logs/'controller.r2.exit', 143)
            h['original_controller_exit'] = retire_process(ids['owner'], signal.SIGHUP, orig_logs/'controller.exit', 129)
            if read_process(ids['worker']['pid'])['tick'] != ids['worker']['tick'] or not holds_lease(ids['wrapper'], base.GPU_LOCK):
                raise RuntimeError('legacy worker continuity failed')
            jobs = base.read_json(LEGACY / 'jobs.json')
            reduced.validate_prior(LEGACY, reduced.registration(cohort, inputs), old, jobs)
            for a in jobs['attempts']:
                a['inherited'] = True
                folder = LEGACY / 'source_snapshot' / a['source_snapshot']
                dest = OUT / 'source_snapshot' / folder.name
                if not dest.exists():
                    shutil.copytree(folder, dest)
                if a['id'] == ids['unit']:
                    a['pid'] = ids['wrapper']['pid']
            atomic_keep(OUT / 'inherited.json', jobs)
            atomic_keep(OUT / 'jobs.json', jobs)
            h.update(state='ACTIVE', activated=time.time(), controller_pid=os.getpid(),
                     legacy_jobs_sha256=base.sha256(LEGACY/'jobs.json'),
                     inherited_sha256=base.sha256(OUT/'inherited.json'))
            base.write_json(guard, h)
        waiter_lock = stack.enter_context(base.lock(LEGACY/'successor.r2.lock'))
        if base.sha256(OUT/'inherited.json') != h['inherited_sha256']:
            raise ValueError('inherited job inventory changed')
        initial = base.read_json(OUT / 'inherited.json')
        return run_pool(OUT, LOGS, reg, cohort, Path(old['target_cache']['path']), initial, LEGACY,
                        (writer, waiter_lock, lease), lease_ok=lease_ok)


def summary(cohort, inputs):
    reg = registration(cohort, inputs)
    if base.read_json(OUT/'registration.json') != reg:
        raise ValueError('r3 formal registry mismatch')
    result = base.formal_summary(OUT, reg, base.read_json(OUT/'jobs.json'), cohort,
                                 analyze_scores=reduced.evaluation.analyze)
    return dict(result, matrix_revision='r3', scientific_revision='r2')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('run', 'plan', 'summary'))
    args = parser.parse_args()
    cohort, inputs = base.load_cohort(ROOT)
    if args.command == 'run':
        return run(cohort, inputs)
    if args.command == 'summary':
        print(json.dumps(summary(cohort, inputs), ensure_ascii=False, indent=2, allow_nan=False))
    else:
        reg = registration(cohort, inputs)
        print(json.dumps({k: reg[k] for k in ('matrix_revision', 'budget', 'physical_gpus', 'per_gpu_limits')}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
