"""Run fresh BASE on the registered devices after the 28-item screen."""
from src.training import seed_policy
import argparse
import fcntl
from itertools import groupby
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import time

from scripts.opt_io_guard import identity, io_full_avg10
from scripts.periodic_opt_device import PARALLEL_SELECTOR, PHYSICAL, PHYSICAL_GPUS, PT_GPU_SELECTOR, RESOURCE_KEY, SELECTOR, UUID, UUIDS, fold_slots_per_gpu, gpu
from scripts.run_ua3d_base_ptmid_r1 import read, write

from scripts.base_retrain_paths import ROOT, REL, OUT, LOG, RUN_ID
CAMPAIGN = ROOT/'results/ua3d_optimization_20261124'
TASKS = ('eea', 'egb', 'egc', 'ei', 'eps', 'nc', 'xc')
BOOT_ID = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
GIB = 2**30
ACK_TIMEOUT = 60
CHILD_START = '''
import os
import sys

fd = int(sys.argv[1])
start = os.read(fd, 1)
os.close(fd)
if start != b"1":
    sys.exit(125)
os.execv(sys.argv[2], sys.argv[2:])
'''


def units():
    yield 'prepare', 'scripts.opt_base_retrain', ['prepare'], False
    yield 'pretrain', 'scripts.opt_base_retrain_pt', [], True
    for phase in ('fit', 'test'):
        if phase == 'test':
            yield 'freeze', 'scripts.opt_base_retrain_audit', ['freeze'], False
        for task in TASKS:
            for fold in range(5):
                yield f'{phase}_{task}_{fold}', 'scripts.opt_base_retrain_fold', [phase, task, str(fold)], True
    yield 'audit', 'scripts.opt_base_retrain_audit', ['audit'], False


def phase_devices(phase):
    if phase in ('pretrain', 'fit', 'test'):
        return PHYSICAL_GPUS
    return ()


def resource_sample(devices):
    available = next(v for v in Path('/proc/meminfo').read_text().splitlines() if v.startswith('MemAvailable:'))
    pressure = next(v for v in Path('/proc/pressure/io').read_text().splitlines() if v.startswith('full '))
    inventory = {}
    for card in devices:
        try:
            inventory[f'gpu{card}'] = gpu(card)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            inventory[f'gpu{card}'] = dict(error=str(error))
    return dict(time=time.time(), memory_kib=int(available.split()[1]), load1=os.getloadavg()[0],
                cpu_count=len(os.sched_getaffinity(0)), io_full=float(pressure.split()[1].split('=')[1]),
                disk_free=shutil.disk_usage(ROOT).free, **inventory)


def admissible(s, gpu_bytes, devices=None):
    devices = PHYSICAL_GPUS if devices is None else devices
    return (s['memory_kib'] >= 32*2**20 and s['load1'] <= .8*s['cpu_count'] and s['io_full'] < 10
            and all(s[f'gpu{card}'].get('free', -1) >= gpu_bytes for card in devices)
            and s['disk_free'] >= 32*2**30)


def append_record(path, record):
    with path.open('a') as stream:
        stream.write(json.dumps(record, allow_nan=False)+'\n')


def command_for(registered, devices=None):
    name, module, arguments, cuda = registered
    if devices is None:
        devices = PHYSICAL_GPUS if name == 'pretrain' else (PHYSICAL,) if cuda else ()
    spec = dict(command=[sys.executable, '-u', '-m', module, *arguments], cwd=str(ROOT),
                gpu=devices[0] if devices else None)
    if len(devices) > 1:
        spec['gpus'] = list(devices)
    return spec


def verify_command(spec, registered, *, completed=False):
    name, _, _, cuda = registered
    primary = spec['gpu']
    devices = tuple(spec.get('gpus', [primary] if primary is not None else []))
    if cuda:
        if not devices or any(type(card) is not int or str(card) not in UUIDS for card in devices):
            raise ValueError('BASE worker device identity')
        if name == 'pretrain':
            valid = devices in ((0, 3), (0, 1, 2, 3), (primary,)) if completed else devices == PHYSICAL_GPUS
        else:
            valid = len(devices) == 1 and (completed or primary in phase_devices(name.split('_', 1)[0]))
        if not valid:
            raise ValueError('BASE worker device placement')
    elif devices:
        raise ValueError('CPU BASE worker has a GPU assignment')
    expected = command_for(registered, devices)
    if any(spec.get(key) != value for key, value in expected.items()):
        raise ValueError('BASE worker command identity')
    return devices


def write_exit(name, code, log=None):
    receipt = (log or LOG)/f'{name}.exit'
    temp = receipt.with_suffix('.exit.tmp')
    temp.write_text(f'{code}\n')
    # Publish a complete receipt and never replace a previously published exit.
    os.link(temp, receipt)
    temp.unlink()


def run_worker(name):
    registered = next((v for v in units() if v[0] == name), None)
    if registered is None:
        raise ValueError('unregistered BASE worker')
    spec = read(LOG/f'{name}.command.json')
    devices = verify_command(spec, registered)
    cuda = registered[3]
    data_parallel = len(devices) > 1 and os.environ.get('UNI_OPT_DATA_PARALLEL') == '1'
    return supervise(name, spec, devices, cuda, LOG, data_parallel)


def supervise(name, spec, devices, cuda, log, data_parallel, *, deterministic=False):
    env = os.environ.copy()
    # Use r6 process defaults and preserve them in the receipt and numerical record.
    for key in ('CUBLAS_WORKSPACE_CONFIG', 'PYTHONHASHSEED', 'UNI_OPT_ITEM', PT_GPU_SELECTOR):
        env.pop(key, None)
    settings = dict(CUDA_VISIBLE_DEVICES=','.join(map(str, devices)), CUDA_DEVICE_ORDER='PCI_BUS_ID',
                    WORLD_SIZE='1', OMP_NUM_THREADS='2' if cuda else '1', MKL_NUM_THREADS='2' if cuda else '1',
                    OPENBLAS_NUM_THREADS='2' if cuda else '1', NUMEXPR_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    settings[SELECTOR] = str(devices[0] if devices else PHYSICAL)
    settings['UNI_OPT_DATA_PARALLEL'] = '1' if data_parallel else '0'
    settings[PARALLEL_SELECTOR] = '1' if len(devices) > 1 and not data_parallel else '0'
    if devices:
        settings['UNI_OPT_MONITORED_GPUS'] = settings['CUDA_VISIBLE_DEVICES']
    if len(devices) > 1:
        settings[PT_GPU_SELECTOR] = settings['CUDA_VISIBLE_DEVICES']
    if seed_policy.ordinary():
        settings['PYTHONHASHSEED'] = seed_policy.hash_seed()
    if deterministic:
        from scripts.run_ua3d_base_ptmid_r1 import environment
        configured = environment(False)
        settings.update({k: configured[k] for k in ('CUBLAS_WORKSPACE_CONFIG', 'PYTHONHASHSEED')})
    env.update(settings)
    def interrupt(sig, _frame):
        raise InterruptedError(f'BASE worker wrapper interrupted by signal {sig}')
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGHUP, interrupt)
    with (log/f'{name}.log').open('x') as stream:
        path = log/f'{name}.job.json'
        wrapper = os.getpid()
        uuids = [UUIDS[str(card)] for card in devices]
        job = dict(name=name, start=time.time(), pid=None, pid_start=None, env=settings, boot_id=BOOT_ID,
                   physical_gpu=devices[0] if cuda else None, physical_gpus=list(devices),
                   physical_gpu_uuid=uuids[0] if cuda else None, physical_gpu_uuids=uuids,
                   wrapper=wrapper, wrapper_start=identity(wrapper))
        write(path, job)
        child = None
        high = low = 0
        paused = False
        try:
            # Persist the PID before allowing the child to exec its registered command.
            reader, writer = os.pipe()
            try:
                child = subprocess.Popen([sys.executable, '-c', CHILD_START, str(reader), *spec['command']],
                                         cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                         start_new_session=True, pass_fds=(reader,))
                job.update(pid=child.pid, pid_start=identity(child.pid), start=time.time())
                write(path, job)
                os.write(writer, b'1')
            finally:
                os.close(reader)
                os.close(writer)
            while True:
                try:
                    return child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
                pressure = io_full_avg10()
                high = high+1 if pressure >= 25 else 0
                low = low+1 if pressure < 8 else 0
                if child.poll() is None and ((not paused and high >= 3) or (paused and low >= 6)):
                    paused = not paused
                    try:
                        os.killpg(child.pid, signal.SIGSTOP if paused else signal.SIGCONT)
                    except ProcessLookupError:
                        continue
                    append_record(log/f'{name}.load_events.jsonl',
                                  dict(name=name, pid=child.pid, paused=paused, time=time.time(), io_full=pressure))
        finally:
            if child is not None and child.poll() is None:
                try:
                    if paused:
                        os.killpg(child.pid, signal.SIGCONT)
                    os.killpg(child.pid, signal.SIGTERM)
                    child.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                except ProcessLookupError:
                    child.wait()
            job.update(end=time.time(), exit=child.returncode if child is not None else None)
            write(path, job)
            if child is not None:
                write_exit(name, child.returncode, log)


def base_windows():
    listing = subprocess.check_output(['tmux', 'list-panes', '-s', '-t', 'Uni-Poly',
                                       '-F', '#{pane_dead} #{window_name}'], text=True, timeout=10)
    return {line[2:] for line in listing.splitlines() if line.startswith('0 ')}


def launch_unit(registered, sample, *, devices=None):
    name = registered[0]
    spec = LOG/f'{name}.command.json'
    if spec.exists():
        # A controller might have stopped after writing the command and before dispatching it.
        recorded = verify_command(read(spec), registered)
        if devices is not None and recorded != devices:
            raise ValueError('BASE admission differs from previously recorded placement')
    else:
        write(spec, dict(**command_for(registered, devices), admitted=sample))
    pt_devices = ','.join(map(str, PHYSICAL_GPUS))
    data_parallel = os.environ.get('UNI_OPT_DATA_PARALLEL') == '1'
    policy_env = [f"{seed_policy.ENV}={os.environ.get(seed_policy.ENV, '')}"]
    if seed_policy.ordinary():
        policy_env.append(f'PYTHONHASHSEED={seed_policy.hash_seed()}')
    command = ['env', *policy_env, 'CUDA_VISIBLE_DEVICES=', f'UNI_BASE_RUN_ID={RUN_ID}', f'{SELECTOR}={PHYSICAL}',
               f'UNI_OPT_DATA_PARALLEL={int(data_parallel)}',
               f'{PARALLEL_SELECTOR}={int(len(PHYSICAL_GPUS) > 1 and not data_parallel)}', f'{PT_GPU_SELECTOR}={pt_devices}',
               f'UNI_OPT_MONITORED_GPUS={pt_devices}',
               sys.executable, '-u', '-m',
               'scripts.opt_base_retrain_queue', 'worker', name]
    subprocess.run(['tmux', 'new-window', '-d', '-t', 'Uni-Poly:', '-n', 'BASE-'+name,
                    '-c', str(ROOT), shlex.join(command)], check=True, timeout=10)
    append_record(LOG/'dispatch.jsonl', dict(name=name, time=time.time(), admitted=sample))


def process_alive(job, pid_key, tick_key):
    return (job.get('boot_id') == BOOT_ID and job.get(tick_key) is not None
            and identity(job[pid_key]) == job[tick_key])


def observe_job(name, dispatched, log=None):
    log = log or LOG
    path = log/f'{name}.job.json'
    receipt = log/f'{name}.exit'
    job = read(path) if path.exists() else None
    if job is None:
        if receipt.exists() or time.time()-dispatched > ACK_TIMEOUT:
            raise RuntimeError(f'BASE worker did not acknowledge {name}; exit unknown')
        return None, None, None
    if job['name'] != name:
        raise ValueError(f'BASE worker identity mismatch: {name}')
    wrapper_alive = process_alive(job, 'wrapper', 'wrapper_start')
    if 'end' not in job and not wrapper_alive:
        # The wrapper may have exited just after the first journal read.
        job = read(path)
    if 'end' in job:
        code = job['exit']
        if code is None or job['start'] > job['end']:
            raise RuntimeError(f'BASE child did not record a process exit: {name}')
        if not receipt.exists() and not wrapper_alive:
            # Recover the exact wait() status if the wrapper died between its two writes.
            write_exit(name, code, log)
        if receipt.exists():
            if int(receipt.read_text()) != code:
                raise ValueError(f'BASE exit receipt mismatch: {name}')
            return job, code, None
    if wrapper_alive:
        return job, None, None
    if process_alive(job, 'pid', 'pid_start'):
        return job, None, f'BASE wrapper lost with child still active: {name}'
    raise RuntimeError(f'BASE worker disappeared; exit unknown: {name}')


def consumption_for(name):
    if name.startswith(('fit_', 'test_')):
        phase, task, fold = name.split('_')
        path = OUT/phase/task/f'fold{fold}'/'consumption.json'
    else:
        path = OUT/name/'consumption.json'
    return read(path) if path.is_file() else None


def publish(state):
    write(OUT/'status.json', state)
    slot_file = LOG/'last_report_slot.json'
    slot = int((state['time']-21*60)//1800)
    last = read(slot_file) if slot_file.is_file() else {}
    marker = dict(slot=slot, phase=state['phase'], status=state['status'])
    if marker != last:
        append_record(LOG/'progress.jsonl', state)
        write(slot_file, marker)


def candidate_devices(phase, current, dispatch_counts=None):
    if phase == 'pretrain':
        return [(phase_devices(phase), 24*GIB)]
    if phase not in ('fit', 'test'):
        return [((), 0)]
    candidates = []
    for card in phase_devices(phase):
        active = [entry for entry in current if card in entry['physical_gpus']]
        if len(active) >= fold_slots_per_gpu():
            continue
        if phase == 'fit' and any(
                (entry['consumption'] or {}).get('completed_updates', 0) == 0
                or entry['consumption'].get('pid') != (entry['worker'] or {}).get('pid')
                for entry in active):
            continue
        # TEST peers may still be loading their frozen weights.
        reserve = 12 * (1 + (len(active) if phase == 'test' else 0)) * GIB
        candidates.append((len(active), (dispatch_counts or {}).get(card, 0), (card,), reserve))
    return [(devices, reserve) for _, _, devices, reserve in sorted(candidates)]


def run_phase(phase, registered):
    phase_cards = phase_devices(phase)
    limit = fold_slots_per_gpu()*len(phase_cards) if phase in ('fit', 'test') else 1
    if phase in ('fit', 'test'):
        limit = int(os.environ.get(f'UNI_OPT_{phase.upper()}_SLOTS', str(limit)))
        if not 1 <= limit <= fold_slots_per_gpu()*len(phase_cards):
            raise ValueError(f'invalid BASE {phase} concurrency')
    dispatch_counts = {}
    placement = dict(physical_gpu=PHYSICAL, gpu_uuid=UUID, physical_gpus=list(phase_cards),
                     gpu_uuids=[UUIDS[str(card)] for card in phase_cards])
    pending = {}
    running = {}
    finished = set()
    windows = base_windows()
    for unit in registered:
        name = unit[0]
        spec = LOG/f'{name}.command.json'
        evidence = any((LOG/f'{name}.{suffix}').exists() for suffix in ('log', 'job.json', 'exit'))
        if evidence or 'BASE-'+name in windows:
            # An existing receipt can refer to the former physical card. Let a live
            # historical worker drain before dispatching work under the new route.
            devices = verify_command(read(spec), unit, completed=True)
            running[name] = time.time(), devices
            for device in devices:
                dispatch_counts[device] = dispatch_counts.get(device, 0) + 1
        else:
            pending[name] = unit

    reason = None
    sample = None
    while pending or running:
        current = []
        for name, (dispatched, devices) in list(running.items()):
            try:
                job, code, error = observe_job(name, dispatched)
            except (OSError, RuntimeError, ValueError, KeyError) as exc:
                reason = reason or str(exc)
                if 'BASE-'+name not in base_windows():
                    del running[name]
                continue
            if code is None:
                reason = reason or error
                try:
                    consumption = consumption_for(name)
                except (OSError, ValueError) as exc:
                    reason = reason or f'{name} consumption unreadable: {exc}'
                    consumption = None
                current.append(dict(name=name, worker=job, consumption=consumption, physical_gpus=list(devices)))
                continue
            del running[name]
            if code != 0:
                reason = reason or f'BASE job {name} exited {code}'
            else:
                finished.add(name)

        next_job = next(iter(pending), None)
        status = 'DRAINING' if reason else 'RUNNING'
        if reason and not running:
            publish(dict(status='STOPPED', phase=phase, time=time.time(), reason=reason, running=[],
                         completed=len(finished), total=len(registered), concurrency_limit=limit,
                         resources=sample, **placement))
            raise RuntimeError(reason)
        if not reason and next_job is None and not running:
            return
        if not reason:
            try:
                candidates = []
                if (next_job is not None and len(running) < limit
                        and all(set(devices) <= set(phase_cards) for _, devices in running.values())):
                    candidates = candidate_devices(phase, current, dispatch_counts)
                    spec = LOG/f'{next_job}.command.json'
                    if spec.exists():
                        recorded = verify_command(read(spec), pending[next_job])
                        candidates = [candidate for candidate in candidates if candidate[0] == recorded]
                eligible = bool(candidates)
                if eligible or sample is None or time.time()-sample['time'] >= 5:
                    sample = resource_sample(phase_cards)
                    append_record(LOG/'resources.jsonl', dict(phase=phase, **sample))
                if eligible:
                    unit = pending[next_job]
                    devices = next((route for route, reserve in candidates if admissible(sample, reserve, route)), None)
                    if devices is not None:
                        running[next_job] = time.time(), devices
                        del pending[next_job]
                        current.append(dict(name=next_job, worker=None, consumption=None, physical_gpus=list(devices)))
                        launch_unit(unit, sample, devices=devices)
                        for device in devices:
                            dispatch_counts[device] = dispatch_counts.get(device, 0) + 1
                        next_job = next(iter(pending), None)
                    else:
                        status = 'WAITING_FOR_RESOURCES'
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                reason = str(exc)
                status = 'DRAINING'
        publish(dict(status=status, phase=phase, time=time.time(), reason=reason,
                     next_job=next_job, running=current, completed=len(finished), total=len(registered),
                     concurrency_limit=limit, resources=sample, **placement))
        time.sleep(1 if phase in ('fit', 'test') and running and status == 'RUNNING' else 5)


def validate_recovery_order(phases):
    later_phase_recorded = False
    for phase, registered in reversed(phases):
        if later_phase_recorded:
            for name, *_ in registered:
                _, code, _ = observe_job(name, 0)
                if code != 0:
                    raise RuntimeError(f'BASE {phase} incomplete before later recorded work: {name}')
        elif any((LOG/f'{unit[0]}.command.json').exists() for unit in registered):
            later_phase_recorded = True


def run_queue():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('BASE controller must start without a visible GPU')
    session = subprocess.check_output(['tmux', 'display-message', '-p', '#S'], text=True).strip()
    if session != 'Uni-Poly':
        raise RuntimeError('BASE controller requires tmux Uni-Poly')
    LOG.mkdir(parents=True, exist_ok=True)
    CAMPAIGN.mkdir(parents=True, exist_ok=True)
    with (LOG/'handoff.lock').open('a') as pending:
        fcntl.flock(pending, fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not RUN_ID:
            last_audit = CAMPAIGN/'28/r1/audit.json'
            last_log = ROOT/'logs/ua3d_optimization_20261124/28/r1'
            print('Waiting for all 28 formal item audits and real controller exits.', flush=True)
            while not (last_audit.is_file() and read(last_audit)['exit'] == 0 and
                       any(f.read_text().strip() == '0' for f in last_log.glob('controller*.exit'))):
                time.sleep(30)
        # The 28-item serial dispatcher releases this same lock when its last controller exits.
        with (CAMPAIGN/'gpu_controller.lock').open('a') as owner:
            fcntl.flock(owner, fcntl.LOCK_EX)
            if not RUN_ID:
                from scripts.opt_base_retrain import require_completed_screen
                require_completed_screen()
            OUT.mkdir(parents=True, exist_ok=True)
            phases = [(phase, list(group))
                      for phase, group in groupby(units(), key=lambda unit: unit[0].split('_', 1)[0])]
            validate_recovery_order(phases)
            for phase, group in phases:
                run_phase(phase, group)
            report = read(OUT/'results.json')
            publish(dict(status='COMPLETE', phase='complete', time=time.time(), reference_macro=report['reference_macro'],
                         independent_review='PENDING'))
        if not RUN_ID:
            from scripts.opt_combo_handoff import run_after_base
            run_after_base()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('follow', 'standalone', 'worker'))
    parser.add_argument('name', nargs='?')
    args = parser.parse_args()
    if args.action == 'worker':
        raise SystemExit(run_worker(args.name))
    if (args.action == 'standalone') != bool(RUN_ID):
        parser.error('use scripts.retained_model BASE train --run-id ID for a standalone run, or follow for the historical campaign')
    run_queue()
