"""Prepare, schedule and audit the registered physical-GPU2 Trimer matrix."""

import argparse
from collections import defaultdict
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from scripts.chainwindow_trimer_fit_audit import binding, preflight, summarize
from scripts.chainwindow_trimer_fit_data import GEOMETRY, prepare_inputs
from scripts.chainwindow_trimer_fit_registry import (
    ARMS, EPOCHS, GPU, GPU_LOCK, GPU_UUID, MATERIALIZED, OUT, PLAN, ROOT, RUN, TASKS, read, sha, write,
)
from scripts.chainwindow_trimer_fit_worker import runtime_sources
from scripts.ph_stability import admissible, disk_bytes, environment, resource_sample
from src.training.glt_dual_runtime import require_tmux

GIB = 2**30
KEYS = ('epochs', 'attempted_updates', 'completed_updates', 'train_rows', 'validation_rows', 'test_rows')
WRAPPER = """
"$1" -B -m scripts.chainwindow_trimer_fit_worker "$2"
exit_code=$?
printf '%s\n' "$exit_code" > "$3.tmp"
mv -- "$3.tmp" "$3"
exit "$exit_code"
"""


def lock(path):
    handle = path.open('a')
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        handle.close()
        raise
    return handle


def source_snapshot():
    sources = runtime_sources()
    sources.update({f'scripts/{p.name}': sha(p) for p in (ROOT / 'scripts').glob('chainwindow_trimer_fit*.py')})
    path = OUT / 'source_snapshot.json'
    if path.exists():
        if read(path) != sources:
            raise ValueError('source snapshot changed between controller invocations')
        return
    for rel in sources:
        destination = OUT / 'source' / rel
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, destination)
        if sha(destination) != sources[rel]:
            raise ValueError('source changed during snapshot copy')
    write(path, sources)


def actual_gpu_processes():
    value = subprocess.check_output(
        ['nvidia-smi', '-i', str(GPU), '--query-compute-apps=gpu_uuid,pid,used_gpu_memory',
         '--format=csv,noheader,nounits'], text=True, timeout=10)
    entries = []
    for line in value.splitlines():
        uuid, pid, memory = map(str.strip, line.split(','))
        if uuid != GPU_UUID:
            raise ValueError('unexpected GPU compute process UUID')
        group = None
        try:
            group = os.getpgid(int(pid))
        except ProcessLookupError:
            pass
        entries.append(dict(pid=int(pid), group=group, used_memory_mib=int(memory)))
    return entries


def file_consumption(entry):
    path = Path(entry['output']) / 'consumption.json'
    return read(path) if path.exists() else {}


def inventory(entry):
    return Path(entry['folder']) / 'worker.exit'


class Controller:
    def __init__(self, reg, locks):
        self.reg = reg
        self.order = sorted(reg['units'], key=self.order_key)
        self.running = {}
        self.lock_fds = tuple(handle.fileno() for handle in locks)
        self.snapshots = OUT / 'jobs.json'
        self.status_path = OUT / 'status.json'
        self.registered_sha = sha(OUT / 'registration.json')
        self.input_sha = sha(MATERIALIZED / 'manifest.json')
        self.formal_binding = binding(reg)
        if self.snapshots.exists():
            self.ledger = read(self.snapshots)
            if (self.ledger['registration_sha256'], self.ledger['input_sha256']) != (
                    self.registered_sha, self.input_sha):
                raise ValueError('existing ledger binds different registration or input')
        else:
            self.ledger = dict(plan=PLAN, started=time.time(), registration_sha256=self.registered_sha,
                               input_sha256=self.input_sha, **self.formal_binding,
                               accepted=dict(ft={}, test={}), attempts=[])
        self.last_disk_at = 0.
        self.total_disk = None
        self.interrupt = False
        self.next_sample_at = 0.
        self.resource = {}
        self.inventory = []
        self.last_dispatch_at = 0.
        self.audit_started = False

    def order_key(self, unit_name):
        unit = self.reg['units'][unit_name]
        task = unit['task']
        # Start one inexpensive paired fold to establish observed memory use.
        pilot = (task, unit['fold']) == ('eea', 0)
        return (not pilot, -unit['updates'], TASKS.index(task), unit['fold'], ARMS.index(unit['arm']))

    def persist(self):
        write(self.snapshots, self.ledger)

    def launch(self, stage, unit):
        prior = sum((item['stage'], item['unit']) == (stage, unit) for item in self.ledger['attempts'])
        folder = OUT / stage / unit / f'attempt-{prior+1:02d}'
        folder.mkdir(parents=True, exist_ok=False)
        job_path = folder / 'job.json'
        write(job_path, dict(unit=unit, stage=stage, registration_sha256=self.registered_sha,
                             input_sha256=self.input_sha, **self.formal_binding))
        argv = ['bash', '-c', WRAPPER, 'chainwindow_trimer_worker', sys.executable, str(job_path),
                str(folder / 'worker.exit')]
        entry = dict(stage=stage, unit=unit, attempt=prior+1, started=time.time(),
                     folder=str(folder), output=str(folder / 'output'), argv=argv, pid=None,
                     physical_gpu=GPU, gpu_uuid=GPU_UUID, admission=self.resource)
        self.ledger['attempts'].append(entry)
        self.persist()
        with (folder / 'worker.log').open('xb', buffering=0) as log:
            process = subprocess.Popen(argv, cwd=ROOT, env=environment(), stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                       pass_fds=self.lock_fds)
        entry['pid'] = process.pid
        self.running[process.pid] = process
        self.last_dispatch_at = time.monotonic()
        self.persist()

    def accept(self, entry, code):
        entry['exit'] = code
        entry['ended'] = time.time()
        stats = file_consumption(entry)
        entry['consumption'] = stats
        if code != 0 or stats.get('status') != 'COMPLETE':
            self.persist()
            return
        unit_name, stage = entry['unit'], entry['stage']
        unit = self.reg['units'][unit_name]
        if (stats['unit'], stats['stage'], stats['physical_gpu'], stats['gpu_uuid']) != (
                unit_name, stage, GPU, GPU_UUID):
            raise ValueError('completed worker identity differs from dispatch')
        if stage == 'ft':
            if (stats['epochs'], stats['attempted_updates'], stats['completed_updates'],
                stats['train_rows'], stats['validation_rows']) != (
                    EPOCHS, unit['updates'], unit['updates'],
                    EPOCHS * unit['part_rows']['train'], EPOCHS * unit['part_rows']['validation']):
                raise ValueError('completed worker optimizer consumption differs from registration')
            artifact = Path(entry['output']) / 'best.pt'
        else:
            if stats['test_rows'] != unit['part_rows']['test']:
                raise ValueError('completed worker TEST consumption differs from registration')
            artifact = Path(entry['output']) / 'predictions.npz'
        record = dict(exit=code, output=entry['output'], started=stats['started'],
                      ended=stats['ended'], artifact=str(artifact), artifact_sha256=sha(artifact))
        self.ledger['accepted'][stage][unit_name] = record
        self.persist()

    def poll(self):
        for entry in self.ledger['attempts']:
            if 'exit' in entry:
                continue
            pid = entry['pid']
            process = self.running.get(pid)
            if process is None:
                # Both inherited flock descriptors are only available if any
                # previously launched wrapper and worker have exited.
                if not inventory(entry).is_file():
                    raise RuntimeError(f'no true-exit receipt for {entry["stage"]}/{entry["unit"]}')
                self.accept(entry, int(inventory(entry).read_text()))
                continue
            code = process.poll()
            if code is not None:
                if inventory(entry).is_file():
                    exact = int(inventory(entry).read_text())
                    if exact != code:
                        raise RuntimeError('wrapper wait and worker receipt differ')
                elif code >= 0:
                    raise RuntimeError('wrapper exited without worker receipt')
                self.accept(entry, code)
                del self.running[pid]

    def check_checkpoint_selection(self):
        selected = {}
        for unit, receipt in self.ledger['accepted']['ft'].items():
            folder = Path(receipt['output'])
            best = read(folder / 'best.json')
            reports = [json.loads(line) for line in (folder / 'history.jsonl').read_text().splitlines()]
            if [epoch['epoch'] for epoch in reports] != list(range(1, EPOCHS+1)):
                raise ValueError(f'{unit}: recorded epoch inventory differs')
            expected = min(reports, key=lambda entry: entry['validation']['rmse'])
            if best['epoch'] != expected['epoch'] or best['validation'] != expected['validation']:
                raise ValueError(f'{unit}: checkpoint was not the earliest strict minimum')
            expected_identity = dict(plan=PLAN, schema=self.reg['schema'], registration_sha256=self.registered_sha,
                                     input_sha256=self.input_sha, unit=self.reg['units'][unit],
                                     parent_sha256=self.reg['parent']['sha256'])
            if (sha(folder / 'best.pt') != receipt['artifact_sha256'] or best['identity'] != expected_identity or
                    best['estimator'] != 'BEST'):
                raise ValueError(f'{unit}: BEST SHA or identity differs before formal freeze')
            selected[unit] = dict(artifact=str(folder / 'best.pt'), sha256=receipt['artifact_sha256'],
                                  epoch=best['epoch'], scaler=best['scaler'], accepted_at=receipt['ended'])
        if selected.keys() != self.reg['units'].keys():
            raise ValueError('full formal TEST freeze requires all 70 eligible BEST')
        for unit in selected:
            arm, unit_suffix = unit.split('/', 1)
            if arm == ARMS[0] and selected[unit]['scaler'] != selected[f'{ARMS[1]}/{unit_suffix}']['scaler']:
                raise ValueError(f'{unit}: paired arms have different training scaler')
        return selected

    def freeze(self):
        path = OUT / 'frozen.json'
        if path.exists():
            frozen = read(path)
            if (frozen['registration_sha256'], frozen['input_sha256']) != (self.registered_sha, self.input_sha):
                raise ValueError('existing formal freeze binds different registration or input')
            return
        if self.ledger['accepted']['test']:
            raise ValueError('TEST cannot precede global BEST freeze')
        selected = self.check_checkpoint_selection()
        write(path, dict(plan=PLAN, time=time.time(), registration_sha256=self.registered_sha,
                         input_sha256=self.input_sha, units=selected))

    def consumption(self):
        by_stage = defaultdict(lambda: dict.fromkeys(KEYS, 0))
        for attempt in self.ledger['attempts']:
            for key, count in file_consumption(attempt).items():
                if key in KEYS:
                    if type(count) is not int or count < 0:
                        raise ValueError(f'worker reported invalid cumulative consumption: {key}')
                    by_stage[attempt['stage']][key] += count
        b = self.reg['budget']
        ft = by_stage['ft']
        if (ft['attempted_updates'] > b['updates'] or ft['completed_updates'] > b['updates'] or
            ft['epochs'] > b['epochs'] or ft['train_rows'] > b['train_rows'] or
            ft['validation_rows'] > b['validation_rows'] or by_stage['test']['test_rows'] > b['test_rows']):
            raise ValueError('cumulative execution exceeds registered budget')
        return dict(by_stage)

    def sample(self):
        self.resource = resource_sample(OUT, OUT)
        self.inventory = actual_gpu_processes()
        if time.monotonic() - self.last_disk_at >= 1800 or self.total_disk is None:
            self.total_disk = disk_bytes()
            self.last_disk_at = time.monotonic()
            sample = dict(self.resource, active=len(self.running), disk_bytes_logs_results=self.total_disk,
                          disk_review_required=self.total_disk > 300_000_000_000)
            with (OUT / 'resources.jsonl').open('a') as stream:
                stream.write(json.dumps(sample) + '\n')

    def dispatch(self, phase):
        if not admissible(self.resource, phase) or len(self.running) >= self.reg['device']['max_ft_test']:
            return
        if time.monotonic() - self.last_dispatch_at < 7:
            return
        own_groups = set(self.running)
        if (any(app['group'] not in own_groups for app in self.inventory) or
                self.resource['gpu_utilization_pct'] > 30 and not self.running):
            return
        # Start the first two established-size FT jobs before filling the card.
        # Subsequent launches leave measured per-process reserved memory plus headroom.
        if len(self.running) >= 2 and any(not self.ledger['accepted'][phase].get(
                f'{arm}/eea/fold0') for arm in ARMS):
            return
        observed = max((entry.get('consumption', {}).get('peak_cuda_reserved_bytes', 0)
                        for entry in self.ledger['attempts'] if entry['stage'] == phase), default=0)
        reserve = max(12 * GIB, int(observed * 1.35) + 2 * GIB)
        if self.resource['gpu_free'] < reserve:
            return
        attempted = {entry['unit'] for entry in self.ledger['attempts'] if entry['stage'] == phase}
        pending = next((unit for unit in self.order if unit not in attempted), None)
        if pending is not None:
            self.launch(phase, pending)

    def status(self, state, phase, reason=None):
        write(self.status_path, dict(plan=PLAN, phase=phase, status=state, time=time.time(),
                                     started=self.ledger['started'], pid=os.getpid(),
                                     complete={stage: len(scope) for stage, scope in self.ledger['accepted'].items()},
                                     expected=dict(pt=0, ft=70, test=70),
                                     running=[dict(pid=entry['pid'], unit=entry['unit'], stage=entry['stage'],
                                                   consumption=file_consumption(entry))
                                              for entry in self.ledger['attempts'] if entry['pid'] in self.running],
                                     resources=self.resource, compute_apps=self.inventory,
                                     budget_consumed=self.consumption(), disk_bytes_logs_results=self.total_disk,
                                     disk_review_required=(self.total_disk or 0) > 300_000_000_000,
                                     reason=reason, independent_review='PENDING'))

    def run(self):
        self.persist()
        signal.signal(signal.SIGTERM, self.request_stop)
        signal.signal(signal.SIGINT, self.request_stop)
        while True:
            self.poll()
            self.sample()
            if self.interrupt:
                for process in self.running.values():
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                if not self.running:
                    self.status('STOPPED', 'stop', 'controller received stop signal')
                    return 1
            elif any(entry.get('exit', 0) != 0 or
                     'exit' in entry and entry.get('consumption', {}).get('status') != 'COMPLETE'
                     for entry in self.ledger['attempts']):
                self.status('DRAINING' if self.running else 'FAILED', 'worker_failure',
                            'worker exit or its completed consumption did not validate')
                if not self.running:
                    return 1
            else:
                phase = 'ft' if len(self.ledger['accepted']['ft']) < 70 else 'test'
                if phase == 'test':
                    self.freeze()
                if len(self.ledger['accepted']['test']) == 70:
                    self.status('AUDITING', 'formal_audit')
                    summarize()
                    self.status('COMPLETE', 'formal_audit')
                    return 0
                self.dispatch(phase)
                self.status('RUNNING' if self.running else 'WAITING_FOR_RESOURCES', phase)
            time.sleep(3)

    def request_stop(self, _signum, _frame):
        self.interrupt = True


def execute():
    require_tmux()
    with lock(OUT / 'writer.lock') as writer:
        if not MATERIALIZED.exists():
            write(OUT / 'status.json', dict(plan=PLAN, status='PREPARING_INPUTS', time=time.time(), pid=os.getpid()))
            prepare_inputs()
        if not (OUT / 'preflight.json').is_file():
            preflight()
        reg = read(OUT / 'registration.json')
        receipt = read(OUT / 'preflight.json')
        if ((receipt['registration_sha256'], receipt['inputs_sha256'], receipt['formal_registration_sha256']) != (
                sha(OUT / 'registration.json'), sha(MATERIALIZED / 'manifest.json'),
                binding(reg)['formal_registration_sha256']) or not receipt['passed']):
            raise ValueError('successful CPU preflight does not bind current inputs and registration')
        source_snapshot()
        while True:
            try:
                device = lock(GPU_LOCK)
                break
            except BlockingIOError:
                write(OUT / 'status.json', dict(plan=PLAN, status='WAITING_FOR_GPU2_LOCK', time=time.time(),
                                               pid=os.getpid()))
                time.sleep(10)
        with device:
            return Controller(reg, (writer, device)).run()


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('command', choices=('prepare', 'preflight', 'run', 'summary'))
    args = cli.parse_args()
    try:
        if args.command == 'prepare':
            prepare_inputs()
        elif args.command == 'preflight':
            preflight()
        elif args.command == 'summary':
            summarize()
        else:
            sys.exit(execute())
    except Exception:
        if args.command == 'run':
            write(OUT / 'controller_failed.json', dict(time=time.time(), error=__import__('traceback').format_exc()))
        raise
