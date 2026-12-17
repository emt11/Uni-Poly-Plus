"""Single-writer PH-stability scheduler for the registered multi-device revision."""

from collections import Counter
from copy import deepcopy
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time

from scripts import ph_stability as base
from scripts import ph_stability_devices as devices
from scripts import ph_stability_reduced_eval as evaluation


STAGE_LIMIT = {'pt': 2, 'ft': 4, 'test': 4}
POLL_SECONDS = 5
PT_WARMUP_SECONDS = 60
ROOT = base.ROOT
ENTRY_SOURCES = base.ENTRY_SOURCES | {
    'scripts/ph_stability_devices.py', 'scripts/ph_stability_multigpu.py', 'scripts/ph_stability_pool.py',
    'scripts/ph_stability_reduced_eval.py',
}
REQUEST_FIELDS = {'expected', 'parent_id', 'physical_gpu', 'gpu_uuid'}


def process_identity(pid):
    """Read a live process's non-reusable start identity and exact invocation."""
    if type(pid) is not int or pid <= 0:
        return None
    path = Path('/proc') / str(pid)
    try:
        stat = (path / 'stat').read_text().rsplit(') ', 1)[1].split()
        if stat[0] == 'Z':
            return None
        return {'pid': pid, 'start_ticks': int(stat[19]), 'ppid': int(stat[1]),
                'cwd': str((path / 'cwd').resolve(strict=True)),
                'command': [os.fsdecode(arg) for arg in (path / 'cmdline').read_bytes().split(b'\0')[:-1]]}
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return None


def _boot_id():
    return Path('/proc/sys/kernel/random/boot_id').read_text().strip()


def _same_process(identity, command, cwd):
    return identity is not None and identity['command'] == command and identity['cwd'] == cwd


def memory_reservation(unit):
    if unit['stage'] == 'pt':
        return (40 if unit['arm'] == 'A' else 16) * base.GIB
    return (8 if unit['arm'] == 'A' else 6) * base.GIB


def admission(unit, sample, active, all_active, now):
    """Use sampled headroom and reserve memory for workers still initializing."""
    stage = unit['stage']
    if len(active) >= STAGE_LIMIT[stage]:
        return False
    if (sample['host_available'] < (32 + 2 * len(all_active)) * base.GIB or
            sample['cpu_load_1m'] >= .8 * sample['cpu_count'] or sample['io_full_avg10'] >= 10 or
            sample['disk_free'] < 32 * base.GIB or sample['shm_free'] < 128 * 1024**2):
        return False
    if stage == 'pt' and any(now - attempt['start'] < PT_WARMUP_SECONDS or
                             state.get('completed_updates', 0) < 1 for attempt, state in active):
        return False
    unsettled = sum(memory_reservation(attempt) for attempt, state in active
                    if now - attempt['start'] < 15 or not state)
    return sample['gpu_free'] >= memory_reservation(unit) + unsettled


def loader_workers(stage, sample, active):
    if stage != 'pt' or sample['io_full_avg10'] >= 2 or sample['shm_free'] < 512 * 1024**2:
        return 0
    cpu_free = sample['cpu_count'] - math.ceil(sample['cpu_load_1m']) - 2 * len(active) - 2
    return min(2, max(0, cpu_free))


class Pool:
    def __init__(self, out, logs, registered, cohort, cache, initial_jobs, legacy_out, locked_fds, lease_ok):
        self.out, self.logs, self.cache = out, logs, cache
        self.registered, self.cohort = registered, cohort
        self.legacy_out, self.locked_fds, self.lease_ok = legacy_out, locked_fds, lease_ok
        self.cards = tuple(registered['physical_gpus'])
        self.started = registered['started']
        self.boot_id = _boot_id()
        self.jobs_path = out / 'jobs.json'
        self.jobs = base.read_json(self.jobs_path) if self.jobs_path.exists() else deepcopy(initial_jobs)
        self.units = {unit['id']: unit for stage in base.STAGES for unit in registered['units'][stage]}
        self.attempts = {attempt['id']: attempt for attempt in self.jobs['attempts']}
        self.active = {key: a for key, a in self.attempts.items() if 'end' not in a}
        self.children = {}
        self.states = {}
        self.resources = {}
        self.cache_ready = None
        self.cache_checked = False
        self.frozen = None
        self.failure = None
        self.interrupted = None
        self.unknown = set()
        self.signalled = set()
        self.last_report = 0.0
        self.last_disk_bytes = None
        self.disk_review = None
        self.source = base.source_snapshot(out)
        self.source_files = self.snapshot_files(self.source)
        self.active_sources = ENTRY_SOURCES & self.source_files.keys()
        self.validate_inventory(initial_jobs)
        self.verify_sources(self.active_sources)
        self.persist()

    def snapshot_files(self, key):
        spec = base.read_json(self.out / 'source_snapshot' / key / 'source.json')
        return spec['files']

    def verify_sources(self, paths, snapshot=None):
        original = self.source_files if snapshot is None or snapshot == self.source else self.snapshot_files(snapshot)
        for name in paths:
            if (name not in original or name not in self.source_files or
                    self.source_files[name] != original[name] or base.sha256(ROOT / name) != original[name]):
                raise ValueError(f'worker source differs from the campaign snapshot: {name}')

    def validate_inventory(self, initial):
        if (self.registered['plan'], self.registered['matrix_revision'], self.jobs['plan']) != (base.PLAN, 'r3', base.PLAN):
            raise ValueError('r3 registration and cumulative ledger identity mismatch')
        if not self.cards or len(self.cards) != len(set(self.cards)) or set(self.cards) - devices.GPU_UUIDS.keys():
            raise ValueError('invalid physical card registration')
        if self.registered['gpu_uuids'] != {str(card): devices.GPU_UUIDS[card] for card in self.cards}:
            raise ValueError('registered physical UUID inventory differs from the device adapter')
        if self.registered['placement'] != {key: devices.assigned_gpu(u) for key, u in self.units.items()}:
            raise ValueError('registered physical placement differs from the device adapter')
        for stage in base.STAGES:
            group = self.registered['units'][stage]
            budget = {'units': len(group), **{k: sum(a['expected'].get(k, 0) for a in group) for k in base.COUNTERS}}
            if self.registered['budget'][stage] != budget or any(a['stage'] != stage for a in group):
                raise ValueError(f'{stage} units and counters differ from registration')
        if len(self.units) != sum(map(len, self.registered['units'].values())):
            raise ValueError('duplicate registered unit')
        if len(self.attempts) != len(self.jobs['attempts']) or not self.jobs['accepted'].keys() <= self.attempts.keys():
            raise ValueError('inconsistent job inventory or duplicate attempt')
        for attempt in initial['attempts']:
            current = self.attempts.get(attempt['id'], {})
            for key in ('id', 'attempt', 'stage', 'output', 'job_path', 'receipt', 'start', 'physical_gpu',
                        'gpu_uuid', 'source_snapshot', 'inherited'):
                if current.get(key) != attempt.get(key):
                    raise ValueError(f'inherited attempt changed: {attempt["id"]}')
        for key, row in initial['accepted'].items():
            if self.jobs['accepted'].get(key) != row:
                raise ValueError(f'inherited successfully completed endpoint changed: {key}')

        for a in self.jobs['attempts']:
            unit = self.units.get(a['id'])
            if unit is None or a['stage'] != unit['stage'] or a['attempt'] != 1:
                raise ValueError(f'unknown or repeated r3 attempt: {a["id"]}')
            inherited = a.get('inherited') or Path(a['output']).is_relative_to(self.legacy_out)
            gpu = base.GPU if inherited else devices.assigned_gpu(unit)
            if (a['physical_gpu'], a['gpu_uuid']) != (gpu, devices.GPU_UUIDS[gpu]) or gpu not in self.cards:
                raise ValueError(f'worker on a different physical card: {a["id"]}')
            self.verify_request(a, unit, inherited)
            accepted = self.jobs['accepted'].get(a['id'])
            if accepted:
                self.validate_accepted(a, unit, accepted)
            elif 'end' in a:
                self.failure = self.failure or f'{a["id"]}: retained terminal attempt; real exit={a.get("exit")}'
        self.validate_stages()

    def validate_stages(self):
        for stage_i, stage in enumerate(base.STAGES):
            attempts = [a for a in self.attempts.values() if a['stage'] == stage]
            if not attempts:
                continue
            prior = [unit['id'] for prior_stage in base.STAGES[:stage_i] for unit in self.registered['units'][prior_stage]]
            if any(key not in self.jobs['accepted'] for key in prior) or any(
                    self.jobs['accepted'][key]['end'] > min(a['start'] for a in attempts) for key in prior):
                raise ValueError(f'{stage} before the prior stage completed')
            if stage == 'test':
                frozen = base.read_json(self.out / 'frozen.json')
                ft = {unit['id']: self.jobs['accepted'][unit['id']] for unit in self.registered['units']['ft']}
                if frozen['plan'] != base.PLAN or frozen['units'] != ft or any(a['start'] <= frozen['time'] for a in attempts):
                    raise ValueError('existing formal TEST violates the global freeze')
        slots = Counter((a['stage'], a['physical_gpu']) for a in self.active.values())
        if any(count > STAGE_LIMIT[stage] for (stage, _), count in slots.items()) or len({s for s, _ in slots}) > 1:
            raise ValueError('existing active workers violate per-card or stage limits')

    def verify_request(self, attempt, unit, inherited):
        request_path = Path(attempt['job_path'])
        expected_root = self.legacy_out if inherited else self.out
        folder = expected_root / unit['id'] / f'attempt-{attempt["attempt"]:02d}'
        if (request_path != folder / 'job.json' or request_path.resolve() != request_path or
                Path(attempt['output']) != folder / 'output'):
            raise ValueError(f'{unit["id"]}: redirected job or output')
        request = base.read_json(request_path)
        if (request['output'] != attempt['output'] or
                any(request.get(key) != value for key, value in unit.items() if key not in REQUEST_FIELDS) or
                any(request.get(key) != attempt.get(key) for key in ('workers', 'prefetch_factor'))):
            raise ValueError(f'{unit["id"]}: job differs from its registered scientific unit')
        if not inherited and any(request.get(key) != attempt[key] for key in ('physical_gpu', 'gpu_uuid')):
            raise ValueError(f'{unit["id"]}: physical card differs from its worker request')
        parent_key = unit.get('parent_id')
        parent = self.jobs['accepted'].get(parent_key)
        if (parent_key is not None and parent is None) or (request['parent'], request['parent_sha256']) != (
                (None, None) if parent is None else (parent['artifact'], parent['sha256'])):
            raise ValueError(f'{unit["id"]}: job parent binding differs from the accepted checkpoint')

    def validate_state(self, attempt, unit, state):
        if state is None:
            return
        if (state.get('schema'), state.get('plan'), state.get('stage'), state.get('arm'),
                state.get('physical_gpu'), state.get('gpu_uuid')) != (
                'ua3d-ph-stability-worker-r1', base.PLAN, unit['stage'], unit['arm'],
                attempt['physical_gpu'], attempt['gpu_uuid']):
            raise ValueError(f'{unit["id"]}: worker consumption identity mismatch')
        for key in base.COUNTERS:
            value = state.get(key, 0)
            if type(value) is not int or not 0 <= value <= unit['expected'].get(key, 0):
                raise ValueError(f'{unit["id"]}: {key} exceeds the registered budget or schema')

    def validate_accepted(self, attempt, unit, accepted):
        artifact = Path(attempt['output']) / base.ARTIFACT[unit['stage']]
        receipt = base.read_json(Path(attempt['receipt']))
        if (attempt.get('exit'), accepted.get('exit'), receipt.get('exit'), receipt.get('launch_state')) != (0, 0, 0, 'EXITED'):
            raise ValueError(f'{unit["id"]}: successful endpoint lacks a true worker exit')
        if (any(accepted.get(k) != attempt.get(k) for k in ('attempt', 'stage', 'start', 'end', 'source_snapshot')) or
                attempt['end'] != receipt['end'] or accepted['artifact'] != str(artifact) or
                artifact.resolve() != artifact or base.sha256(artifact) != accepted['sha256']):
            raise ValueError(f'{unit["id"]}: successful checkpoint identity or SHA-256 mismatch')
        state = base.consume(attempt)
        self.verify_executed_config(attempt)
        self.validate_state(attempt, unit, state)
        base.validate_consumption(unit['stage'], state, unit['expected'])
        recorded = attempt['consumption']
        if any(state.get(k) != value for k, value in recorded.items()):
            raise ValueError(f'{unit["id"]}: stored consumption differs from worker output')
        paths = self.jobs['runtime_source_sets'][accepted['runtime_source_set']]
        if paths != state.get('runtime_source_paths'):
            raise ValueError(f'{unit["id"]}: runtime sources differ from successful worker state')
        if unit['stage'] == 'pt' and (accepted['pt_seed'] != unit['pt_seed'] or
                                      accepted['sample_order_sha256'] != state.get('sample_order_sha256')):
            raise ValueError(f'{unit["id"]}: successful PT seed or order differs')
        self.verify_sources(paths, attempt['source_snapshot'])
        self.active_sources.update(paths)

    def verify_executed_config(self, attempt):
        actual = base.read_json(Path(attempt['output']) / 'config.json')
        request = base.read_json(Path(attempt['job_path']))
        if actual != request:
            raise ValueError(f'{attempt["id"]}: worker config differs from its recorded request')

    def wrapper_identity(self, attempt):
        pid = attempt.get('pid')
        recorded = Path(attempt['running'])
        worker = base.read_json(recorded) if recorded.is_file() else {}
        if worker.get('boot_id', self.boot_id) != self.boot_id or attempt.get('boot_id', self.boot_id) != self.boot_id:
            return None
        if pid is not None and worker.get('wrapper_pid', pid) != pid:
            return None
        wrapper = process_identity(pid or worker.get('wrapper_pid'))
        if not _same_process(wrapper, attempt['wrapper_command'], attempt['cwd']):
            return None
        ticks = attempt.get('wrapper_start_ticks', worker.get('wrapper_start_ticks'))
        if ticks is not None and wrapper['start_ticks'] != ticks:
            return None
        if worker.get('pid') is not None:
            child = process_identity(worker['pid'])
            # A wrapper may be finishing the receipt immediately after its child exits.
            if child is not None and (not _same_process(child, attempt['worker_command'], attempt['cwd']) or
                    child['ppid'] != wrapper['pid'] or
                    child['start_ticks'] != worker.get('proc_start_ticks', child['start_ticks'])):
                return None
        if ticks is None and (not attempt.get('inherited') or worker.get('started', 0) < attempt['start']):
            return None
        return wrapper

    def persist(self):
        base.write_json(self.jobs_path, self.jobs)
        try:
            budget = base.accounting(self.jobs)
        except (ValueError, OSError) as exc:
            self.failure = self.failure or f'consumption ledger unresolved: {exc}'
            budget = {'status': 'UNRESOLVED', 'error': str(exc)}
        base.write_json(self.out / 'budget.json', budget)

    def check_disk(self):
        self.last_disk_bytes = base.disk_bytes()
        if self.last_disk_bytes <= base.DISK_LIMIT:
            self.disk_review = None
            return
        before = self.last_disk_bytes
        compressed = []
        for key, endpoint in self.jobs['accepted'].items():
            if endpoint['stage'] != 'ft':
                continue
            path = Path(self.attempts[key]['output']) / 'history.jsonl'
            if not path.is_relative_to(self.out) or path.resolve() != path or not path.is_file():
                continue
            digest = base.sha256(path)
            output = path.with_suffix('.jsonl.gz')
            pending = output.with_name(f'.{output.name}.{os.getpid()}.tmp')
            if output.resolve() != output:
                raise ValueError('redirected compressed validation history')
            if not output.exists():
                with path.open('rb') as source, pending.open('xb') as target:
                    with gzip.GzipFile(filename='', mode='wb', fileobj=target, mtime=0) as archive:
                        shutil.copyfileobj(source, archive)
                    target.flush()
                    os.fsync(target.fileno())
                os.replace(pending, output)
            with gzip.open(output, 'rb') as restored:
                if hashlib.file_digest(restored, 'sha256').hexdigest() != digest:
                    raise ValueError(f'compressed history differs from the original: {path}')
            original_bytes = path.stat().st_blocks * 512
            archived_bytes = output.stat().st_blocks * 512
            if archived_bytes >= original_bytes:
                output.unlink()
                continue
            entry = {'source': str(path), 'archive': str(output), 'sha256_uncompressed': digest,
                     'before_allocated_bytes': original_bytes, 'after_allocated_bytes': archived_bytes}
            with (self.out / 'disk_history_archive.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(entry) + '\n')
                stream.flush()
                os.fsync(stream.fileno())
            path.unlink()
            compressed.append(entry)
        self.last_disk_bytes = base.disk_bytes() if compressed else before
        self.disk_review = {'before': before, 'after': self.last_disk_bytes, 'histories_archived': len(compressed),
                            'retained': ['checkpoints', 'in-flight outputs', 'worker contracts and exits',
                                         'science audit and predictions', 'other campaigns']}

    def cache_available(self, unit):
        if unit['stage'] == 'pt' and unit['arm'] in ('A', 'B'):
            return True
        binding_path = self.out / 'cache_ready.json'
        if not (self.cache / 'manifest.json').is_file():
            exit_receipt = self.registered.get('target_cache', {}).get('exit_receipt')
            if binding_path.exists() or (exit_receipt and Path(exit_receipt).is_file()):
                raise ValueError('registered PH cache is unavailable after binding or builder exit')
            return False
        observed = base.load_cache(self.cache, verify=not self.cache_checked)
        if binding_path.exists():
            bound = base.read_json(binding_path)['cache']
            if bound != observed:
                raise ValueError('registered PH cache digest changed')
        else:
            base.write_json(binding_path, {'cache': observed, 'verified': time.time()})
        self.cache_checked = True
        self.cache_ready = observed
        return True

    def start(self, unit, gpu, sample):
        self.verify_sources(self.active_sources)
        folder = self.out / unit['id'] / 'attempt-01'
        log_dir = self.logs / unit['id'] / 'attempt-01'
        if folder.resolve() != folder or log_dir.resolve() != log_dir:
            raise ValueError('attempt path is redirected')
        folder.mkdir(parents=True)
        log_dir.mkdir(parents=True)
        parent = self.jobs['accepted'].get(unit.get('parent_id'))
        if parent is not None and base.sha256(Path(parent['artifact'])) != parent['sha256']:
            raise ValueError(f'{unit["id"]}: parent SHA-256 changed')
        if unit['stage'] == 'test' and parent != self.frozen['units'][unit['parent_id']]:
            raise ValueError(f'{unit["id"]}: parent differs from the global freeze')
        path, output = folder / 'job.json', folder / 'output'
        receipt, running, log = (log_dir / name for name in ('worker.exit.json', 'worker.running.json', 'worker.log'))
        workers = loader_workers(unit['stage'], sample, self.active)
        request = {k: v for k, v in unit.items() if k not in REQUEST_FIELDS}
        request.update(output=str(output), parent=parent['artifact'] if parent else None,
                       parent_sha256=parent['sha256'] if parent else None, physical_gpu=gpu,
                       gpu_uuid=devices.GPU_UUIDS[gpu], cache_dir=str(self.cache),
                       cache_manifest_sha256=self.cache_ready['manifest_sha256'] if self.cache_ready else None,
                       workers=workers, prefetch_factor=1 if workers else None)
        base.write_json(path, request)
        wrapper = [sys.executable, '-m', 'scripts.ph_stability_devices', 'receipt', str(path), str(receipt), str(running)]
        command = [sys.executable, '-m', 'scripts.ph_stability_devices', 'worker', '--job-json', str(path)]
        a = {'id': unit['id'], 'stage': unit['stage'], 'arm': unit['arm'], 'attempt': 1, 'output': str(output),
             'job_path': str(path), 'log': str(log), 'cwd': str(ROOT), 'worker_command': command,
             'wrapper_command': wrapper, 'running': str(running), 'receipt': str(receipt), 'start': time.time(),
             'physical_gpu': gpu, 'gpu_uuid': request['gpu_uuid'], 'source_snapshot': self.source,
             'workers': workers, 'prefetch_factor': request['prefetch_factor'], 'boot_id': self.boot_id,
             'resources_before_launch': sample}
        self.jobs['attempts'].append(a)
        self.attempts[a['id']] = self.active[a['id']] = a
        self.persist()
        try:
            with log.open('x', encoding='utf-8') as stream:
                child = subprocess.Popen(wrapper, cwd=ROOT, env=devices.environment(gpu), stdout=stream,
                                         stderr=subprocess.STDOUT, start_new_session=True, pass_fds=self.locked_fds)
        except OSError as exc:
            devices._durable_json(receipt, {'launch_state': 'NOT_STARTED', 'exit': None, 'end': time.time(),
                                            'launch_error': repr(exc)})
            self.finish(a)
            return
        self.children[a['id']] = child
        a['pid'] = child.pid
        identity = process_identity(child.pid)
        if identity is not None:
            a['wrapper_start_ticks'] = identity['start_ticks']
        self.persist()

    def finish(self, a):
        key = a['id']
        receipt = base.read_json(Path(a['receipt']))
        state, code = receipt.get('launch_state'), receipt.get('exit')
        if (not ((state == 'EXITED' and type(code) is int) or (state == 'NOT_STARTED' and code is None)) or
                receipt['end'] < a['start']):
            raise ValueError(f'{key}: malformed durable exit receipt')
        a.update({k: receipt[k] for k in ('launch_state', 'exit', 'end', 'launch_error') if k in receipt})
        self.active.pop(key, None)
        self.states.pop(key, None)
        self.unknown.discard(key)
        child = self.children.pop(key, None)
        if child is not None:
            child.poll()
        try:
            consumption = base.consume(a)
            a['consumption'] = None if consumption is None else {
                k: v for k, v in consumption.items() if k != 'runtime_source_paths'}
            if code != 0:
                self.failure = self.failure or f'{key}: real worker exit={code}, launch_state={state}'
                return
            unit = self.units[key]
            self.verify_request(a, unit, a.get('inherited') or Path(a['output']).is_relative_to(self.legacy_out))
            self.verify_executed_config(a)
            self.validate_state(a, unit, consumption)
            base.validate_consumption(unit['stage'], consumption, unit['expected'])
            paths = consumption.get('runtime_source_paths')
            if not isinstance(paths, list) or not paths or any(type(path) is not str for path in paths):
                raise ValueError(f'{key}: missing runtime source dependency set')
            self.verify_sources(paths, a['source_snapshot'])
            dep = hashlib.sha256(json.dumps(paths).encode()).hexdigest()
            artifact = Path(a['output']) / base.ARTIFACT[unit['stage']]
            if not artifact.is_file() or not artifact.stat().st_size or artifact.resolve() != artifact:
                raise ValueError(f'{key}: missing, redirected or empty worker artifact')
            if unit['stage'] == 'test':
                base.prediction_scores(artifact, self.cohort[unit['task']], unit['fold'])
            item = {'stage': unit['stage'], 'start': a['start'], 'end': a['end'], 'exit': code, 'attempt': a['attempt'],
                    'artifact': str(artifact), 'sha256': base.sha256(artifact), 'runtime_source_set': dep,
                    'source_snapshot': a['source_snapshot'], 'physical_gpu': a['physical_gpu'], 'gpu_uuid': a['gpu_uuid']}
            if unit['stage'] == 'pt':
                digest = consumption.get('sample_order_sha256', '')
                if len(digest) != 64 or any(char not in '0123456789abcdef' for char in digest):
                    raise ValueError(f'{key}: invalid paired PT sample-order SHA-256')
                if any(v['sample_order_sha256'] != digest for v in self.jobs['accepted'].values()
                       if v['stage'] == 'pt' and v['pt_seed'] == unit['pt_seed']):
                    raise ValueError(f'{key}: same-seed PT did not consume the paired sample order')
                item.update(pt_seed=unit['pt_seed'], sample_order_sha256=digest)
            self.jobs['runtime_source_sets'][dep] = paths
            self.active_sources.update(paths)
            self.jobs['accepted'][key] = item
        finally:
            self.persist()

    def stop_worker(self, a, sig):
        if a['id'] in self.signalled:
            return
        identity = self.wrapper_identity(a)
        if identity is not None:
            try:
                os.kill(identity['pid'], sig)
            except ProcessLookupError:
                pass
            self.signalled.add(a['id'])

    def reap(self):
        for key, a in list(self.active.items()):
            try:
                if Path(a['receipt']).is_file():
                    self.finish(a)
                    continue
                child = self.children.get(key)
                if ((child is None and self.wrapper_identity(a) is None) or
                        (child is not None and child.poll() is not None)):
                    if Path(a['receipt']).is_file():
                        self.finish(a)
                        continue
                    raise RuntimeError(f'{key}: unresolved worker ownership or durable exit')
                state = base.consume(a)
                self.states[key] = state or {}
                self.validate_state(a, self.units[key], state)
                if self.interrupted is not None:
                    self.stop_worker(a, self.interrupted)
            except Exception as exc:
                self.failure = self.failure or str(exc)
                if key not in self.active:
                    continue
                if self.wrapper_identity(a) is None:
                    self.unknown.add(key)
                    continue
                self.stop_worker(a, signal.SIGTERM)

    def status(self, stage, status, *, report=False):
        running = []
        for key, a in self.active.items():
            path = Path(a['running'])
            running.append({'id': key, 'attempt': a['attempt'], 'stage': a['stage'],
                            'physical_gpu': a['physical_gpu'], 'gpu_uuid': a['gpu_uuid'], 'start': a['start'],
                            'wrapper_pid': a.get('pid'), 'worker': base.read_json(path) if path.is_file() else None,
                            'consumption': self.states.get(key), 'log': a['log'], 'inherited': a.get('inherited', False)})
        data = {'plan': base.PLAN, 'matrix_revision': 'r3', 'started': self.started, 'time': time.time(),
                'status': status, 'phase': stage, 'complete': dict(Counter(v['stage'] for v in self.jobs['accepted'].values())),
                'physical_gpus': list(self.cards), 'resources': self.resources, 'running_jobs': running,
                'reason': self.failure, 'unresolved_attempts': sorted(self.unknown), 'source_snapshot': self.source,
                'disk_bytes_logs_results': self.last_disk_bytes, 'disk_threshold': base.DISK_LIMIT,
                'disk_review': self.disk_review,
                'target_cache': str(self.cache), 'target_cache_binding': self.cache_ready,
                'formal_status': 'COMPLETE' if status == 'COMPLETE' else '未完成/不可比较', 'independent_review': 'PENDING'}
        base.write_json(self.out / 'status.json', data)
        if report:
            self.last_report = data['time']
            with (self.out / 'monitor.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(data, ensure_ascii=False, allow_nan=False) + '\n')
            print(f"{status} phase={stage} complete={data['complete']} active={len(running)} "
                  f"disk_bytes={self.last_disk_bytes}", flush=True)

    def summarize(self):
        summary = base.formal_summary(self.out, self.registered, self.jobs, self.cohort,
                                      analyze_scores=evaluation.analyze)
        return dict(summary, matrix_revision='r3')

    def dispatch(self, stage):
        if not self.lease_ok():
            return 'WAIT_DISPATCH_LEASE'
        if not self.resources:
            return 'WAIT_RESOURCES'
        queued = [u for u in self.registered['units'][stage] if u['id'] not in self.attempts]
        if not queued:
            return 'GPU_RUNNING'
        waiting_cache = False
        for gpu in self.cards:
            active = [(a, self.states.get(key, {})) for key, a in self.active.items() if a['physical_gpu'] == gpu]
            for unit in queued:
                if devices.assigned_gpu(unit) != gpu:
                    continue
                if not self.cache_available(unit):
                    waiting_cache = True
                    continue
                sample = self.resources[gpu]
                if admission(unit, sample, active, self.active, time.time()) and self.lease_ok():
                    self.start(unit, gpu, sample)
                break
        return 'GPU_RUNNING' if self.active else 'WAIT_PH_CACHE' if waiting_cache else 'WAIT_RESOURCES'

    def run(self):
        def interrupt(sig, _frame):
            self.interrupted = sig

        old_signals = {sig: signal.signal(sig, interrupt) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            while True:
                self.reap()
                stage = next((stage for stage in base.STAGES if any(
                    u['id'] not in self.jobs['accepted'] for u in self.registered['units'][stage])), None)
                if stage is None and not self.failure and self.interrupted is None:
                    result = self.summarize()
                    result_path = self.out / 'results.json'
                    if result_path.exists():
                        if base.read_json(result_path) != result:
                            raise ValueError('existing formal result differs from the audit')
                    else:
                        base.write_json(result_path, result)
                    report_path = self.out / 'report.md'
                    report_text = evaluation.render_report(result)
                    if report_path.exists():
                        if report_path.read_text(encoding='utf-8') != report_text:
                            raise ValueError('existing formal report differs from the audit')
                    else:
                        with report_path.open('x', encoding='utf-8') as stream:
                            stream.write(report_text)
                    self.status('formal_audit', 'COMPLETE', report=True)
                    return 0
                stage = stage or 'formal_audit'
                report = time.time() - self.last_report >= base.REPORT_SECONDS
                spool = 'DRAINING'
                if not self.failure and self.interrupted is None:
                    try:
                        self.resources = devices.resource_samples(self.out, self.logs)
                        for gpu in self.cards:
                            if (self.resources[gpu]['physical_gpu'], self.resources[gpu]['uuid']) != (gpu, devices.GPU_UUIDS[gpu]):
                                raise ValueError(f'GPU {gpu} UUID mismatch during polling')
                        if report:
                            self.check_disk()
                        if stage == 'test' and self.frozen is None:
                            self.frozen = base.freeze_inventory(self.out, self.registered, self.jobs)
                            spool = 'FROZEN'
                        else:
                            spool = self.dispatch(stage)
                    except Exception as exc:
                        self.failure = str(exc)
                if self.failure or self.interrupted is not None:
                    if not self.active.keys() - self.unknown:
                        self.status(stage, 'STOPPED', report=True)
                        return 128 + self.interrupted if self.interrupted is not None else 1
                    spool = 'DRAINING'
                if report:
                    self.persist()
                    if stage != 'formal_audit':
                        base.write_json(self.out / 'results.partial.json', self.summarize())
                self.status(stage, spool, report=report)
                time.sleep(POLL_SECONDS)
        finally:
            for sig, handler in old_signals.items():
                signal.signal(sig, handler)


def run_pool(out, logs, registered, cohort, cache, initial_jobs, legacy_out, locked_fds, *, lease_ok=lambda: True):
    """Run under the caller's writer and GPU dispatch leases, including inherited PT."""
    return Pool(out, logs, registered, cohort, cache, initial_jobs, legacy_out, locked_fds, lease_ok).run()
