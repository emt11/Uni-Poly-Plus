"""CPU-only checks for the r3 dispatcher and durable worker reconciliation."""

from collections import Counter
import gzip
from pathlib import Path

import pytest

from scripts import ph_stability as base
from scripts import ph_stability_pool as scheduler


def _sample(card, *, free=48, shm=2, io=0):
    return {'physical_gpu': card, 'uuid': scheduler.devices.GPU_UUIDS[card], 'gpu_free': free * base.GIB,
            'host_available': 180 * base.GIB, 'cpu_load_1m': 5, 'cpu_count': 56,
            'io_full_avg10': io, 'disk_free': 500 * base.GIB, 'shm_free': shm * base.GIB}


def test_admission_caps_memory_warmup_shared_memory_and_io():
    pt = {'stage': 'pt', 'arm': 'C'}
    active = ({**pt, 'start': 100}, {'completed_updates': 5})
    assert not scheduler.admission(pt, _sample(1), [active], [active], 159)
    assert not scheduler.admission(pt, _sample(1, free=15), [active], [active], 161)
    assert not scheduler.admission(pt, _sample(1), [active] * 2, [active] * 2, 161)
    assert scheduler.admission(pt, _sample(1), [active], [active], 161)
    assert not scheduler.admission(pt, _sample(1), [(active[0], {})], [active], 161)
    assert not scheduler.admission(pt, _sample(1, shm=.05), [], [], 161)
    assert not scheduler.admission(pt, _sample(1, io=10), [], [], 161)
    assert scheduler.loader_workers('pt', _sample(1), []) == 2
    assert scheduler.loader_workers('pt', _sample(1, shm=.25), []) == 0
    assert scheduler.loader_workers('pt', _sample(1, io=3), []) == 0
    assert scheduler.loader_workers('ft', _sample(1), []) == 0
    ft = {'stage': 'ft', 'arm': 'A'}
    running = ({**ft, 'start': 100}, {'epochs': 3})
    assert scheduler.admission(ft, _sample(2), [running] * 3, [running] * 3, 161)
    assert not scheduler.admission(ft, _sample(2), [running] * 4, [running] * 4, 161)


def _registration():
    pts = [{'id': f'pt/{arm}/pt{seed}', 'stage': 'pt', 'arm': arm, 'pt_seed': seed,
            'expected': {'attempted_updates': 5, 'completed_updates': 5}}
           for arm, seed in [('A', 142), ('A', 242), ('C', 42), ('D', 42), ('E', 42), ('C', 142)]]
    downstream = {'ft': [], 'test': []}
    # Distinct synthetic variants use the same exact paper task/fold placement.
    for ordinal in range(5):
        suffix = f'A03/pt242/ft42/eea/fold0/fixture{ordinal}'
        config = {'arm': 'A', 'variant': 'A03', 'pt_seed': 242, 'ft_root': 42, 'ft_seed': 42,
                  'task': 'eea', 'fold': 0, 'dropout': .3}
        downstream['ft'].append({'id': f'ft/{suffix}', 'stage': 'ft', 'parent_id': 'pt/A/pt242', **config,
                                 'expected': {'epochs': 70, 'attempted_updates': 5, 'completed_updates': 5}})
        downstream['test'].append({'id': f'test/{suffix}', 'stage': 'test', 'parent_id': f'ft/{suffix}', **config,
                                   'expected': {'test_rows': 7}})
    units = {'pt': pts, **downstream}
    budget = {s: {'units': len(items), **{k: sum(u['expected'].get(k, 0) for u in items) for k in base.COUNTERS}}
              for s, items in units.items()}
    return {'plan': base.PLAN, 'matrix_revision': 'r3', 'physical_gpus': list(scheduler.devices.GPU_UUIDS),
            'gpu_uuids': {str(gpu): uuid for gpu, uuid in scheduler.devices.GPU_UUIDS.items()},
            'placement': {u['id']: scheduler.devices.assigned_gpu(u) for items in units.values() for u in items},
            'started': 4.0, 'units': units, 'budget': budget}


@pytest.fixture
def rig(tmp_path, monkeypatch):
    paths = out, logs, cache, predecessor = tuple(tmp_path / name for name in ('out', 'logs', 'cache', 'predecessor'))
    for path in paths:
        path.mkdir()
    (cache / 'manifest.json').touch()
    registered = _registration()
    jobs = {'plan': base.PLAN, 'attempts': [], 'accepted': {}, 'runtime_source_sets': {}}
    deps = ['scripts/ph_stability_worker.py']
    source_folder = out / 'source_snapshot' / 'verified-source'
    source_folder.mkdir(parents=True)
    base.write_json(source_folder / 'source.json', {'files': {name: base.sha256(base.ROOT / name) for name in deps}})
    state = {'time': 100.0, 'launches': [], 'workers': {}, 'peak': Counter(), 'cache_checks': []}
    monkeypatch.setattr(base, 'source_snapshot', lambda _: source_folder.name)
    monkeypatch.setattr(scheduler, 'process_identity', lambda _: None)
    monkeypatch.setattr(scheduler.time, 'time', lambda: state['time'])
    monkeypatch.setattr(scheduler.time, 'sleep', lambda delta: state.update(time=state['time'] + delta))
    monkeypatch.setattr(base, 'disk_bytes', lambda: base.DISK_LIMIT - 100)
    monkeypatch.setattr(scheduler.devices, 'resource_samples', lambda *_: {
        gpu: _sample(gpu) for gpu in scheduler.devices.GPU_UUIDS})
    monkeypatch.setattr(base, 'prediction_scores', lambda *_: {'r2': .8, 'rmse': .1, 'mae': .1, 'rows': 7})

    def load_cache(path, *, verify):
        state['cache_checks'].append(verify)
        return {'path': str(path), 'manifest_sha256': '9' * 64}

    monkeypatch.setattr(base, 'load_cache', load_cache)
    monkeypatch.setattr(scheduler.evaluation, 'analyze', lambda *_: {'formal_status': 'COMPLETE'})
    monkeypatch.setattr(scheduler.evaluation, 'render_report', lambda _: 'formal done\n')
    all_units = {u['id']: u for group in registered['units'].values() for u in group}

    class Worker:
        def __init__(self, cli, **options):
            path, self.receipt, _ = map(Path, cli[-3:])
            self.request = base.read_json(path)
            self.unit = all_units[self.request['id']]
            self.gpu = self.request['physical_gpu']
            self.pid = 10 + len(state['launches'])
            stage, arm = self.unit['stage'], self.unit['arm']
            self.start = state['time']
            self.end = self.start + (125 if stage == 'pt' else 40)
            self.completed = False
            self.failed = state.get('failure') == self.unit['id']
            if self.failed:
                self.end = self.start + 5
            assert options['env']['CUDA_VISIBLE_DEVICES'] == scheduler.devices.GPU_UUIDS[self.gpu]
            assert cli[2:4] == ['scripts.ph_stability_devices', 'receipt']
            if stage == 'ft':
                assert all(u['id'] in base.read_json(out / 'jobs.json')['accepted'] for u in registered['units']['pt'])
            if stage == 'test':
                freeze = base.read_json(out / 'frozen.json')
                assert len(freeze['units']) == 5
                assert self.start > freeze['time']
                assert self.request['parent_sha256'] == freeze['units'][self.unit['parent_id']]['sha256']
            self.output = Path(self.request['output'])
            self.output.mkdir()
            base.write_json(self.output / 'config.json', self.request)
            self.consumption = {'schema': 'ua3d-ph-stability-worker-r1', 'status': 'RUNNING', 'plan': base.PLAN,
                                'stage': stage, 'arm': arm, 'physical_gpu': self.gpu, 'gpu_uuid': self.request['gpu_uuid'],
                                'completed_updates': 1 if stage == 'pt' else 0, 'runtime_source_paths': deps}
            base.write_json(self.output / 'consumption.json', self.consumption)
            state['launches'].append((self.unit['id'], self.gpu, self.start))
            state['workers'][self.pid] = self
            live = sum(w.gpu == self.gpu and w.unit['stage'] == stage and not w.completed
                       for w in state['workers'].values())
            state['peak'][stage, self.gpu] = max(state['peak'][stage, self.gpu], live)

        def poll(self):
            if state['time'] < self.end:
                return None
            code = -9 if self.failed else 0
            if not self.completed:
                self.completed = True
                if not self.failed:
                    self.consumption.update(self.unit['expected'], status='COMPLETE')
                    if self.unit['stage'] == 'pt':
                        self.consumption['sample_order_sha256'] = f'{self.unit["pt_seed"]:064x}'
                    (self.output / base.ARTIFACT[self.unit['stage']]).write_bytes(self.unit['id'].encode())
                base.write_json(self.output / 'consumption.json', self.consumption)
                base.write_json(self.receipt, {'launch_state': 'EXITED', 'exit': code, 'end': self.end})
            return 128 - code if code < 0 else code

    monkeypatch.setattr(scheduler.subprocess, 'Popen', Worker)
    cohort = {'eea': {}}
    return paths, registered, jobs, cohort, state, source_folder


def test_parallel_pool_reaches_limits_and_applies_terminal_stage_barriers(rig):
    (out, logs, cache, predecessor), registered, jobs, cohort, state, _ = rig
    assert scheduler.run_pool(out, logs, registered, cohort, cache, jobs, predecessor, ()) == 0
    observed = base.read_json(out / 'jobs.json')
    assert len(observed['accepted']) == 16
    assert state['peak']['pt', 1] == 2 and state['peak']['ft', 0] == state['peak']['test', 0] == 4
    for (stage, _), peak in state['peak'].items():
        assert peak <= scheduler.STAGE_LIMIT[stage]
    assert all('scripts.ph_stability_devices' in a['worker_command'] and 'worker' in a['worker_command']
               for a in observed['attempts'])
    launches = {unit: seconds for unit, _, seconds in state['launches']}
    assert launches['pt/D/pt42'] - launches['pt/C/pt42'] == scheduler.PT_WARMUP_SECONDS
    assert state['cache_checks'].count(True) == 1
    assert base.read_json(out / 'status.json')['status'] == 'COMPLETE'
    assert base.read_json(out / 'results.json')['matrix_revision'] == 'r3'
    assert base.read_json(out / 'budget.json')['test']['test_rows'] == 35
    count = len(state['launches'])
    assert scheduler.run_pool(out, logs, registered, cohort, cache, jobs, predecessor, ()) == 0
    assert len(state['launches']) == count


def test_failure_drains_other_devices_and_keeps_signed_exit(rig):
    (out, logs, cache, predecessor), registered, jobs, cohort, state, _ = rig
    state['failure'] = 'pt/C/pt42'
    assert scheduler.run_pool(out, logs, registered, cohort, cache, jobs, predecessor, ()) == 1
    assert len(state['launches']) == 4
    assert set(u.split('/')[0] for u, _, _ in state['launches']) == {'pt'}
    observed = base.read_json(out / 'jobs.json')
    failed = next(a for a in observed['attempts'] if a['id'] == state['failure'])
    assert failed['exit'] == -9 and base.read_json(Path(failed['receipt']))['exit'] == -9
    assert state['failure'] not in observed['accepted'] and len(observed['accepted']) == 3
    assert base.read_json(out / 'status.json')['status'] == 'STOPPED'
    assert not (out / 'frozen.json').exists()


def test_no_dispatch_without_trusted_lease(rig):
    (out, logs, cache, predecessor), registered, jobs, cohort, state, _ = rig
    pool = scheduler.Pool(out, logs, registered, cohort, cache, jobs, predecessor, (), lambda: False)
    pool.resources = scheduler.devices.resource_samples(out, logs)
    assert pool.dispatch('pt') == 'WAIT_DISPATCH_LEASE'
    assert not state['launches']


def test_disk_remediation_preserves_exact_closed_history_and_inflight(rig, monkeypatch):
    (out, logs, cache, predecessor), registered, jobs, cohort, _, _ = rig
    pool = scheduler.Pool(out, logs, registered, cohort, cache, jobs, predecessor, (), lambda: True)
    complete = out / 'closed'
    live = out / 'live'
    complete.mkdir()
    live.mkdir()
    content = b'{"epoch":1,"validation":{"rmse":1}}\n' * 10_000
    for path in (complete, live):
        (path / 'history.jsonl').write_bytes(content)
    (complete / 'best.pt').write_bytes(b'keep')
    pool.jobs['accepted']['closed'] = {'stage': 'ft'}
    pool.attempts['closed'] = {'output': str(complete)}
    monkeypatch.setattr(base, 'disk_bytes', lambda: base.DISK_LIMIT + 1)
    pool.check_disk()
    assert (complete / 'best.pt').read_bytes() == b'keep'
    assert (live / 'history.jsonl').read_bytes() == content
    assert not (complete / 'history.jsonl').exists()
    assert gzip.decompress((complete / 'history.jsonl.gz').read_bytes()) == content
    assert pool.disk_review['histories_archived'] == 1


@pytest.mark.parametrize('owner_matches', (True, False))
def test_inherited_wrapper_can_publish_true_receipt_without_old_controller(rig, monkeypatch, owner_matches):
    (out, logs, cache, predecessor), registered, jobs, cohort, state, snapshot = rig
    unit = registered['units']['pt'][0]
    folder = predecessor / unit['id'] / 'attempt-01'
    output = folder / 'output'
    output.mkdir(parents=True)
    request_path = folder / 'job.json'
    running, receipt = folder / 'running.json', folder / 'exit.json'
    request = {key: value for key, value in unit.items() if key != 'expected'}
    request.update(output=str(output), parent=None, parent_sha256=None, workers=4, prefetch_factor=1)
    base.write_json(request_path, request)
    base.write_json(output / 'config.json', request)
    wrapper_command = ['/legacy/python', '-m', 'scripts.ph_stability', '_worker_receipt', str(request_path)]
    worker_command = ['/legacy/python', '-m', base.WORKER, '--job-json', str(request_path)]
    base.write_json(running, {'pid': 74, 'started': 91.0})
    jobs['attempts'].append({'id': unit['id'], 'stage': 'pt', 'attempt': 1, 'output': str(output),
                             'job_path': str(request_path), 'running': str(running), 'receipt': str(receipt),
                             'log': str(folder / 'worker.log'), 'cwd': str(base.ROOT), 'pid': 73,
                             'wrapper_command': wrapper_command, 'worker_command': worker_command,
                             'start': 90.0, 'source_snapshot': snapshot.name, 'physical_gpu': 2,
                             'gpu_uuid': scheduler.devices.GPU_UUIDS[2], 'workers': 4, 'prefetch_factor': 1,
                             'inherited': True})
    observed = {'schema': 'ua3d-ph-stability-worker-r1', 'plan': base.PLAN, 'stage': 'pt', 'arm': 'A',
                'status': 'RUNNING', 'physical_gpu': 2, 'gpu_uuid': scheduler.devices.GPU_UUIDS[2],
                'completed_updates': 1}
    base.write_json(output / 'consumption.json', observed)
    witness = {73: {'pid': 73, 'cwd': str(base.ROOT), 'start_ticks': 501, 'ppid': 1,
                    'command': wrapper_command if owner_matches else ['/different/job']},
               74: {'pid': 74, 'cwd': str(base.ROOT), 'start_ticks': 502, 'ppid': 73, 'command': worker_command}}
    monkeypatch.setattr(scheduler, 'process_identity', witness.get)
    pool = scheduler.Pool(out, logs, registered, cohort, cache, jobs, predecessor, (), lambda: True)
    pool.reap()
    assert not state['launches']
    if not owner_matches:
        assert pool.unknown == {unit['id']}
        assert pool.run() == 1
        assert not receipt.exists() and not state['launches']
        return

    assert pool.active.keys() == {unit['id']} and pool.states[unit['id']]['completed_updates'] == 1
    assert not pool.jobs['accepted']
    observed.update(unit['expected'], status='COMPLETE', sample_order_sha256='a' * 64,
                    runtime_source_paths=['scripts/ph_stability_worker.py'])
    base.write_json(output / 'consumption.json', observed)
    (output / 'deploy.pt').write_bytes(b'legacy-endpoint')
    base.write_json(receipt, {'launch_state': 'EXITED', 'exit': 0, 'end': 101.0})
    pool.reap()
    accepted = pool.jobs['accepted'][unit['id']]
    assert accepted['artifact'] == str(output / 'deploy.pt') and accepted['exit'] == 0 and not pool.active
    assert base.read_json(out / 'budget.json')['pt']['completed_updates'] == 5
    resumed = scheduler.Pool(out, logs, registered, cohort, cache, jobs, predecessor, (), lambda: True)
    assert resumed.jobs['accepted'][unit['id']] == accepted and not resumed.active
    assert not state['launches']
