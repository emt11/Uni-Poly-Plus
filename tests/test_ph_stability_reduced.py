"""CPU audit of the r2 matrix and a near-real r1 ledger handoff."""

from copy import deepcopy
import hashlib
import itertools
import json
from pathlib import Path
import shutil
import sys

import pytest

from scripts import ph_stability as r1
from scripts import ph_stability_eval as evaluation
from scripts import ph_stability_reduced as r2


@pytest.fixture(scope='module')
def cohort():
    return evaluation.load_cohort(r1.ROOT)


def test_reduced_registration_exact_pairs_and_real_cohort_budget(cohort):
    rows, fingerprints = cohort
    original = r1.registration(rows, fingerprints)
    reduced = r2.registration(rows, fingerprints)
    assert reduced['plan'] == r1.PLAN
    assert reduced['matrix_revision'] == 'r2'
    assert reduced['input_sha256'] == fingerprints
    assert reduced['physical_gpu'] == 2 and reduced['gpu_uuid'] == r1.GPU_UUID
    assert reduced['validation_controls_dispatch'] is False

    pt = (42, 142, 242)
    variants = {
        'A05': (pt, (42,)), 'A03': (pt, (42, 43)), 'C03': (pt, (42,)),
        'D03': ((42,), (42,)), 'E03': (pt, (42, 43)), 'E05': (pt, (42,)),
    }
    cells = {(arm, p, f) for arm, (ps, fs) in variants.items() for p, f in itertools.product(ps, fs)}
    assert len(cells) == 22
    pt_ids = {f'pt/{variant[0]}/pt{p}' for variant, p, _ in cells}
    ft_keys = {f'{variant}/pt{p}/ft{f}/{task}/fold{k}' for variant, p, f in cells
               for task, k in itertools.product(rows, range(5))}
    expected = {'pt': pt_ids, 'ft': {f'ft/{key}' for key in ft_keys}, 'test': {f'test/{key}' for key in ft_keys}}
    for stage, ids in expected.items():
        assert {unit['id'] for unit in reduced['units'][stage]} == ids
        assert reduced['units'][stage] == [unit for unit in original['units'][stage] if unit['id'] in ids]
        assert reduced['budget'][stage] == {
            'units': len(ids),
            **{field: sum(unit['expected'].get(field, 0) for unit in reduced['units'][stage])
               for field in r1.COUNTERS},
        }
    budget = reduced['budget']
    assert [budget[stage]['units'] for stage in r1.STAGES] == [10, 770, 770]
    assert budget['pt']['attempted_updates'] == budget['pt']['completed_updates'] == 100_000
    assert budget['pt']['presentations'] == budget['pt']['prepared_presentations'] == 100_800_000
    assert budget['ft']['attempted_updates'] == budget['ft']['completed_updates'] == 1_232_000
    assert budget['test']['test_rows'] == 129_250
    assert sum(rows[u['task']]['rows'][i]['geometry_status'] != 'PASS' for u in reduced['units']['test']
               for i in rows[u['task']]['folds'][u['fold']]['test']) == 330


@pytest.fixture
def handoff(tmp_path, cohort):
    """The real controller persists launch identity before it knows the wrapper PID."""
    out = tmp_path / 'out'
    logs = tmp_path / 'logs'
    out.mkdir()
    logs.mkdir()
    registered = r2.registration(*cohort)
    original = {**r1.registration(*cohort), 'started': 100.0, 'log_dir': str(logs),
                'target_cache': {'path': str(tmp_path / 'cache'), **r1.CACHE_PROTOCOL,
                                 'exit_receipt': str(logs / 'cache.exit')}}
    r1.write_json(out / 'registration.json', original)
    runtime_sources = ['scripts/ph_stability_worker.py']
    file_hashes = {name: evaluation.sha256(r1.ROOT / name) for name in runtime_sources}
    spec = {'git_head': 'd213f2f', 'files': file_hashes}
    snapshot = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    snapshot_folder = out / 'source_snapshot' / snapshot
    for name in runtime_sources:
        destination = snapshot_folder / name
        destination.parent.mkdir(parents=True)
        shutil.copyfile(r1.ROOT / name, destination)
    r1.write_json(snapshot_folder / 'source.json', spec)
    dependency_set = hashlib.sha256(json.dumps(runtime_sources).encode()).hexdigest()
    jobs = {'plan': r1.PLAN, 'attempts': [], 'accepted': {}, 'runtime_source_sets': {dependency_set: runtime_sources}}

    def add(unit_id, completed):
        unit = next(item for item in original['units']['pt'] if item['id'] == unit_id)
        folder = out / unit_id / 'attempt-01'
        job_path = folder / 'job.json'
        output = folder / 'output'
        output.mkdir(parents=True)
        log_dir = logs / unit_id / 'attempt-01'
        log_dir.mkdir(parents=True)
        receipt_path = log_dir / 'worker.exit.json'
        running_path = log_dir / 'worker.running.json'
        start = 101.0 if completed else 201.0
        config = {key: value for key, value in unit.items() if key != 'expected'}
        config.update(output=str(output), parent=None, parent_sha256=None,
                      cache_dir=original['target_cache']['path'], cache_manifest_sha256=None,
                      workers=4, prefetch_factor=1)
        r1.write_json(job_path, config)
        worker_command = [sys.executable, '-m', r1.WORKER, '--job-json', str(job_path)]
        wrapper_command = [sys.executable, '-m', 'scripts.ph_stability', '_worker_receipt',
                           str(job_path), str(receipt_path), str(running_path)]
        attempt = {'id': unit_id, 'stage': 'pt', 'attempt': 1, 'output': str(output), 'job_path': str(job_path),
                   'log': str(log_dir / 'worker.log'), 'cwd': str(r1.ROOT), 'worker_command': worker_command,
                   'wrapper_command': wrapper_command, 'running': str(running_path), 'receipt': str(receipt_path),
                   'start': start, 'physical_gpu': r1.GPU, 'gpu_uuid': r1.GPU_UUID, 'source_snapshot': snapshot,
                   'workers': 4, 'prefetch_factor': 1, 'resources_before_launch': {}}
        r1.write_json(running_path, {'pid': 120 if completed else 122, 'started': start + 0.1})
        counters = dict.fromkeys(r1.COUNTERS, 0)
        if completed:
            counters.update(unit['expected'])
        else:
            counters.update(attempted_updates=4, completed_updates=3, microbatches=19,
                            presentations=3192, prepared_presentations=4000)
        consumption = {'status': 'COMPLETE' if completed else 'RUNNING', 'schema': 'ua3d-ph-stability-worker-r1',
                       'plan': r1.PLAN, 'stage': 'pt', 'arm': unit['arm'], 'physical_gpu': r1.GPU,
                       'gpu_uuid': r1.GPU_UUID, 'started': start + 0.2, 'started_unix': start + 0.2,
                       'timestamp': start + 3.0, 'pid': 120 if completed else 122, **counters}
        if completed:
            consumption.update(sample_order_sha256='e' * 64, runtime_source_paths=runtime_sources)
            artifact = output / 'deploy.pt'
            artifact.write_bytes(b'PT endpoint bytes; no checkpoint is loaded by this audit')
            receipt = {'launch_state': 'EXITED', 'exit': 0, 'end': 200.0}
            r1.write_json(receipt_path, receipt)
            attempt.update(pid=119, **receipt,
                           consumption={k: v for k, v in consumption.items() if k != 'runtime_source_paths'})
            jobs['accepted'][unit_id] = {
                'stage': 'pt', 'start': start, 'end': receipt['end'], 'exit': 0, 'attempt': 1,
                'artifact': str(artifact), 'sha256': evaluation.sha256(artifact), 'runtime_source_set': dependency_set,
                'source_snapshot': snapshot, 'pt_seed': unit['pt_seed'], 'sample_order_sha256': 'e' * 64,
            }
        r1.write_json(output / 'consumption.json', consumption)
        jobs['attempts'].append(attempt)
        return attempt

    good = add('pt/A/pt42', True)
    active = add('pt/A/pt142', False)
    r1.write_json(out / 'jobs.json', jobs)
    r1.write_json(out / 'status.json', {'plan': r1.PLAN, 'phase': 'pt', 'status': 'GPU_RUNNING',
                                       'running': {'id': active['id'], 'attempt': 1, 'wrapper_pid': 121,
                                                   'worker': evaluation.read_json(Path(active['running']))}})
    return out, registered, original, jobs, good, active


@pytest.mark.parametrize('check_artifacts', (False, True))
def test_handoff_reuses_complete_pt_and_preserves_in_flight_pt(handoff, check_artifacts):
    out, registered, original, jobs, good, active = handoff
    original_bytes = (out / 'registration.json').read_bytes()
    ledger = deepcopy(jobs)
    assert r2.validate_prior(out, registered, original, jobs, check_artifacts=check_artifacts) is None
    assert jobs == ledger
    assert (out / 'registration.json').read_bytes() == original_bytes
    assert list(jobs['accepted']) == [good['id']]
    assert active['id'] not in jobs['accepted'] and not Path(active['receipt']).exists()
    assert 'pid' not in active


@pytest.mark.parametrize('problem', ('excluded', 'duplicate', 'terminal_failure', 'overbudget'))
def test_handoff_rejects_unregistered_or_spent_attempts_without_publishing(handoff, problem):
    out, registered, original, jobs, good, active = handoff
    if problem == 'excluded':
        active['id'] = 'pt/B/pt42'
    elif problem == 'duplicate':
        jobs['attempts'].append({**active, 'attempt': 2})
    elif problem == 'terminal_failure':
        consumption = evaluation.read_json(Path(active['output']) / 'consumption.json')
        consumption['status'] = 'FAILED'
        receipt = {'launch_state': 'EXITED', 'exit': -15, 'end': 210.0}
        r1.write_json(Path(active['receipt']), receipt)
        r1.write_json(Path(active['output']) / 'consumption.json', consumption)
        active.update(**receipt, consumption=consumption)
    else:
        counters = good['consumption']
        counters['attempted_updates'] += 1
    (out / 'jobs.json').write_text(json.dumps(jobs), encoding='utf-8')
    original_bytes = (out / 'registration.json').read_bytes()
    jobs_bytes = (out / 'jobs.json').read_bytes()
    with pytest.raises((RuntimeError, ValueError)):
        r2.validate_prior(out, registered, original, jobs, check_artifacts=False)
    assert (out / 'registration.json').read_bytes() == original_bytes
    assert (out / 'jobs.json').read_bytes() == jobs_bytes


@pytest.mark.parametrize('evidence', ('receipt', 'endpoint', 'identity', 'parent_sha', 'consumption', 'accepted_end'))
def test_handoff_real_receipt_checkpoint_and_request_are_bound(handoff, evidence):
    out, registered, original, jobs, good, _ = handoff
    assert r2.validate_prior(out, registered, original, jobs) is None
    if evidence == 'receipt':
        receipt = Path(good['receipt'])
        r1.write_json(receipt, {**evaluation.read_json(receipt), 'exit': -15})
    elif evidence == 'endpoint':
        Path(jobs['accepted'][good['id']]['artifact']).write_bytes(b'a different checkpoint')
    elif evidence == 'identity':
        request = Path(good['job_path'])
        r1.write_json(request, {**evaluation.read_json(request), 'pt_seed': 242})
    elif evidence == 'parent_sha':
        request = Path(good['job_path'])
        r1.write_json(request, {**evaluation.read_json(request), 'parent_sha256': '0' * 64})
    elif evidence == 'consumption':
        consumption = Path(good['output']) / 'consumption.json'
        state = evaluation.read_json(consumption)
        state['prepared_presentations'] -= 1
        r1.write_json(consumption, state)
    else:
        jobs['accepted'][good['id']]['end'] += 1
    with pytest.raises((RuntimeError, ValueError)):
        r2.validate_prior(out, registered, original, jobs)


def test_unreconciled_failed_worker_receipt_rejects_handoff(handoff):
    out, registered, original, jobs, _, active = handoff
    r1.write_json(Path(active['receipt']), {'launch_state': 'EXITED', 'exit': -9, 'end': 210.0})
    with pytest.raises((RuntimeError, ValueError)):
        r2.validate_prior(out, registered, original, jobs)


def _finish_active_pt(jobs, active):
    """Materialize the worker and controller records written at the r1 PT boundary."""
    previous = jobs['accepted']['pt/A/pt42']
    output = Path(active['output'])
    artifact = output / 'deploy.pt'
    artifact.write_bytes(b'new PT checkpoint bytes')
    dependency_set = previous['runtime_source_set']
    source_paths = jobs['runtime_source_sets'][dependency_set]
    order_hash = 'f' * 64
    end = 300.0
    receipt = {'launch_state': 'EXITED', 'exit': 0, 'end': end}
    r1.write_json(Path(active['receipt']), receipt)
    consumption = evaluation.read_json(output / 'consumption.json')
    consumption.update(jobs['attempts'][0]['consumption'])
    consumption.update(pid=122, started=201.2, started_unix=201.2, timestamp=299.0,
                       sample_order_sha256=order_hash)
    r1.write_json(output / 'consumption.json', dict(consumption, runtime_source_paths=source_paths))
    active.update(pid=121, **receipt, consumption=consumption)
    jobs['accepted'][active['id']] = dict(previous, start=active['start'], end=end, pt_seed=142,
                                           artifact=str(artifact), sha256=evaluation.sha256(artifact),
                                           sample_order_sha256=order_hash)


def test_successor_registration_keeps_original_clock_ledger_and_remaining_budget(handoff, cohort):
    out, registered, original, jobs, _, active = handoff
    original_bytes = (out / 'registration.json').read_bytes()
    revised = r2.register_successor(out, original, registered, r1.registration(*cohort))
    assert revised['started'] == original['started']
    assert revised['target_cache'] == original['target_cache']
    assert evaluation.read_json(out / r2.REGISTRY) == revised
    assert (out / 'registration.json').read_bytes() == original_bytes

    _finish_active_pt(jobs, active)
    r1.write_json(out / 'jobs.json', jobs)
    assert r2.validate_prior(out, registered, original, jobs) is None
    pending = [unit['id'] for unit in registered['units']['pt'] if unit['id'] not in jobs['accepted']]
    assert len(pending) == 8 and pending[0] == 'pt/A/pt242'
    spent = r1.accounting(jobs)['pt']
    assert spent['completed_updates'] == 20_000 and spent['presentations'] == 20_160_000
    assert registered['budget']['pt']['completed_updates'] - spent['completed_updates'] == 80_000
    assert r2.register_successor(out, original, registered, r1.registration(*cohort)) == revised
    assert (out / 'registration.json').read_bytes() == original_bytes
