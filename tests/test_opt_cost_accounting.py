import json
from pathlib import Path

from scripts.opt_compact import audit_cost
from scripts.run_path_degree import accounting


def make_attempt(root, phase, key, attempt, start, end, exit_code, consumption=None):
    folder = root / phase / key / f'attempt{attempt}'
    folder.mkdir(parents=True)
    if consumption is not None:
        (folder / 'consumption.json').write_text(json.dumps(consumption))
    return dict(phase=phase, key=key, attempt=attempt, folder=str(folder),
                start=start, end=end, exit=exit_code)


def test_pressure_rows_are_separate_and_include_failed_and_active_attempts(tmp_path):
    failed = make_attempt(tmp_path, 'test', 'MASK/eea/0', 1, 1, 2, 1,
                          dict(test_rows=8, stress_rows=3))
    success = make_attempt(tmp_path, 'test', 'MASK/eea/0', 2, 2, 3, 0,
                           dict(test_rows=8, stress_rows=8))
    active = make_attempt(tmp_path, 'test', 'FULL/eea/0', 1, 3, None, None,
                          dict(test_rows=6, stress_rows=2))
    old = make_attempt(tmp_path, 'test', 'DISTILL/eea/0', 1, 3, 4, 0, dict(test_rows=4))
    jobs = dict(attempts=[failed, success, active, old], fit={},
                test={success['key']: success, old['key']: old})

    budget = accounting(jobs, track_stress=True)

    assert budget['test']['test_rows'] == 26
    assert budget['test']['stress_rows'] == 13
    assert budget['test']['failed'] == budget['test']['retries'] == 1
    assert 'stress_rows' not in budget['fit']
    assert 'stress_rows' not in accounting(jobs)['test']


def test_cost_audit_reports_worker_overlap_and_old_measurement_bounds(tmp_path):
    wide, narrow = 'WIDE512/eea/0', 'DOT256/eea/0'
    fit = {key: make_attempt(tmp_path, 'fit', key, 1, 1, 8, 0,
                             dict(started=2, ended=7)) for key in (wide, narrow)}
    history = ''.join(json.dumps(dict(groups=[i])) + '\n' for i in range(11))
    for attempt in fit.values():
        (Path(attempt['folder']) / 'history.jsonl').write_text(history)
    old = make_attempt(tmp_path, 'test', wide, 1, 10, 21, 0, dict(started=11, ended=20))
    measured = make_attempt(tmp_path, 'test', narrow, 1, 14, 32, 0, dict(started=15, ended=31))
    failed = make_attempt(tmp_path, 'test', 'ADD256/eea/0', 1, 17, 26, 1)
    unknown = make_attempt(tmp_path, 'test', 'ADD256/eea/1', 1, 19, None, None)
    not_started = make_attempt(tmp_path, 'test', 'ADD256/eea/2', 1, 18, 19, None)
    not_started['launch_state'] = 'NOT_STARTED'
    costs = dict(inference_seconds=8.0, peak_allocated_bytes=1234, rows=2, parameters=4321)
    (Path(old['folder']) / 'cost.json').write_text(json.dumps(costs))
    (Path(measured['folder']) / 'cost.json').write_text(json.dumps(dict(
        costs, inference_started_at=16, inference_ended_at=24)))
    (tmp_path / 'eea.json').write_text(json.dumps(dict(folds=[dict(train_indices=[1], test_indices=[2, 3])])))
    formal = {key.split('/')[0]: dict(tasks=dict(eea=dict(folds=[.75]))) for key in (wide, narrow)}
    jobs = dict(fit=fit, test={wide: old, narrow: measured},
                attempts=[*fit.values(), old, measured, failed, unknown, not_started])

    audit_cost(formal, jobs, tmp_path, tmp_path)

    report = json.loads((tmp_path / 'capacity_and_cost.json').read_text())
    prior = report['WIDE512']['eea/0']
    assert {key: prior[key] for key in costs} == costs
    assert 'inference_started_at' not in prior
    old_context = prior['queue_context']
    assert not old_context['measured_inference_interval']
    assert old_context['overlapping_attempts'][0]['overlap_upper_bound_seconds'] == 5
    context = report['DOT256']['eea/0']['queue_context']
    assert context['scope'] == 'other_attempts_in_same_item_queue'
    assert context['physical_gpu'] == 2
    assert context['measured_inference_interval']
    assert context['interval'] == dict(source='measured_inference', start=16, end=24)
    overlaps = {entry['key']: entry for entry in context['overlapping_attempts']}
    assert set(overlaps) == {wide, failed['key']}
    assert overlaps[wide]['overlap_seconds'] == 4
    assert overlaps[wide]['interval']['source'] == 'worker_consumption'
    assert overlaps[failed['key']]['overlap_upper_bound_seconds'] == 7
    assert overlaps[failed['key']]['interval']['source'] == 'controller_ledger_bound'
    assert [entry['key'] for entry in context['unknown_intervals']] == [unknown['key']]
