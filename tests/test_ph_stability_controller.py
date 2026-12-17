"""CPU checks for registration, dispatch ordering and formal TEST audit."""

import csv
import itertools
from pathlib import Path
import time

import pytest

from scripts import ph_stability as controller
from scripts import ph_stability_eval as evaluation


@pytest.fixture(scope='module')
def cohort():
    return evaluation.load_cohort(controller.ROOT)


def test_registered_cohort_and_budget(cohort):
    rows, fingerprints = cohort
    plan = controller.registration(rows, fingerprints)
    assert len(fingerprints) == 22
    assert [plan['budget'][stage]['units'] for stage in controller.STAGES] == [15, 1470, 1470]
    assert plan['budget']['pt']['presentations'] == 151_200_000
    assert plan['budget']['ft']['attempted_updates'] == 2_352_000
    assert plan['budget']['test']['test_rows'] == 246_750
    assert len({entry['id'] for entries in plan['units'].values() for entry in entries}) == 2955
    assert all(unit['ft_root'] + unit['fold'] == unit['ft_seed'] for unit in plan['units']['ft'])
    pt = {entry['id'] for entry in plan['units']['pt']}
    assert {unit['parent_id'] for unit in plan['units']['ft']} == pt
    pairs = {unit['id']: unit['parent_id'] for unit in plan['units']['test']}
    assert all(pairs[unit['id'].replace('ft/', 'test/', 1)] == unit['id'] for unit in plan['units']['ft'])
    assert {unit['dropout'] for unit in plan['units']['ft'] if unit['arm'] == 'A'} == {.3, .5}
    assert controller.environment()['CUDA_VISIBLE_DEVICES'] == controller.GPU_UUID
    assert controller.environment()['PYTHONHASHSEED'] == '20261028'


def write_predictions(path, task_cohort, fold, *, mismatch=None):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open('w', newline='', encoding='utf-8') as handle:
        output = csv.writer(handle)
        output.writerow(('row', 'y_true', 'y_pred', 'sample_key', 'geometry_available'))
        for row in task_cohort['folds'][fold]['test']:
            source = task_cohort['rows'][row]
            data = [row, source['label'], source['label'], source['sample_key'], int(source['geometry_status'] == 'PASS')]
            if mismatch is not None:
                data = mismatch(data)
            output.writerow(data)


def test_formal_predictions_audit_raw_truth_keys_geometry_and_coverage(cohort, tmp_path):
    task_cohort = cohort[0]['egb']
    fold = next(fold for fold, rows in task_cohort['folds'].items()
                if any(task_cohort['rows'][row]['geometry_status'] != 'PASS' for row in rows['test']))
    path = tmp_path / 'predictions.csv'
    write_predictions(path, task_cohort, fold)
    observed = evaluation.prediction_scores(path, task_cohort, fold)
    assert observed['r2'] == 1 and observed['rmse'] == 0 and observed['mae'] == 0
    assert observed['geometry_missing'] > 0
    for index, value, error in ((1, '0', 'truth'), (2, 'nan', 'nonfinite'),
                                (3, 'incorrect', 'sample key'), (4, '?', 'geometry')):
        def corrupt(data):
            data[index] = value
            return data

        write_predictions(path, task_cohort, fold, mismatch=corrupt)
        with pytest.raises(ValueError, match=error):
            evaluation.prediction_scores(path, task_cohort, fold)
    write_predictions(path, task_cohort, fold)
    path.write_text('\n'.join(path.read_text().splitlines()[:-1]) + '\n')
    with pytest.raises(ValueError, match='coverage incomplete'):
        evaluation.prediction_scores(path, task_cohort, fold)


def test_independent_confirmation_paired_interaction_and_stability(cohort):
    scores = {}
    pt_variation = {42: -.016, 142: 0, 242: .016}
    treatments = {'A05': .000, 'A03': .004, 'B03': .002, 'C03': .006, 'D03': .010, 'E03': .020, 'E05': .012}
    for arm, pt, ft, task, fold in itertools.product(evaluation.ARMS, evaluation.PT_SEEDS, evaluation.FT_ROOTS,
                                                      evaluation.TASKS, evaluation.FOLDS):
        cohort_task = cohort[0][task]
        rows = cohort_task['folds'][fold]['test']
        missing = sum(cohort_task['rows'][row]['geometry_status'] != 'PASS' for row in rows)
        variation = pt_variation[pt] / (2 if arm == 'E03' else 1)
        r2 = .805 + treatments[arm] + variation + .002 * (ft - 42)
        scores[arm, pt, ft, task, fold] = {'r2': r2, 'rmse': 0.25, 'mae': 0.125,
                                           'rows': len(rows), 'geometry_missing': missing}
    result = evaluation.analyze(scores, controller.ROOT)
    assert result['confirmation']['expected_cells'] == 6
    assert len(result['formal']['E03']['cells']) == 6
    assert result['matched']['E03-D03']['mean'] == pytest.approx(.010)
    assert result['dropout_interaction']['mean'] == pytest.approx(.004)
    assert result['stability']['E03-A03']['passes'] is True
    assert result['performance_pass'] is True and result['independent_review'] == 'PENDING'
    assert result['paper_comparison']['tasks']['egb']['paper_model'] == 'Periodic-TDL (+Chem, +RC)'


@pytest.mark.parametrize('bad_sample_order', (False, True))
def test_serial_campaign_freezes_before_test_and_binds_parent_digest(cohort, tmp_path, monkeypatch, bad_sample_order):
    rows, fingerprints = cohort
    plan = controller.registration(rows, fingerprints)
    options = plan['units']
    pt = [next(u for u in options['pt'] if u['arm'] == arm) for arm in 'ABCDE']
    ft = [next(u for u in options['ft'] if u['parent_id'] == pt[-1]['id'])]
    test = [next(u for u in options['test'] if u['parent_id'] == ft[0]['id'])]
    plan['units'] = {'pt': pt, 'ft': ft, 'test': test}
    out, logs, cache = (tmp_path / p for p in ('out', 'logs', 'cache'))
    for folder in (out, logs, cache):
        folder.mkdir()
    phases = []
    checks = []
    items = {unit['id']: unit for unit in pt + ft + test}

    def cache_check(path, *, verify):
        checks.append(verify)
        assert path == cache
        return {'path': str(path), 'manifest_sha256': 'cache-digest'}

    class Worker:
        pid = 1

        def __init__(self, cli, **kwargs):
            job, receipt, _ = map(Path, cli[-3:])
            config = evaluation.read_json(job)
            unit = items[config['id']]
            stage, arm = config['stage'], config['arm']
            phases.append((stage, arm))
            assert kwargs['env']['CUDA_VISIBLE_DEVICES'] == controller.GPU_UUID
            if stage == 'pt' and arm in ('A', 'B'):
                assert not (out / 'cache_ready.json').is_file()
                assert config['cache_manifest_sha256'] is None
                if arm == 'B':
                    (cache / 'manifest.json').touch()
            else:
                assert config['cache_manifest_sha256'] == 'cache-digest'
            if stage in ('ft', 'test'):
                assert evaluation.sha256(Path(config['parent'])) == config['parent_sha256']
            if stage == 'test':
                parent = evaluation.read_json(out / 'frozen.json')['units'][unit['parent_id']]
                assert config['parent_sha256'] == parent['sha256']
            output = Path(config['output'])
            output.mkdir()
            artifact = output / controller.ARTIFACT[stage]
            if stage == 'test':
                write_predictions(artifact, rows[unit['task']], unit['fold'])
            else:
                artifact.write_bytes(b'checkpoint')
            ledger = {'status': 'COMPLETE', 'plan': controller.PLAN, 'stage': stage, 'arm': arm,
                      'physical_gpu': controller.GPU, 'gpu_uuid': controller.GPU_UUID, 'runtime_source_paths': [],
                      **unit['expected']}
            if stage == 'pt':
                ledger['sample_order_sha256'] = ('2' if bad_sample_order and arm == 'B' else '1') * 64
            controller.write_json(output / 'consumption.json', ledger)
            controller.write_json(receipt, {'launch_state': 'EXITED', 'exit': 0, 'end': time.time()})

        def poll(self):
            return 0

    monkeypatch.setattr(controller, 'source_snapshot', lambda _: 'test')
    (out / 'source_snapshot' / 'test').mkdir(parents=True)
    controller.write_json(out / 'source_snapshot' / 'test' / 'source.json', {'files': {}})
    monkeypatch.setattr(controller, 'load_cache', cache_check)
    monkeypatch.setattr(controller, 'disk_bytes', lambda: controller.DISK_LIMIT + 1)
    monkeypatch.setattr(controller, 'resource_sample',
                        lambda *_: {'gpu_free': 60 * controller.GIB, 'host_available': 500 * controller.GIB,
                                    'cpu_load_1m': 5, 'cpu_count': 32, 'io_full_avg10': 0,
                                    'disk_free': 100 * controller.GIB})
    monkeypatch.setattr(controller.subprocess, 'Popen', Worker)
    def summarize(folds, _root):
        assert len(folds) == 1
        assert next(iter(folds.values()))['r2'] == 1
        return {'formal_status': 'COMPLETE'}

    monkeypatch.setattr(controller, 'analyze', summarize)
    monkeypatch.setattr(controller, 'render_report', lambda _: 'summary\n')
    campaign = controller.Campaign(out, logs, cache, None, plan, rows, (), None)
    if bad_sample_order:
        with pytest.raises(ValueError, match='different realized sample order'):
            campaign.run()
        assert phases == [('pt', 'A'), ('pt', 'B')]
        ledger = evaluation.read_json(out / 'jobs.json')
        assert ledger['attempts'][-1]['exit'] == 0
        assert ledger['attempts'][-1]['id'] not in ledger['accepted']
        assert not (out / 'frozen.json').exists()
        return
    assert campaign.run() == 0
    assert phases == [('pt', arm) for arm in 'ABCDE'] + [('ft', 'E'), ('test', 'E')]
    assert checks.count(True) == 1
    ledger = evaluation.read_json(out / 'jobs.json')
    assert all(unit['exit'] == 0 for unit in ledger['attempts'])
    status = evaluation.read_json(out / 'status.json')
    assert status['disk_bytes_logs_results'] > controller.DISK_LIMIT


def test_cache_builder_exit_stops_waiting_without_gpu_dispatch(cohort, tmp_path, monkeypatch):
    out = tmp_path / 'out'
    snapshot = out / 'source_snapshot' / 'test'
    snapshot.mkdir(parents=True)
    controller.write_json(snapshot / 'source.json', {'files': {}})
    monkeypatch.setattr(controller, 'source_snapshot', lambda _: 'test')
    receipt = tmp_path / 'cache.exit'
    receipt.write_text('1\n')
    registered = controller.registration(*cohort)
    campaign = controller.Campaign(out, tmp_path / 'logs', tmp_path / 'cache', receipt,
                                   registered, cohort[0], (), None)
    with pytest.raises(RuntimeError, match='builder exit=1'):
        campaign.await_cache()
    assert campaign.jobs['attempts'] == []


def test_failed_or_unknown_consumption_cannot_silently_retry():
    assert not controller.zero_consumption({'exit': -9})
    assert not controller.zero_consumption({'exit': 1, 'consumption': {'attempted_updates': 0, 'test_rows': 0}})
    consumption = {'attempted_updates': 0, 'test_rows': 0, 'prepared_presentations': 0}
    assert controller.zero_consumption({'exit': 1, 'consumption': consumption})
    assert not controller.zero_consumption({'exit': 1, 'consumption': dict(consumption, test_rows=1)})
