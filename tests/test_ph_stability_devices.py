"""CPU-only validation of the r3 device adapter and exit protocol."""

from collections import Counter
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from scripts import ph_stability_devices as devices
from scripts import ph_stability_worker as legacy
from scripts.ph_stability_eval import FOLDS, TASKS
from scripts.ph_stability_reduced_eval import CELLS


def on_device(job):
    gpu = devices.assigned_gpu(job)
    return dict(job, physical_gpu=gpu, gpu_uuid=devices.GPU_UUIDS[gpu])


def test_placement_matches_registered_units():
    expected_pt = {'A': {42: 2, 142: 2, 242: 0}, 'C': {42: 1, 142: 3, 242: 0},
                   'D': {42: 1}, 'E': {42: 1, 142: 3, 242: 0}}
    for arm, seeds in expected_pt.items():
        for pt_seed, expected in seeds.items():
            job = on_device(dict(stage='pt', arm=arm, pt_seed=pt_seed))
            assert devices.validate_placement(job) == (expected, devices.GPU_UUIDS[expected])
    for arm, seeds in CELLS.items():
        for pt, ft in seeds:
            assignments = Counter()
            for position, task in enumerate(TASKS):
                for fold in FOLDS:
                    unit = dict(stage='ft', arm=arm[0], variant=arm, task=task, fold=fold,
                                pt_seed=pt, ft_root=ft, ft_seed=ft + fold, dropout=int(arm[-1]) / 10)
                    fit = on_device(unit)
                    test = on_device(dict(unit, stage='test'))
                    expected = (position + fold) % 4
                    assert devices.validate_placement(fit) == devices.validate_placement(test) == (
                        expected, devices.GPU_UUIDS[expected])
                    assert {key: fit[key] for key in unit} == unit
                    assignments[expected] += 1
            assert assignments == {0: 9, 1: 9, 2: 9, 3: 8}


@pytest.mark.parametrize('override', (
    {'physical_gpu': 4},
    {'physical_gpu': True},
    {'gpu_uuid': devices.GPU_UUIDS[3]},
    {'physical_gpu': 3, 'gpu_uuid': devices.GPU_UUIDS[3]},
    {'arm': 'B'},
    {'pt_seed': 43},
))
def test_rejects_unregistered_gpu_pairs(override):
    job = on_device(dict(stage='pt', arm='C', pt_seed=42))
    with pytest.raises(ValueError, match='GPU'):
        devices.validate_placement(dict(job, **override))


def test_preserves_seed_policy_and_rejects_seed_drift(monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0,1,2,3')
    monkeypatch.setenv('WORLD_SIZE', '4')
    monkeypatch.setenv(legacy.seed_policy.ENV, legacy.seed_policy.ORDINARY)
    for gpu, uuid in devices.GPU_UUIDS.items():
        env = devices.environment(gpu)
        assert env['CUDA_VISIBLE_DEVICES'] == uuid
        assert env['WORLD_SIZE'] == '1' and env['CUDA_DEVICE_ORDER'] == 'PCI_BUS_ID'
        assert env['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8' and env['PYTHONHASHSEED'] == '20261028'
        assert legacy.seed_policy.ENV not in env
        assert env['UNI_OPT_PHYSICAL_GPU'] == str(gpu)
    job = on_device(dict(stage='test', task='nc', fold=2, ft_root=43, ft_seed=45))
    assert devices.validate_placement(job)[0] == 3
    with pytest.raises(ValueError, match='FT seed'):
        devices.validate_placement(dict(job, ft_seed=43))


@pytest.mark.parametrize('gpu', devices.GPU_UUIDS)
def test_gpu_contract_checks_environment_then_actual_uuid(monkeypatch, gpu):
    for option, value in devices.environment(gpu).items():
        if option in ('CUDA_VISIBLE_DEVICES', 'WORLD_SIZE', 'CUDA_DEVICE_ORDER'):
            monkeypatch.setenv(option, value)
    monkeypatch.delenv(legacy.seed_policy.ENV, raising=False)
    calls = []

    def configure(policy):
        calls.append(('configure', policy))
        return {'policy': policy}

    def device_count():
        calls.append(('count', 1))
        return 1

    def device_properties(index):
        calls.append(('properties', index))
        return SimpleNamespace(uuid=devices.GPU_UUIDS[gpu].removeprefix('GPU-'))

    monkeypatch.setattr(legacy, 'configure', configure)
    monkeypatch.setattr(legacy.torch.cuda, 'device_count', device_count)
    monkeypatch.setattr(legacy.torch.cuda, 'get_device_properties', device_properties)
    assert devices.gpu_contract(gpu) == {'policy': 'DET'}
    assert calls == [('configure', 'DET'), ('count', 1), ('properties', 0)]

    calls.clear()
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', str(gpu))
    with pytest.raises(RuntimeError, match='exact UUID'):
        devices.gpu_contract(gpu)
    assert not calls

    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', devices.GPU_UUIDS[gpu])
    wrong = devices.GPU_UUIDS[(gpu + 1) % 4]
    monkeypatch.setattr(legacy.torch.cuda, 'get_device_properties', lambda _: SimpleNamespace(uuid=wrong))
    with pytest.raises(RuntimeError, match='actual GPU'):
        devices.gpu_contract(gpu)


def test_resources_verify_all_cards_and_include_shared_memory(monkeypatch, tmp_path):
    calls = []
    uuid_rows = [(gpu, uuid) for gpu, uuid in devices.GPU_UUIDS.items()]

    def query(command, **kwargs):
        calls.append(command)
        return '\n'.join(f'{gpu}, {uuid}, 100, 20, 80, 13' for gpu, uuid in uuid_rows)

    monkeypatch.setattr(subprocess, 'check_output', query)
    monkeypatch.setattr(devices.shutil, 'disk_usage', lambda path: SimpleNamespace(
        total=500, free=100 if path == '/dev/shm' else 200))
    samples = devices.resource_samples(tmp_path, tmp_path)
    assert len(calls) == 1 and len(samples) == 4
    for gpu, sample in samples.items():
        assert sample['physical_gpu'] == gpu and sample['uuid'] == devices.GPU_UUIDS[gpu]
        assert sample['gpu_free'] == 80 * 2**20 and sample['gpu_utilization_pct'] == 13
        assert sample['host_available'] > 0 and sample['cpu_count'] > 0
        assert sample['io_full_avg10'] >= 0 and sample['shm_free'] == 100 and sample['disk_free'] == 200
    uuid_rows.pop()
    with pytest.raises(RuntimeError, match='incomplete'):
        devices.resource_samples(tmp_path, tmp_path)
    uuid_rows.append((3, devices.GPU_UUIDS[2]))
    with pytest.raises(RuntimeError, match='UUID'):
        devices.resource_samples(tmp_path, tmp_path)


@pytest.mark.parametrize(('stage', 'function'), (('pt', 'train_pt'), ('ft', 'fit_fold'), ('test', 'test_fold')))
def test_worker_passes_unchanged_job_and_stamps_physical_device(monkeypatch, tmp_path, stage, function):
    job = on_device(dict(stage=stage, arm='A', pt_seed=242, task='eea', fold=0, ft_root=43, ft_seed=43,
                         dropout=.3, parent=str(tmp_path / 'parent.pt'), parent_sha256='a' * 64,
                         output=str(tmp_path / 'output')))
    expected = job['physical_gpu']
    monkeypatch.setattr(devices, 'require_tmux', lambda: None)
    monkeypatch.setattr(devices, 'gpu_contract', lambda gpu: {'tested_gpu': gpu})

    def stage_function(configuration, output, ledger, record):
        for key, value in job.items():
            assert configuration[key] == value
        initial = json.loads((output / 'consumption.json').read_text())
        assert initial['status'] == 'RUNNING' and initial['physical_gpu'] == expected
        assert ledger['gpu_uuid'] == devices.GPU_UUIDS[expected]
        assert ledger['numerical'] == {'tested_gpu': expected}
        record()

    monkeypatch.setattr(legacy, function, stage_function)
    devices.run_worker(job)
    final = json.loads((tmp_path / 'output/consumption.json').read_text())
    assert final['status'] == 'COMPLETE' and final['physical_gpu'] == expected
    assert final['gpu_uuid'] == devices.GPU_UUIDS[expected]
    assert 'scripts/ph_stability_devices.py' in final['runtime_source_paths']
    assert final['completed_updates'] == 0 and not legacy.torch.cuda.is_initialized()


def test_receipt_preserves_negative_child_status_and_duplicate_ownership(monkeypatch, tmp_path):
    job, receipt, running = (tmp_path / path for path in ('job.json', 'receipt.json', 'running.json'))
    real_popen = subprocess.Popen

    def start(command, **kwargs):
        assert command[-5:] == ['-m', 'scripts.ph_stability_devices', 'worker', '--job-json', str(job)]
        assert kwargs['cwd'] == devices.ROOT
        reserved = json.loads(running.read_text())
        assert reserved['pid'] is None and reserved['wrapper_pid'] > 0 and reserved['boot_id']
        return real_popen([sys.executable, '-c', 'import os, signal; os.kill(os.getpid(), signal.SIGTERM)'])

    monkeypatch.setattr(subprocess, 'Popen', start)
    assert devices.execute_with_receipt(job, receipt, running) == 143
    identity, result = (json.loads(path.read_text()) for path in (running, receipt))
    assert identity['pid'] > 0 and identity['proc_start_ticks'] > 0
    assert identity['wrapper_start_ticks'] > 0
    assert result['launch_state'] == 'EXITED' and result['exit'] == -15
    assert result['end'] >= identity['started']
    with pytest.raises(FileExistsError, match='exit receipt'):
        devices.execute_with_receipt(job, receipt, running)


def test_receipt_records_unstarted_child(monkeypatch, tmp_path):
    job, receipt, running = (tmp_path / path for path in ('job.json', 'receipt.json', 'running.json'))

    def start(*args, **kwargs):
        raise OSError('deliberately missing worker executable')

    monkeypatch.setattr(subprocess, 'Popen', start)
    assert devices.execute_with_receipt(job, receipt, running) == 125
    result = json.loads(receipt.read_text())
    assert result['launch_state'] == 'NOT_STARTED' and result['exit'] is None
    assert 'missing worker executable' in result['launch_error']
