from concurrent.futures import Future
from types import SimpleNamespace

import pytest

from scripts import opt_base_retrain_queue as base
from scripts import opt_queue as queue


@pytest.mark.parametrize('first_exit', [0, 1])
def test_two_pt_slots_wait_for_updates_and_host_headroom(tmp_path, monkeypatch, first_exit):
    run, log = tmp_path/'results', tmp_path/'logs'
    (log/'19/r1').mkdir(parents=True)
    monkeypatch.setattr(queue, 'RUN', run)
    monkeypatch.setattr(queue, 'LOG', log)
    monkeypatch.setattr(queue, 'PHYSICAL_GPUS', (0, 1, 2, 3))
    monkeypatch.setattr(queue, 'verify_four_gpu_pt', lambda: 0)
    monkeypatch.setenv('UNI_OPT_PT_SLOTS', '2')
    active, launched = {}, []
    tick = 0

    def resources(cards):
        return dict(time=tick, memory_kib=64*2**20, load1=1, cpu_count=16,
                    io_full=12 if 2 <= tick < 4 else 0, disk_free=100*base.GIB,
                    **{f'gpu{k}': {'free': 32*base.GIB} for k in cards})

    def advance(_):
        nonlocal tick
        tick += 1
        for arm, (future, folder, start) in list(active.items()):
            age = tick - start
            queue.write(folder/'consumption.json', dict(completed_updates=int(age >= 2)))
            if age == 7:
                future.set_result(first_exit if arm == 'A' else 0)
                del active[arm]

    class Pool:
        def __init__(self, max_workers):
            assert max_workers == 2

        def __enter__(self):
            return self

        def __exit__(self, *_):
            assert not active

        def submit(self, fn, item, label, module, arm, folder, **kwargs):
            assert fn is queue.execute and kwargs['cuda']
            assert kwargs['secondary_pt'] == bool(active)
            future = Future()
            active[arm] = future, folder, tick
            launched.append((arm, tick, len(active)))
            return future

    monkeypatch.setattr(base, 'resource_sample', resources)
    monkeypatch.setattr(queue, 'time', SimpleNamespace(time=lambda: tick, sleep=advance))
    monkeypatch.setattr(queue, 'ThreadPoolExecutor', Pool)
    assert queue.train_arms('19', ['A', 'B', 'C'], False, False) == first_exit
    assert launched[:2] == [('A', 0, 1), ('B', 4, 2)]
    jobs = queue.read(run/'19/r1/pt_jobs.json')
    assert [job['exit'] for job in jobs['attempts']] == ([1, 0] if first_exit else [0, 0, 0])
    assert max(count for _, _, count in launched) == 2


def test_four_replica_receipt_revision_and_partial_failure(tmp_path, monkeypatch):
    from scripts.pt_replica_receipt import paths
    monkeypatch.setattr(queue, 'ROOT', tmp_path)
    monkeypatch.setattr(queue, 'LOG', tmp_path/'old-log')
    monkeypatch.setattr(queue, 'DATA_PARALLEL', True)
    monkeypatch.setenv('UNI_OPT_PT_CHECK_REVISION', 'r2')
    report, receipt = paths(tmp_path)
    cases = ('18_STANDARD', '18_FP_AUX', '19_ORDERED', '26_WIDE512', '26_DOT256', '26_ADD256', 'BASE')
    queue.write(report, dict(policy=dict(parallelism='data_parallel', physical_gpus=[0, 1, 2, 3]),
                             registered_training_updates=0, cases=dict.fromkeys(cases)))
    with pytest.raises(RuntimeError, match='missing'):
        queue.verify_four_gpu_pt()
    receipt.write_text('1')
    with pytest.raises(ValueError, match='incomplete'):
        queue.verify_four_gpu_pt()
    receipt.write_text('0')
    assert queue.verify_four_gpu_pt() == 0
    monkeypatch.setenv('UNI_OPT_PT_CHECK_REVISION', '../18')
    with pytest.raises(ValueError):
        queue.verify_four_gpu_pt()
