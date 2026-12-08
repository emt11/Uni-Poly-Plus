import fcntl
import sys
from types import SimpleNamespace

import pytest

from scripts import opt_base_retrain_queue as queue


def unit(name, cuda=True):
    return name, 'mock_base_worker', [], cuda


@pytest.fixture
def paths(tmp_path, monkeypatch):
    monkeypatch.setattr(queue, 'ROOT', tmp_path)
    monkeypatch.setattr(queue, 'OUT', tmp_path/'results/base')
    monkeypatch.setattr(queue, 'LOG', tmp_path/'logs/base')
    monkeypatch.setattr(queue, 'CAMPAIGN', tmp_path/'results/ua3d_optimization_20261124')
    queue.LOG.mkdir(parents=True)
    return tmp_path


@pytest.fixture
def simulate(paths, monkeypatch):
    state = SimpleNamespace(now=1000, active={}, launched=[], ended={}, capacity=lambda _: 30,
                            card_capacity={}, placements={}, duration={}, exit_codes={})

    def put_job(registered, devices=None):
        name = registered[0]
        spec = queue.command_for(registered, devices)
        queue.write(queue.LOG/f'{name}.command.json', spec)
        state.placements[name] = queue.verify_command(spec, registered)
        job = dict(name=name, start=state.now, pid=100+len(state.active))
        state.active[name] = job
        queue.write(queue.LOG/f'{name}.job.json', job)
        state.launched.append((name, state.now, tuple(state.active)))

    def finish(name, publish_exit=True):
        job = state.active.pop(name)
        code = state.exit_codes.get(name, 0)
        queue.write(queue.LOG/f'{name}.job.json', dict(**job, exit=code, end=state.now))
        if publish_exit:
            queue.write_exit(name, code)
        if name == 'audit':
            queue.write(queue.OUT/'results.json', dict(reference_macro=.81))
        state.ended[name] = state.now

    def advance(seconds):
        state.now += seconds
        for name, job in list(state.active.items()):
            age = state.now-job['start']
            if age >= state.duration.get(name, 10):
                finish(name)
            elif age >= 2 and name.startswith('fit_'):
                phase, task, fold = name.split('_')
                queue.write(queue.OUT/phase/task/f'fold{fold}'/'consumption.json',
                            dict(pid=job['pid'], completed_updates=1))

    def resources(devices):
        return dict(time=state.now, memory_kib=128*2**20, load1=1, cpu_count=16, io_full=0,
                    disk_free=100*queue.GIB, **{
                        f'gpu{card}': dict(free=state.card_capacity.get(card, state.capacity)(state.now)*queue.GIB)
                        for card in devices})

    state.put_job, state.finish = put_job, finish
    monkeypatch.setattr(queue.time, 'time', lambda: state.now)
    monkeypatch.setattr(queue.time, 'sleep', advance)
    monkeypatch.setattr(queue, 'resource_sample', resources)
    monkeypatch.setattr(queue, 'base_windows', lambda: {'BASE-'+name for name in state.active})
    monkeypatch.setattr(queue, 'process_alive', lambda job, *_: job['name'] in state.active)
    monkeypatch.setattr(queue, 'launch_unit', lambda registered, sample, *, devices: put_job(registered, devices))
    return state


def test_fit_waits_for_first_update_and_headroom_then_overlaps(simulate):
    simulate.capacity = lambda clock: 11 if 1002 <= clock < 1007 else 30
    queue.run_phase('fit', [unit(f'fit_eea_{fold}') for fold in range(3)])
    first, second, _ = simulate.launched
    assert first[1] == 1000
    assert second[1] == 1007
    assert second[2] == ('fit_eea_0', 'fit_eea_1')
    assert max(len(active) for _, _, active in simulate.launched) == 2


def test_test_reserves_for_two_workers_before_overlap(simulate):
    simulate.capacity = lambda clock: 23 if 1001 <= clock < 1006 else 30
    queue.run_phase('test', [unit(f'test_eea_{fold}') for fold in range(3)])
    _, second, _ = simulate.launched
    assert second[1] == 1006
    assert second[2] == ('test_eea_0', 'test_eea_1')
    assert max(len(active) for _, _, active in simulate.launched) == 2


def dual_cards(monkeypatch):
    monkeypatch.setattr(queue, 'PHYSICAL', 0)
    monkeypatch.setattr(queue, 'PHYSICAL_GPUS', (0, 3))
    monkeypatch.setattr(queue, 'UUID', queue.UUIDS['0'])


def test_dual_pretrain_waits_for_both_cards_and_accepts_legacy_receipt(simulate, monkeypatch):
    dual_cards(monkeypatch)
    simulate.card_capacity[3] = lambda now: 23 if now < 1005 else 30
    pretrain = unit('pretrain')
    queue.run_phase('pretrain', [pretrain])
    assert simulate.launched == [('pretrain', 1005, ('pretrain',))]
    assert simulate.placements == {'pretrain': (0, 3)}
    legacy = queue.command_for(pretrain, (2,))
    assert queue.verify_command(legacy, pretrain, completed=True) == (2,)
    with pytest.raises(ValueError, match='device placement'):
        queue.verify_command(legacy, pretrain)


@pytest.mark.parametrize('phase', ['fit', 'test'])
def test_dual_folds_use_two_slots_per_card_and_respect_local_headroom(simulate, monkeypatch, phase):
    dual_cards(monkeypatch)
    shortage = 11 if phase == 'fit' else 23
    simulate.card_capacity[3] = lambda now: shortage if 1001 <= now < 1006 else 30
    jobs = [unit(f'{phase}_eea_{fold}') for fold in range(5)]
    queue.run_phase(phase, jobs)
    assert max(len(active) for _, _, active in simulate.launched) == 4
    assert all(max(sum(simulate.placements[name] == (card,) for name in active) for card in (0, 3)) <= 2
               for _, _, active in simulate.launched)
    left = [(clock, active) for name, clock, active in simulate.launched if simulate.placements[name] == (3,)]
    # A 23 GiB TEST sample permits the first job on that card but not its peer.
    assert left[0][0] == (1006 if phase == 'fit' else 1001)
    assert left[1][0] >= 1006


def test_four_card_pretrain_waits_for_all_cards_and_accepts_dual_receipt(simulate, monkeypatch):
    dual_cards(monkeypatch)
    monkeypatch.setattr(queue, 'PHYSICAL_GPUS', (0, 1, 2, 3))
    simulate.card_capacity[1] = lambda now: 23 if now < 1005 else 30
    simulate.card_capacity[2] = lambda now: 23 if now < 1010 else 30
    pretrain = unit('pretrain')
    queue.run_phase('pretrain', [pretrain])
    assert simulate.launched == [('pretrain', 1010, ('pretrain',))]
    assert simulate.placements == {'pretrain': (0, 1, 2, 3)}
    assert queue.verify_command(queue.command_for(pretrain, (0, 3)), pretrain, completed=True) == (0, 3)


@pytest.mark.parametrize('phase', ['fit', 'test'])
def test_four_card_folds_fill_eight_slots_after_each_card_has_headroom(simulate, monkeypatch, phase):
    dual_cards(monkeypatch)
    monkeypatch.setattr(queue, 'PHYSICAL_GPUS', (0, 1, 2, 3))
    low = 11 if phase == 'fit' else 23
    simulate.card_capacity[1] = lambda now: low if now < 1010 else 30
    simulate.card_capacity[2] = lambda now: 0 if now < 1010 else 30
    folds = [unit(f'{phase}_{task}_{fold}') for task in ('eea', 'egb') for fold in range(5)]
    simulate.duration.update((fold[0], 30) for fold in folds)
    queue.run_phase(phase, folds)
    assert max(len(active) for _, _, active in simulate.launched) == 8
    assert {simulate.placements[fold[0]] for fold in folds} == {(0,), (1,), (2,), (3,)}
    assert all(sum(simulate.placements[name] == (card,) for name in active) <= 2
               for _, _, active in simulate.launched for card in range(4))
    first1, peer1 = [clock for name, clock, _ in simulate.launched if simulate.placements[name] == (1,)][:2]
    first2 = min(clock for name, clock, _ in simulate.launched if simulate.placements[name] == (2,))
    assert (first1 < 1010) == (phase == 'test')
    assert peer1 >= 1010 and first2 >= 1010


@pytest.mark.parametrize('phase', ['fit', 'test'])
def test_three_global_slots_rotate_over_four_cards(simulate, monkeypatch, phase):
    dual_cards(monkeypatch)
    monkeypatch.setattr(queue, 'PHYSICAL_GPUS', (0, 1, 2, 3))
    monkeypatch.setenv(f'UNI_OPT_{phase.upper()}_SLOTS', '3')
    folds = [unit(f'{phase}_{task}_{fold}') for task in ('eea', 'egb') for fold in range(5)]
    queue.run_phase(phase, folds)
    assert max(len(active) for _, _, active in simulate.launched) == 3
    assert set(simulate.placements.values()) == {(0,), (1,), (2,), (3,)}


@pytest.mark.parametrize('phase', ['fit', 'test'])
def test_twelve_folds_respect_three_per_gpu(simulate, monkeypatch, phase):
    dual_cards(monkeypatch)
    monkeypatch.setattr(queue, 'PHYSICAL_GPUS', (0, 1, 2, 3))
    monkeypatch.setenv('UNI_OPT_FOLDS_PER_GPU', '3')
    monkeypatch.setenv(f'UNI_OPT_{phase.upper()}_SLOTS', '12')
    simulate.capacity = lambda _: 46
    folds = [unit(f'{phase}_{task}_{fold}') for task in ('eea', 'egb', 'egc') for fold in range(5)]
    simulate.duration.update({u[0]: 40 for u in folds})
    queue.run_phase(phase, folds)
    assert len(simulate.launched) == len(folds)
    assert max(len(active) for _, _, active in simulate.launched) == 12
    for card in range(4):
        assert max(sum(simulate.placements[n] == (card,) for n in active)
                   for _, _, active in simulate.launched) == 3


def test_controller_recovers_receipt_and_rejoins_live_worker(simulate):
    past, active, pending = (unit(f'fit_eea_{fold}') for fold in range(3))
    simulate.put_job(past)
    simulate.finish(past[0], publish_exit=False)
    simulate.put_job(active)
    queue.write(queue.LOG/f'{pending[0]}.command.json', queue.command_for(pending))
    simulate.launched.clear()
    queue.run_phase('fit', [past, active, pending])
    assert simulate.launched == [(pending[0], 1002, (active[0], pending[0]))]
    assert (queue.LOG/f'{past[0]}.exit').read_text() == '0\n'


def test_nonzero_exit_stops_dispatch_and_drains_active_peer(simulate):
    failed, peer, pending = (unit(f'fit_eea_{fold}') for fold in range(3))
    simulate.exit_codes[failed[0]] = -15
    simulate.duration[failed[0]] = 4
    with pytest.raises(RuntimeError, match='exited -15'):
        queue.run_phase('fit', [failed, peer, pending])
    assert pending[0] not in simulate.ended
    assert not simulate.active
    assert (queue.LOG/f'{failed[0]}.exit').read_text() == '-15\n'
    assert (queue.LOG/f'{peer[0]}.exit').read_text() == '0\n'
    assert queue.read(queue.OUT/'status.json')['status'] == 'STOPPED'


def test_incomplete_freeze_blocks_recovery_with_recorded_test(simulate):
    test = unit('test_eea_0')
    queue.write(queue.LOG/f'{test[0]}.command.json', queue.command_for(test))
    with pytest.raises(RuntimeError, match='did not acknowledge freeze'):
        queue.validate_recovery_order([('freeze', [unit('freeze', False)]), ('test', [test])])


def test_wrapper_persists_subprocess_real_exit(paths, monkeypatch):
    registered = unit('prepare', False)
    (paths/'mock_base_worker.py').write_text('raise SystemExit(7)\n')
    monkeypatch.setattr(queue, 'units', lambda: iter([registered]))
    monkeypatch.setattr(queue.signal, 'signal', lambda *_: None)
    queue.write(queue.LOG/'prepare.command.json', queue.command_for(registered))
    assert queue.run_worker('prepare') == 7
    job, code, error = queue.observe_job('prepare', 0)
    assert code == 7 and error is None
    assert job['pid_start'] is not None
    assert job['wrapper_start'] is not None
    assert job['physical_gpu_uuid'] is None
    assert job['env']['CUDA_VISIBLE_DEVICES'] == ''


@pytest.mark.parametrize(('name', 'route'), [
    ('pretrain', (0, 1, 2, 3)), ('fit_eea_0', (1,)), ('test_eea_0', (2,)), ('fit_eea_0', (3,)),
])
@pytest.mark.parametrize('data_parallel', [False, True])
def test_wrapper_only_exposes_cuda_devices_assigned_to_its_phase(paths, monkeypatch, name, route, data_parallel):
    dual_cards(monkeypatch)
    monkeypatch.setenv('UNI_OPT_DATA_PARALLEL', str(int(data_parallel)))
    monkeypatch.setattr(queue, 'PHYSICAL_GPUS', (0, 1, 2, 3))
    registered = unit(name)
    (paths/'mock_base_worker.py').write_text(
        'import os\n'
        "print(os.environ['CUDA_VISIBLE_DEVICES'], os.environ.get('UNI_OPT_PT_GPUS'), "
        "os.environ['UNI_OPT_MODEL_PARALLEL'], os.environ['UNI_OPT_DATA_PARALLEL'], os.environ['UNI_OPT_MONITORED_GPUS'])\n")
    monkeypatch.setattr(queue, 'units', lambda: iter([registered]))
    monkeypatch.setattr(queue.signal, 'signal', lambda *_: None)
    monkeypatch.setenv(queue.PT_GPU_SELECTOR, '0,1,2,3')
    monkeypatch.setenv('UNI_OPT_MONITORED_GPUS', '0,3')
    queue.write(queue.LOG/f'{name}.command.json', queue.command_for(registered, route))
    assert queue.run_worker(name) == 0
    job, code, error = queue.observe_job(name, 0)
    visible = ','.join(map(str, route))
    assert code == 0 and error is None and job['physical_gpus'] == list(route)
    assert job['physical_gpu_uuids'] == [queue.UUIDS[str(card)] for card in route]
    assert (queue.LOG/f'{name}.log').read_text().strip() == (
        f'{visible} {visible} {int(not data_parallel)} {int(data_parallel)} {visible}'
        if len(route) > 1 else f'{visible} None 0 0 {visible}')


@pytest.mark.parametrize('standalone', [False, True])
def test_screen_freeze_audit_and_lock_bound_handoff(paths, simulate, monkeypatch, standalone):
    monkeypatch.setattr(queue, 'RUN_ID', 'example' if standalone else '')
    names = ['prepare', 'pretrain', 'fit_eea_0', 'fit_eea_1', 'freeze',
             'test_eea_0', 'test_eea_1', 'audit']
    registered = [unit(name, name not in ('prepare', 'freeze', 'audit')) for name in names]
    if not standalone:
        queue.write(queue.CAMPAIGN/'28/r1/audit.json', dict(exit=0))
        last_log = paths/'logs/ua3d_optimization_20261124/28/r1'
        last_log.mkdir(parents=True)
        (last_log/'controller.exit').write_text('0\n')

    def require_completed_screen():
        assert not standalone
        with (queue.CAMPAIGN/'gpu_controller.lock').open('a') as lock:
            with pytest.raises(BlockingIOError):
                fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)

    def run_after_base():
        assert queue.read(queue.OUT/'status.json')['status'] == 'COMPLETE'
        with (queue.CAMPAIGN/'gpu_controller.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (queue.LOG/'handoff.lock').open('a') as lock:
            with pytest.raises(BlockingIOError):
                fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        handoffs.append(True)

    handoffs = []
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    monkeypatch.setattr(queue.subprocess, 'check_output', lambda *args, **kwargs: 'Uni-Poly\n')
    monkeypatch.setattr(queue, 'units', lambda: iter(registered))
    monkeypatch.setitem(sys.modules, 'scripts.opt_base_retrain',
                        SimpleNamespace(require_completed_screen=require_completed_screen))
    monkeypatch.setitem(sys.modules, 'scripts.opt_combo_handoff', SimpleNamespace(run_after_base=run_after_base))
    queue.run_queue()
    launches = {name: when for name, when, _ in simulate.launched}
    assert list(launches) == names
    assert simulate.ended['fit_eea_1'] <= launches['freeze']
    assert simulate.ended['freeze'] <= launches['test_eea_0']
    assert simulate.ended['test_eea_1'] <= launches['audit']
    assert handoffs == ([] if standalone else [True])
