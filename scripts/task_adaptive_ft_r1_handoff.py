"""Collect drained worker exits and resume only unstarted folds on the four authorized GPUs."""
import fcntl
import os
from pathlib import Path
import signal
import time

from scripts.base_optimization_r1_analysis import job
from scripts.base_optimization_r1_controller import SHARED_GPU_LOCK
from scripts.base_optimization_r1_protocol import sha, write
from scripts.periodic_opt_device import UUIDS, gpu
from scripts.task_adaptive_ft_r1_controller import complete, finalize, record_failure, schedule
from scripts.task_adaptive_ft_r1_protocol import (
    FOLDS, HANDOFF, LOG, MANIFEST, OUT, PAUSE, REGISTRY, SEARCH, commit, read,
)
from src.training.glt_dual_runtime import require_tmux


def process_state(pid):
    # /proc stat fields 3 (state), 4 (parent), 22 (start time), and 52 (wait status).
    fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
    return dict(state=fields[0], parent=int(fields[1]), start_ticks=int(fields[19]), raw_exit=int(fields[49]))


def drain(paused):
    owner = paused['controller']
    pid = owner['pid']
    states = {}
    while True:
        parent = process_state(pid)
        if parent['state'] != 'T' or parent['start_ticks'] != owner['start_ticks']:
            raise ValueError('the old admissions process is no longer the verified stopped writer')
        for child in paused['children']:
            worker = process_state(child['pid'])
            if (worker['parent'], worker['start_ticks']) != (pid, child['start_ticks']):
                raise ValueError('old worker process identity changed')
            states[child['pid']] = worker
        if all(worker['state'] == 'Z' for worker in states.values()):
            break
        time.sleep(2)
    receipts = []
    for row in paused['previous_status']['running']:
        arm, task, fold = row['unit']
        path = LOG/'fit'/arm/task/f'fold{fold}'
        saved = read(path/'job.json')
        if saved != row or (path/'worker.exit').exists():
            raise ValueError('the old worker receipt changed or was already closed')
        raw_exit = states[row['pid']]['raw_exit']
        code = os.waitstatus_to_exitcode(raw_exit)
        updated = {**saved, 'exit': code, 'end': time.time(),
                   'wait_status': raw_exit, 'exit_source': 'unreaped child proc stat'}
        write(path/'job.json', updated)
        with (path/'worker.exit').open('x') as file:
            file.write(f'{code}\n')
        receipts.append(updated)
    if process_state(pid)['start_ticks'] != owner['start_ticks']:
        raise ValueError('the stopped admission process changed before handoff termination')
    # SIGTERM is pending before SIGCONT, so the stopped dispatcher cannot admit a new fold.
    os.kill(pid, signal.SIGTERM)
    try:
        os.kill(pid, signal.SIGCONT)
    except ProcessLookupError:
        pass  # SIGTERM has already taken effect.
    old_exit = LOG/'workflow.exit'
    while not old_exit.exists() or not old_exit.read_text().strip():
        time.sleep(.2)
    if old_exit.read_text().strip() != '143':
        raise ValueError('old controller wrapper did not record the expected SIGTERM exit')
    return receipts


def resume():
    require_tmux()
    paused = read(PAUSE)
    if (HANDOFF.exists() or (OUT/'frozen.json').exists()
            or paused['new_devices'] != [0,1,2,3] or paused['max_ft_test_slots'] != 4):
        raise ValueError('handoff cannot repeat or extend the registered GPU allocation')
    physical = paused['new_devices']
    uuids = {str(card): gpu(card)['uuid'] for card in physical}
    receipts = drain(paused)
    if any(row['exit'] != 0 for row in receipts):
        raise RuntimeError('old in-flight folds include a real nonzero exit; review preserved evidence')
    with (OUT/'writer.lock').open('a') as writer, SHARED_GPU_LOCK.open('a') as lease:
        fcntl.flock(writer, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(lease, fcntl.LOCK_EX)
        try:
            pending = []
            prior_success = []
            confirmations = ('S43','S44')
            for task, fold in FOLDS:
                for arm in confirmations:
                    path = LOG/'fit'/arm/task/f'fold{fold}'
                    result = OUT/'fit'/arm/task/f'fold{fold}'
                    unit = (arm, task, fold)
                    if path.exists():
                        row, state = job('fit', *unit, out=OUT, log=LOG)
                        if row['execution_commit'] != read(REGISTRY)['execution_commit']:
                            raise ValueError('previous successful job belongs to a different execution')
                        prior_success.append(dict(unit=unit, completed_updates=state['completed_updates'],
                                                  physical_gpu=row['physical_gpu'], exit=row['exit']))
                    elif result.exists():
                        raise ValueError('unstarted fold already has a partial artifact')
                    else:
                        pending.append(unit)
            old_count = paused['previous_status']['done']+len(receipts)
            if len(prior_success) != old_count or len(pending)+len(prior_success) != 70:
                raise ValueError('drained confirmation fold inventory changed')
            owner = read(OUT/'controller.json')
            selection = read(OUT/'task_config_selection.json')
            if selection['time'] >= paused['time'] or selection['execution_commit'] != owner['execution_commit']:
                raise ValueError('task selection does not predate the resource handoff')
            dispatch = read(MANIFEST)
            for arm in confirmations:
                seed = int(arm[1:])
                for task, spec in dispatch['fit'][arm]['task_specs'].items():
                    expected = selection['task_configs'][task]
                    if spec != {**expected, 'fit': {**expected['fit'], 'root_seed': seed}}:
                        raise ValueError('confirmation recipe changed at handoff')
            write(HANDOFF, dict(time=time.time(), pause_time=paused['time'], original_start=owner['start'],
                original_execution_commit=owner['execution_commit'], execution_commit=commit(),
                original_controller_signal=-signal.SIGTERM, original_wrapper_exit=143,
                original_devices=[2], physical_gpus=physical, gpu_uuids=uuids, per_gpu_ft_test_slots=4,
                per_gpu_pt_slots=2, new_pt_updates=0, scheduler_pid=os.getpid(),
                training_restarts=0, task_selection_sha256=sha(OUT/'task_config_selection.json'),
                drained_workers=receipts, prior_success=prior_success, pending=pending))
            schedule('seed_confirmation_four_gpu', 'fit', pending)
            outcomes = {task: read(OUT/f'{task}_analysis.json') for task in SEARCH}
            finalize(read(REGISTRY)['r0_units'], outcomes, selection['task_configs'], confirmations)
            complete(owner['start'])
        except BaseException:
            record_failure()
            raise


if __name__ == '__main__':
    resume()
