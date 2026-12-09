"""Schedule the registered task search, confirmation, and frozen TEST on physical GPU2."""
from datetime import datetime, timedelta, timezone
import fcntl
import os
import sys
import time
import traceback

from scripts.base_optimization_r1_controller import SHARED_GPU_LOCK, cpu, disk_usage, run_phase, status
from scripts.base_optimization_r1_protocol import TASKS, phasespec, sha, write
from scripts.task_adaptive_ft_r1_analysis import diagnostic, fitted, read_cache
from scripts.task_adaptive_ft_r1_protocol import (
    CFG, CODE, FIVE, FOLDS, LOG, MANIFEST, OUT, PLAN, REGISTRY, SEARCH, SPLITS,
    choose, commit, devices, execution_commits, fold_key, read, specs,
)
from src.training.glt_dual_runtime import require_tmux

BEIJING = timezone(timedelta(hours=8))
WORKER = 'scripts.task_adaptive_ft_r1_fold'
ANALYSIS = 'scripts.task_adaptive_ft_r1_analysis'


def register(phase, arm, entry):
    dispatch = read(MANIFEST)
    if arm in dispatch[phase]:
        raise ValueError(f'duplicate assignment {phase}/{arm}')
    dispatch[phase][arm] = entry
    write(MANIFEST, dispatch)
    if phase == 'fit':
        write(OUT/'configurations'/f'{arm}.json', entry)


def schedule(stage, phase, units):
    run_phase(stage, phase, units=units, out=OUT, log=LOG, plan=PLAN, module=WORKER, devices=devices())


def search(registry, control):
    outcomes = {}
    for task in SEARCH:
        recipes = specs(task)
        reference = next(iter(recipes))
        trained = list(recipes)[1:]
        for arm in trained:
            register('fit', arm, dict(spec=recipes[arm], task=task))
        schedule(task, 'fit', [(arm, task, fold) for fold in FIVE for arm in trained])
        arms = {reference: {fold_key(task,f): control[fold_key(task,f)] for f in FIVE}}
        arms.update({arm: fitted(arm, [(task,f) for f in FIVE]) for arm in trained})
        winner, comparisons = choose(task, arms)
        rows = {}
        for arm, units in arms.items():
            rows[arm] = dict(recipe=recipes[arm], units=units, folds=[
                diagnostic(task, f, units[fold_key(task,f)], registry['parents'][fold_key(task,f)])
                for f in FIVE])
        outcome = dict(task=task, candidates=rows, selected=winner, paired_validation=comparisons,
                       control=reference)
        write(OUT/f'{task}_analysis.json', outcome)
        outcomes[task] = outcome
    return outcomes


def freeze_and_test(registry):
    control = registry['r0_units']
    reference = phasespec('R0')
    register('gap', 'R0', dict(spec=reference, units=control))
    write(OUT/'configurations/R0.json', dict(spec=reference, reuse_verified=True))
    schedule('r0_diagnostics', 'gap', [('R0',task,fold) for task in SEARCH for fold in FIVE])
    for task in SEARCH:
        for fold in FIVE:
            key = fold_key(task,fold)
            path = OUT/'gap/R0'/task/f'fold{fold}'
            control[key].update(train_prediction=str(path/'train_best.npz'),
                                train_at_best=read(path/'metrics.json'))

    outcomes = search(registry, control)
    base_configs = {}
    for task in TASKS:
        data = outcomes.get(task)
        arm = data['selected'] if data else None
        base_configs[task] = data['candidates'][arm]['recipe'] if data else reference
    selection = dict(time=time.time(), execution_commit=commit(), task_configs=base_configs,
        selection_rule='positive mean validation R2 difference and at least 3/5 paired folds improved; '
          'highest mean gain among eligible, shortest fit then arm ID on an exact tie; otherwise R0',
        selected_arms={task: result['selected'] for task,result in outcomes.items()},
        compared_archives='historical TEST was audited separately; task selection reads validation only')
    write(OUT/'task_config_selection.json', selection)

    confirmations = [f'S{s}' for s in CFG['root_seeds'][1:]]
    for group, seed in zip(confirmations, CFG['root_seeds'][1:], strict=True):
        recipes = {t: phasespec(base_configs[t]['id'], base_configs[t], root_seed=seed) for t in TASKS}
        register('fit', group, dict(task_specs=recipes))
    schedule('seed_confirmation', 'fit', [(name,t,f) for t,f in FOLDS for name in confirmations])
    finalize(control, outcomes, base_configs, confirmations)


def finalize(control, outcomes, base_configs, confirmations):
    new = {arm: values['units'] for outcome in outcomes.values()
           for arm, values in outcome['candidates'].items() if arm != outcome['control']}
    new.update({group: fitted(group, FOLDS) for group in confirmations})

    cache = read_cache()
    frozen_units = {'R0': control, **new}
    frozen_units = {arm: {key: unit.copy() for key, unit in units.items()} for arm,units in frozen_units.items()}
    for arm, units in frozen_units.items():
        for key, unit in units.items():
            task, fold = key.split('/')
            indices = sorted(read(SPLITS/f'{task}.json')['folds'][int(fold)]['test_indices'])
            picked = [cache[task][i] for i in indices]
            if sha(unit['best']) != unit['sha256']:
                raise ValueError(f'checkpoint changed before freeze: {arm}/{key}')
            unit.update(indices=indices, keys=[v['key'] for v in picked], smiles=[v['smiles'] for v in picked],
                        available=[v['available'] for v in picked])
            if arm != 'R0':
                unit['test_spec'] = unit['checkpoint_config']['spec']
    final_map = {arm: {fold_key(t,f): arm for t,f in FOLDS} for arm in ('R0', *confirmations)}
    final_map['S42'] = {}
    for task,fold in FOLDS:
        row = outcomes.get(task)
        final_map['S42'][fold_key(task,fold)] = row['selected'] if row and row['selected'] != row['control'] else 'R0'
    frozen = dict(plan=PLAN, execution_commit=commit(), executions=list(execution_commits()),
                  time=time.time(), task_configs=base_configs,
                  final_map=final_map, units=frozen_units)
    write(OUT/'frozen.json', frozen)
    for arm, units in new.items():
        assigned_specs = {key.split('/')[0]: unit['test_spec'] for key, unit in frozen_units[arm].items()}
        register('test', arm, dict(task_specs=assigned_specs, units=frozen_units[arm]))
    write(OUT/'formal_test_assignment.json', dict(new_test_folds=sum(map(len,new.values())),
          reused_r0_folds=len(control), seed42_reuses=final_map['S42'], frozen_sha256=sha(OUT/'frozen.json')))
    schedule('formal', 'test', [(arm,*task_fold(key)) for arm, units in new.items() for key in units])


def task_fold(key):
    task, fold = key.split('/')
    return task, int(fold)


def main():
    require_tmux()
    OUT.mkdir(parents=True, exist_ok=True)
    LOG.mkdir(parents=True, exist_ok=True)
    with (OUT/'writer.lock').open('a') as writer:
        fcntl.flock(writer, fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'status.json').exists():
            raise FileExistsError('campaign already started or has preserved evidence')
        start = time.time()
        write(OUT/'controller.json', dict(pid=os.getpid(), plan=PLAN, argv=sys.argv, cwd=str(CODE),
            execution_commit=commit(), start=start, beijing=datetime.fromtimestamp(start, BEIJING).isoformat(),
            physical_gpus=[CFG['physical_gpu']], max_slots=CFG['ft_test_slots']))
        try:
            status('historical_review', 'cpu', 'RUNNING', out=OUT, plan=PLAN)
            cpu('preflight', log=LOG, module=ANALYSIS)
            write(MANIFEST, dict(fit={}, gap={}, test={}))
            status('acquire', 'resource', 'WAIT_SHARED_GPU_QUEUE', out=OUT, plan=PLAN)
            with SHARED_GPU_LOCK.open('a') as lease:
                fcntl.flock(lease, fcntl.LOCK_EX)
                freeze_and_test(read(REGISTRY))
            complete(start)
        except BaseException:
            record_failure()
            raise


def complete(start):
    status('audit', 'cpu', 'RUNNING', out=OUT, plan=PLAN)
    cpu('audit', log=LOG, module=ANALYSIS)
    status('closeout', 'complete', 'COMPLETE', out=OUT, plan=PLAN, started=start,
           logs_and_results_bytes=disk_usage(), independent_review='PENDING')


def record_failure():
    failure = read(OUT/'status.json')
    failure.update(status='FAILED', time=time.time(), error=traceback.format_exc())
    write(OUT/'status.json', failure)


if __name__ == '__main__':
    main()
