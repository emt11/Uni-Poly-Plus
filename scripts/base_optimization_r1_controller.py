"""Run the registered validation search, freeze, TEST, and final CPU audit."""
from collections import deque
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

from scripts.base_optimization_r1_analysis import (
    MANIFEST, choose, freeze, job, summarize_experiment, trained_units,
)
from scripts.base_optimization_r1_protocol import (
    CFG, CODE, FOLDS, HOME, LOG, OUT, PLAN, REGISTRY, commit, fold_key, folder,
    phasespec, read, regularization_specs, sha, write,
)
from scripts.opt_base_retrain_queue import admissible, resource_sample
from scripts.periodic_opt_device import UUIDS
from scripts.run_ua3d_base_ptmid_r1 import environment
from src.training.glt_dual_runtime import require_tmux

GPU = CFG['physical_gpu']
SHARED_GPU_LOCK = HOME/'results/ua3d_optimization_20261124/gpu_controller.lock'
GIB = 2**30
DISK_LIMIT = 300_000_000_000


def disk_usage():
    output = subprocess.check_output(['du','-s','-B1','--',str(HOME/'logs'),str(HOME/'results')],
                                     text=True, timeout=60)
    return sum(int(row.split()[0]) for row in output.splitlines())


def status(stage, phase, value, *, out=OUT, plan=PLAN, **extra):
    write(out/'status.json', dict(plan=plan, stage=stage, phase=phase, status=value,
                                 time=time.time(), **extra))


def cpu(operation, *, log=LOG, module='scripts.base_optimization_r1_analysis'):
    env = environment()
    cmd = [sys.executable, '-u', '-m', module, operation]
    with (log/f'{operation}.log').open('xb') as logfile:
        start = time.time()
        p = subprocess.Popen(cmd, cwd=CODE, env=env, stdout=logfile, stderr=subprocess.STDOUT)
        record = dict(start=start, pid=p.pid, argv=cmd, cwd=str(CODE), cuda_visible_devices='')
        write(log/f'{operation}.job.json', record)
        exit_code = p.wait()
    record.update(end=time.time(), exit=exit_code)
    write(log/f'{operation}.job.json', record)
    (log/f'{operation}.exit').write_text(f'{exit_code}\n')
    if exit_code:
        raise RuntimeError(f'{operation} true exit {exit_code}')


def spawn(phase, unit, *, out=OUT, log_dir=LOG, module='scripts.base_optimization_r1_fold',
          physical=GPU):
    arm, task, fold = unit
    env = environment()
    env.update(CUDA_VISIBLE_DEVICES=str(physical), UNI_OPT_PHYSICAL_GPU=str(physical),
        UNI_OPT_DATA_PARALLEL='0', UNI_OPT_MODEL_PARALLEL='0')
    cmd = [sys.executable,'-u','-m',module,phase,arm,task,str(fold)]
    path = log_dir/phase/arm/task/f'fold{fold}'
    path.mkdir(parents=True, exist_ok=False)
    start = time.time()
    with (path/'worker.log').open('xb') as log:
        p = subprocess.Popen(cmd,cwd=CODE,env=env,stdout=log,stderr=subprocess.STDOUT)
    record = dict(unit=list(unit), argv=cmd, cwd=str(CODE), start=start, pid=p.pid, phase=phase,
        execution_commit=commit(), physical_gpu=physical, gpu_uuid=UUIDS[str(physical)], cuda_visible_devices=str(physical),
        output=str(out/phase/arm/task/f'fold{fold}'), threads=2, loader_workers=0)
    write(path/'job.json',record)
    return p, path, record


def run_phase(stage, phase, names=(), *, units=None, out=OUT, log=LOG, plan=PLAN,
              module='scripts.base_optimization_r1_fold', devices=(GPU,),
              admission_deadline=float('inf'), stop_deadline=float('inf')):
    backlog = deque(units if units is not None else ((arm,t,f) for t,f in FOLDS for arm in names))
    total = len(backlog)
    running, failed = {}, []
    done = 0
    sampled = 0.
    disk = disk_usage()
    disk_sampled = time.time()
    with (log/f'{stage}.{phase}.resources.jsonl').open('x',buffering=1) as record:
        while backlog or running:
            for pid,(proc,path,entry) in tuple(running.items()):
                exit_code = proc.poll()
                if exit_code is None:
                    continue
                entry.update(end=time.time(), exit=exit_code)
                write(path/'job.json',entry)
                (path/'worker.exit').write_text(f'{exit_code}\n')
                del running[pid]
                if exit_code:
                    failed.append(entry)
                else:
                    done += 1
            now = time.time()
            if now >= stop_deadline and running:
                for proc,_,entry in running.values():
                    entry['stop_reason'] = 'phase_deadline'
                    proc.kill()
            if now-sampled >= 12:
                sample, sampled = resource_sample(devices), now
            if now-disk_sampled >= 1800:
                disk, disk_sampled = disk_usage(), now
                record.write(json.dumps(dict(time=now,disk=disk,resources=sample))+'\n')
            if not failed and disk < DISK_LIMIT and now < admission_deadline:
                pressure = sample['io_full'] >= 5 or sample['load1'] >= .6*sample['cpu_count']
                cap = 1 if pressure else CFG['max_fold_slots']
                for card in devices:
                    assigned = [v[2] for v in running.values() if v[2]['physical_gpu']==card]
                    on_card = len(assigned)
                    reserve = sum(not (Path(v['output'])/'consumption.json').exists() for v in assigned)
                    while backlog and on_card < cap and admissible(sample, (12+6*reserve)*GIB, (card,)):
                        worker = spawn(phase, backlog.popleft(), out=out, log_dir=log, module=module, physical=card)
                        running[worker[0].pid] = worker
                        on_card += 1
                        reserve += 1
                        record.write(json.dumps(dict(time=time.time(), launch=worker[2],
                            slots_after_launch=on_card, slot_limit=cap, total_running=len(running),
                            resources=sample))+'\n')
            status(stage,phase,'DRAINING_AFTER_FAILURE' if failed else 'RUNNING',
                out=out,plan=plan,done=done,total=total,queued=len(backlog),running=[v[2] for v in running.values()],
                failed=failed,physical_gpus=list(devices),logs_and_results_bytes=disk,resources=sample)
            if not running and failed:
                raise RuntimeError(f'{phase} failed with {len(failed)} real nonzero worker exits')
            if backlog and not running and now>=admission_deadline:
                raise TimeoutError(f'{phase} admission deadline with {len(backlog)} queued')
            if not running and disk>=DISK_LIMIT:
                raise RuntimeError('project disk threshold reached')
            if backlog or running:
                time.sleep(3)


def register(phase, spec, **extra):
    dispatch = read(MANIFEST)
    name = spec['id'] if 'name' not in extra else extra.pop('name')
    if name in dispatch[phase]:
        raise ValueError('duplicate experiment assignment')
    dispatch[phase][name] = dict(spec=spec, **extra)
    write(MANIFEST, dispatch)
    if phase == 'fit':
        write(OUT/'configurations'/f'{name}.json',dispatch[phase][name])
    return name


def fit_set(stage,specs):
    names = [register('fit',spec) for spec in specs]
    run_phase(stage,'fit',names)
    return {spec['id']:summarize_experiment(spec,trained_units(spec['id'])) for spec in specs}


def variant(name, result):
    # Equal fit parameters and identical BEST artifacts, with a registered comparison label.
    return {**result,'spec':phasespec(name,result['spec']),'physical_train_reused':True}


def search():
    registry = read(REGISTRY)
    specs = regularization_specs()
    regularization = {}
    if registry['r0_reused']:
        reg = specs[0]
        units = registry['r0_units']
        register('gap', reg, units=units)
        run_phase('regularization','gap',['R0'])
        for task,fold in FOLDS:
            _, state = job('gap','R0',task,fold)
            split = read(HOME/'data/splits/mips_paper5_outer'/f'{task}.json')['folds'][fold]
            if state['train_eval_rows'] != len(split['train_indices']) or state['attempted_updates']:
                raise ValueError('R0 training-gap coverage')
            units[fold_key(task,fold)]['train_at_best'] = read(folder('gap','R0',task,fold)/'metrics.json')
        regularization['R0'] = summarize_experiment(reg, units, physical_train_reused=True)
        write(OUT/'configurations/R0.json',dict(spec=reg,reused=True,source=CFG['historical_control'],
                                               audited_units=registry['r0_units']))
        specs = specs[1:]
    regularization.update(fit_set('regularization',specs))
    control = regularization['R0']
    phase1 = choose(regularization,control)
    write(OUT/'regularization_analysis.json',phase1)
    reg_winner = regularization[phase1['selected']]

    s = reg_winner['spec']
    batches = {'B24':variant('B24',reg_winner)}
    batches.update(fit_set('batch',[phasespec('B16',s,batch=16),phasespec('B32',s,batch=32)]))
    phase2 = choose(batches,control)
    write(OUT/'batch_analysis.json',phase2)
    batch_winner = batches[phase2['selected']]

    e110 = phasespec('E110',batch_winner['spec'],epochs=110)
    continuation = {}
    for key,unit in batch_winner['units'].items():
        resume = Path(unit['best']).with_name('resume70.pt')
        if not resume.exists():
            continue
        continuation[key] = dict(path=str(resume.parent),sha256=sha(resume))
    if continuation and len(continuation)!=35:
        raise ValueError('incomplete fold continuation inventory')
    register('fit',e110,continuations=continuation)
    run_phase('convergence','fit',['E110'])
    e90 = phasespec('E90',e110,epochs=90)
    epochs = {'E70':variant('E70',batch_winner),
              'E90':summarize_experiment(e90,trained_units('E110',prefix=True),physical_train_reused=True),
              'E110':summarize_experiment(e110,trained_units('E110'))}
    phase3 = choose(epochs,control)
    phase3['reuse_70_prefix'] = bool(continuation)
    write(OUT/'convergence_analysis.json',phase3)
    winner = epochs[phase3['selected']]

    gate = phase3['versus_r0'][phase3['selected']]
    lr = {'L_CURRENT':variant('L_CURRENT',winner)}
    execute = gate['macro_difference']>0 and gate['improved_folds']>=18
    if execute:
        lr.update(fit_set('learning_rate',[phasespec(name,winner['spec'],**patch)
                                           for name,patch in CFG['lr'].items()]))
    phase4 = choose(lr,control)
    phase4.update(executed=execute,decision=gate,
                  decision_rule='validation macro gain above zero and at least 18/35 improved paired folds')
    write(OUT/'lr_analysis.json',phase4)
    winner = lr[phase4['selected']]

    confirm = fit_set('confirmation',[phasespec('S43',winner['spec'],root_seed=43),
                                      phasespec('S44',winner['spec'],root_seed=44)])
    frozen = freeze(winner, control, confirm)
    for name,spec in frozen['specs'].items():
        register('test',spec,name=name,units=frozen['units'][name])
    return frozen


def main():
    require_tmux()
    OUT.mkdir(parents=True,exist_ok=True)
    LOG.mkdir(parents=True,exist_ok=True)
    with (OUT/'writer.lock').open('a') as writer:
        fcntl.flock(writer,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'status.json').exists():
            raise FileExistsError('campaign already started or evidence already present')
        started = time.time()
        write(OUT/'controller.json',dict(plan=PLAN, pid=__import__('os').getpid(),
            execution_commit=commit(), start=started, argv=sys.argv, cwd=str(CODE), physical_gpus=[GPU],max_slots=4))
        try:
            status('interface','cpu','RUNNING')
            cpu('preflight')
            write(MANIFEST,dict(fit={},gap={},test={}))
            status('acquire','resource','WAIT_SHARED_GPU_QUEUE')
            with SHARED_GPU_LOCK.open('a') as lease:
                fcntl.flock(lease,fcntl.LOCK_EX)
                frozen = search()
                run_phase('formal','test',list(frozen['specs']))
            status('audit','cpu','RUNNING')
            cpu('audit')
            status('closeout','complete','COMPLETE',started=started,
                logs_and_results_bytes=disk_usage(),independent_review='PENDING')
        except BaseException:
            old = read(OUT/'status.json')
            old.update(status='FAILED',time=time.time(),error=traceback.format_exc())
            write(OUT/'status.json',old)
            raise


if __name__ == '__main__':
    main()
