"""Resource-admitted parallel dispatcher for the registered path-degree r1 units."""
import fcntl
from collections import Counter
from contextlib import ExitStack
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

# Fold controllers and their workers use one assigned card per fold.
os.environ['UNI_OPT_DATA_PARALLEL'] = '0'

from scripts.periodic_opt_device import PHYSICAL, PHYSICAL_GPUS, UUID, UUIDS, attempt_gpu, fold_slots_per_gpu, monitored_gpus
from scripts.opt_prune_code import snapshot_lock_path

if os.environ['UNI_OPT_ITEM']=='06':
    from scripts.opt_protocol import PRIMARY
    from scripts.opt_audit import CACHE, LOG, OUT, PLAN, ROOT, UNITS, accounting, environment, freeze, gpu, read, write
    FOLD_MODULE, AUDIT_MODULE = 'scripts.opt_fold', 'scripts.opt_audit'
else:
    from scripts.opt_registry import PRIMARY
    from scripts.opt_evaluation import CACHE, LOG, OUT, PLAN, ROOT, UNITS, accounting, environment, freeze, gpu, read, write
    FOLD_MODULE = 'scripts.opt_residual_fold' if os.environ['UNI_OPT_ITEM'] in ('27','28') else 'scripts.opt_finetune'
    AUDIT_MODULE = 'scripts.opt_evaluation'

FIT_UNITS=tuple(u for u in UNITS if u[0]=='RAW') if os.environ['UNI_OPT_ITEM']=='24' else UNITS

DISPATCH_GPUS = monitored_gpus()
if len(PHYSICAL_GPUS) != 1:
    raise ValueError('each FT and TEST process must use one physical GPU')
PER_GPU = fold_slots_per_gpu()
MAX_SLOTS = PER_GPU * len(DISPATCH_GPUS)
FIT_SLOTS = int(os.environ.get('UNI_OPT_FIT_SLOTS', '1'))
TEST_SLOTS = int(os.environ.get('UNI_OPT_TEST_SLOTS', '1'))
if not 1 <= TEST_SLOTS <= MAX_SLOTS:
    raise ValueError('invalid formal TEST concurrency for this queue')
if not 1 <= FIT_SLOTS <= MAX_SLOTS or (os.environ['UNI_OPT_ITEM'] == '06' and FIT_SLOTS != 1):
    raise ValueError('invalid FT concurrency for this queue')


def phase_limit(phase):
    return {'fit': FIT_SLOTS, 'test': TEST_SLOTS}.get(phase, 1)


POLL_SECONDS = 5
REPORT_INTERVAL = 1800
GIB = 2**30

# The wrapper persists the real fold exit even when its parent controller restarts.
RECEIPT_SHELL = '''
receipt=$1
shift
"$@"
code=$?
printf '%s\n' "$code" > "${receipt}.tmp.$$" && mv "${receipt}.tmp.$$" "$receipt"
exit "$code"
'''


def resources():
    info = Path('/proc/meminfo').read_text().splitlines()
    available = int(next(line for line in info if line.startswith('MemAvailable:')).split()[1]) * 1024
    full = next(line for line in Path('/proc/pressure/io').read_text().splitlines() if line.startswith('full '))
    pressure = float(next(k for k in full.split() if k.startswith('avg10=')).split('=')[1])
    cards = {f'gpu{physical}': gpu(physical) for physical in DISPATCH_GPUS}
    return dict(mem_available=available, load1=os.getloadavg()[0],
                cpus=len(os.sched_getaffinity(0)), io_full_avg10=pressure, disk_free=shutil.disk_usage(OUT).free, **cards)


def admissible(sample, gpu_reserve=12*GIB, physical=PHYSICAL):
    return (sample[f'gpu{physical}']['free'] >= gpu_reserve and sample['mem_available'] >= 32*GIB
            and sample['load1'] <= 0.8*sample['cpus'] and sample['io_full_avg10'] < 10
            and sample['disk_free'] >= 32*GIB)


def start_tick(pid):
    try:
        return int(Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19])
    except (FileNotFoundError, ProcessLookupError):
        return None


def state_of(job):
    path = Path(job['folder'])/'consumption.json'
    return read(path) if path.exists() else None


def ledger(jobs):
    write(OUT/'jobs.json', jobs)
    write(OUT/'budget.json', accounting(jobs))


def status(jobs, phase, running, status_name, sample, reason=None):
    return dict(status=status_name, time=time.time(), phase=phase, fit_done=len(jobs['fit']),
                test_done=len(jobs['test']), physical_gpu=PHYSICAL, gpu_uuid=UUID, physical_gpus=DISPATCH_GPUS,
                concurrency_limit=phase_limit(phase), concurrency_per_gpu=PER_GPU,
                resources=sample, reason=reason,
                running=[dict(key=key, phase=job['phase'], attempt=job['attempt'],
                              pid=job.get('pid'), start_tick=job.get('start_tick'), start=job['start'],
                              physical_gpu=attempt_gpu(job), gpu_uuid=UUIDS[str(attempt_gpu(job))], log=job['log'],
                              consumption=state_of(job)) for key,job in running.items()])


def snapshot(record, event):
    report = dict(record,event=event)
    if event in ('periodic', 'final') and (os.environ.get('UNI_OPT_ADD256_SCRATCH') == '1'
                                          or os.environ.get('UNI_OPT_ADD256_RESTORE') == '1'):
        from scripts.opt_add256_scratch import disk_bytes
        report['disk_bytes'] = disk_bytes()
    if (OUT/'jobs.json').is_file():
        report['budget_including_active_and_failed'] = accounting(read(OUT/'jobs.json'))
    for physical in DISPATCH_GPUS:
        try:
            value = subprocess.check_output(['nvidia-smi','-i',str(physical),'--query-gpu=uuid,utilization.gpu',
                                             '--format=csv,noheader,nounits'],text=True,timeout=5)
            uuid, utilization = value.strip().split(', ')
            if uuid != UUIDS[str(physical)]:
                raise ValueError(f'physical GPU {physical} UUID mismatch')
            report[f'gpu{physical}_utilization_pct'] = int(utilization)
        except (OSError,ValueError,subprocess.SubprocessError) as exc:
            report[f'gpu{physical}_utilization_error'] = repr(exc)
    with (OUT/'monitor.jsonl').open('a') as handle:
        handle.write(json.dumps(report,ensure_ascii=False,allow_nan=False)+'\n')
    print(f"{event} {record['status']} fit={record['fit_done']}/{len(FIT_UNITS)} test={record['test_done']}/{len(UNITS)} active={len(record['running'])}",flush=True)


def launch(jobs, phase, unit, watchers, physical=PHYSICAL):
    arm,task,fold = unit
    key = f'{arm}/{task}/{fold}'
    previous = [j for j in jobs['attempts'] if j['phase']==phase and j['key']==key]
    reboot_retry=(len(previous)==1 and previous[0].get('receipt_state')=='HOST_REBOOT_EXIT_UNKNOWN'
                  and key in jobs.get('approved_reboot_retries',[]) and phase=='fit')
    if previous and not reboot_retry and sum(j['phase']==phase and j['attempt']>1 for j in jobs['attempts']) >= 3:
        raise RuntimeError(f'{phase} retry budget exhausted')
    attempt = len(previous)+1
    if any(j.get('receipt_state')=='HOST_REBOOT_EXIT_UNKNOWN' for j in previous) and not reboot_retry:
        raise RuntimeError('no additional replay authorized for the interrupted fold')
    folder = OUT/phase/arm/task/f'fold{fold}'/f'attempt{attempt}'
    log = LOG/f'{phase}_{arm}_{task}_{fold}_a{attempt}.log'
    receipt = LOG/f'{phase}_{arm}_{task}_{fold}_a{attempt}.exit'
    if folder.exists() or log.exists() or receipt.exists():
        raise FileExistsError(f'output already occupied: {key} attempt {attempt}')
    cmd = [sys.executable,'-m',FOLD_MODULE,phase,arm,task,str(fold),str(folder)]
    job = dict(phase=phase,key=key,attempt=attempt,folder=str(folder),log=str(log),receipt=str(receipt),
               command=cmd,cwd=str(ROOT),start=time.time(),dispatcher='parallel',
               physical_gpu=physical,gpu_uuid=UUIDS[str(physical)])
    env = environment(True, physical)
    jobs['attempts'].append(job)
    write(OUT/'jobs.json',jobs)
    try:
        with log.open('x') as out:
            child = subprocess.Popen(['bash','-c',RECEIPT_SHELL,'path-degree',str(receipt),*cmd],
                                     cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT,
                                     start_new_session=True,close_fds=True)
    except OSError as exc:
        # Popen reports exec failure synchronously via its child-error pipe.
        # The fold has no process exit or optimizer consumption in this case.
        job.update(launch_state='NOT_STARTED', launch_error=repr(exc), exit=None, end=time.time())
        ledger(jobs)
        raise
    watchers[key] = child
    job.update(pid=child.pid,start_tick=start_tick(child.pid))
    write(OUT/'jobs.json',jobs)
    return job


def receipt_of(job, child):
    if 'receipt' not in job:
        raise RuntimeError(f"previous dispatcher has an unresolved exit for {job['key']}")
    receipt = Path(job['receipt'])
    if child is not None:
        code = child.poll()
        if code is None:
            return None
        if not receipt.exists():
            # The wrapper itself died before persisting its child's exit.
            raise RuntimeError(f"wrapper exit {code}, fold exit unresolved for {job['key']}")
        if code != int(receipt.read_text()):
            raise ValueError(f"receipt disagrees with wrapper exit: {job['key']}")
    elif not receipt.exists():
        if job.get('start_tick') and start_tick(job['pid']) == job['start_tick']:
            return None
        raise RuntimeError(f"fold exit unresolved for {job['key']}")
    return int(receipt.read_text()), receipt.stat().st_mtime


def run_phase(jobs, phase, stopping, last_report):
    units=FIT_UNITS if phase=='fit' else UNITS
    held={j['key'] for j in jobs['attempts'] if j['phase']==phase and j.get('receipt_state')=='HOST_REBOOT_EXIT_UNKNOWN'}
    held.difference_update(jobs.get('approved_reboot_retries',[]))
    unresolved = [j for j in jobs['attempts'] if j.get('exit') is None and j.get('launch_state') != 'NOT_STARTED' and j.get('receipt_state')!='HOST_REBOOT_EXIT_UNKNOWN']
    running = {j['key']:j for j in unresolved if j['phase']==phase}
    watchers = {}
    unknown = []
    limit = phase_limit(phase)
    poll = 1 if phase == 'test' and limit > 1 else POLL_SECONDS
    if limit > len(DISPATCH_GPUS) and PER_GPU == 3:
        poll = 0.5 if phase == 'test' else 1
    if len(running)>limit or len(running)!=len(unresolved):
        raise RuntimeError('unresolved or duplicate cross-phase attempts')
    # Completed receipts can span the migration. A live worker cannot change cards.
    active_gpus = [attempt_gpu(j) for j in unresolved if 'receipt' in j and not Path(j['receipt']).exists()]
    if any(physical not in DISPATCH_GPUS for physical in active_gpus):
        raise RuntimeError('unresolved fold dispatch on an unselected physical GPU')
    if any(count > PER_GPU for count in Counter(active_gpus).values()):
        raise RuntimeError('too many unresolved folds dispatched on one physical GPU')
    last_launch = max((j['start'] for j in jobs['attempts']),default=0)
    reason = None
    sample = None
    previous_status = None
    while True:
        for key,job in list(running.items()):
            try:
                result = receipt_of(job,watchers.get(key))
            except (OSError, RuntimeError, ValueError) as exc:
                reason = reason or f'unresolved fold exit: {key}'
                job.update(receipt_state='UNKNOWN', receipt_error=repr(exc), last_checked=time.time())
                unknown.append(key)
                running.pop(key)
                watchers.pop(key,None)
                ledger(jobs)
                record = status(jobs,phase,running,'DRAINING',sample,reason)
                record['unknown_units'] = list(unknown)
                snapshot(record,'unknown_receipt')
                continue
            if result is None:
                continue
            code,end = result
            job.update(exit=code,end=end)
            running.pop(key)
            watchers.pop(key,None)
            if code:
                reason = reason or f"unit {key} exited {code}"
            else:
                jobs[phase][key] = job
            ledger(jobs)
            if code:
                snapshot(status(jobs,phase,running,'DRAINING',sample,reason),'unit_failure')
        reason = reason or stopping.get('reason')
        if reason and not running:
            name = 'STOPPED_UNRESOLVED' if unknown else 'STOPPED_DRAINED'
            record = status(jobs,phase,running,name,sample,reason)
            record['unknown_units'] = list(unknown)
            write(OUT/'status.json',record)
            snapshot(record,'drain_complete')
            return False
        if len(jobs[phase])==len(units) and not running:
            return True
        try:
            sample = resources()
            by_card = {physical: [] for physical in DISPATCH_GPUS}
            for job in running.values():
                by_card[attempt_gpu(job)].append(job)
            open_cards = [physical for physical, same_card in by_card.items()
                          if len(same_card) < PER_GPU and (phase == 'test' or
                              all((state_of(job) or {}).get('completed', 0) > 0 for job in same_card))]
            # A TEST peer on the same card may still be loading its frozen weights.
            assigned = Counter(attempt_gpu(job) for job in jobs['attempts'] if job['phase'] == phase)
            admitted = [physical for physical in sorted(open_cards, key=lambda card: (len(by_card[card]), assigned[card]))
                        if admissible(sample, 12*(1 + (len(by_card[physical]) if phase == 'test' else 0))*GIB, physical)]
            if (not reason and len(running)<limit and
                    time.time()-last_launch>=poll and admitted):
                for unit in units:
                    key = '/'.join(map(str,unit))
                    if key not in jobs[phase] and key not in running and key not in held:
                        running[key] = launch(jobs,phase,unit,watchers,admitted[0])
                        last_launch = time.time()
                        break
        except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as exc:
            reason = reason or f'{type(exc).__name__}: {exc}'
        name = 'DRAINING' if reason else 'RUNNING'
        if not reason and len(running)<limit and open_cards and not admitted:
            name = 'WAIT_RESOURCES'
        record = status(jobs,phase,running,name,sample,reason)
        record['unknown_units'] = list(unknown)
        record['held_interrupted_units'] = sorted(held-set(jobs[phase]))
        if not running and held and len(set(jobs[phase])|held)==len(units):
            record.update(status='WAIT_RETRY_AUTHORIZATION',reason='interrupted units require budget decision')
            write(OUT/'status.json',record)
            snapshot(record,'interrupted_units_pending')
            return False
        write(OUT/'status.json',record)
        if time.time()-last_report[0]>=REPORT_INTERVAL:
            snapshot(record,'periodic')
            last_report[0]=time.time()
        if name!=previous_status:
            snapshot(record,'state_change')
            previous_status=name
        time.sleep(poll)


def main():
    if not os.environ.get('TMUX'):
        raise RuntimeError('run in Uni-Poly tmux')
    handoff = LOG/'queue_handoff.json'
    if handoff.is_file():
        request = read(handoff)
        parent = os.getppid()
        if (request['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
                and request['parent_pid'] == parent and request['parent_tick'] == start_tick(parent)):
            if (OUT/'jobs.json').exists() or not (OUT/'pt_frozen.json').is_file():
                raise RuntimeError('queue handoff outside the registered pre-FT boundary')
            print('Planned queue handoff after PT release, before the first FT dispatch.', flush=True)
            raise SystemExit(75)
    LOG.mkdir(parents=True,exist_ok=True)
    with ExitStack() as locks:
        lock = locks.enter_context((OUT/'writer.lock').open('a'))
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if os.environ.get('UNI_OPT_ADD256_RESTORE') == '1':
            # Standalone BASE holds this lease through its last formal fold.
            shared = ROOT/'results/ua3d_optimization_20261124/gpu_controller.lock'
            owner = locks.enter_context(shared.open('a'))
            try:
                fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                write(OUT/'status.json',dict(status='WAIT_FOLD_QUEUE',phase='fit',time=time.time(),
                      physical_gpu=PHYSICAL,gpu_uuid=UUID,fit_done=0,test_done=0,running=[]))
                fcntl.flock(owner,fcntl.LOCK_EX)
        if (OUT/'audit_started.json').exists() or (OUT/'audit.json').exists():
            raise RuntimeError('final audit already attempted')
        meta=read(CACHE/'metadata.json')
        if ((meta['restored_for'],meta['status'],meta['decoded_rows'],meta['geometry_available'],
             meta['geometry_missing'],meta['new_coordinates'],meta['fp_bytes_matched_rows'])
                != ('UA3D-PATH-DEGREE-20261124-01','COMPLETE',5875,5860,15,0,5875)
                or not read(OUT/'interface.json')['passed']):
            raise ValueError('preparation or interface incomplete')
        with snapshot_lock_path().open('a') as snapshot_lock:
            fcntl.flock(snapshot_lock, fcntl.LOCK_EX)
            src=OUT/'source_snapshot'/f'parallel_{time.time_ns()}'
            src.mkdir(parents=True)
            for script in sorted((ROOT/'scripts').glob('opt_*.py')):
                shutil.copy2(script,src)
            if os.environ['UNI_OPT_ITEM'] == '26':
                shutil.copy2(ROOT/'src/modules/compact_attention.py', src)
            shutil.copy2(ROOT/'src/training/frozen_fold.py', src)
            shutil.copy2(ROOT/'scripts/periodic_opt_device.py',src)
            shutil.copy2(ROOT/'CURRENT_PLAN.md',src)
        jobs=read(OUT/'jobs.json') if (OUT/'jobs.json').exists() else dict(fit={},test={},attempts=[])
        incident=OUT.parent.parent/'incident_20261124_1140/incident.json'
        if os.environ['UNI_OPT_ITEM']=='06' and incident.is_file():
            proof=read(incident)
            for u in proof['unresolved']:
                first=next(j for j in jobs['attempts'] if j['phase']=='fit' and j['key']==u['key'] and j['attempt']==1)
                if (first['start']>=proof['boot_unix'] or first.get('exit') is not None or Path(first['receipt']).exists()
                        or read(Path(first['folder'])/'consumption.json')!=u['ledger']):
                    raise ValueError('interrupted unit conflicts with host reboot evidence')
                first.update(receipt_state='HOST_REBOOT_EXIT_UNKNOWN',exit=None,incident=str(incident))
            approval_path=incident.with_name('retry_authorization.json')
            if approval_path.is_file():
                approval=read(approval_path)
                if (approval['item']!='06' or approval['phase']!='fit' or approval['retry_attempt']!=2
                        or approval['single_gpu_jobs']!=phase_limit('fit') or approval['physical_gpu']!=2
                        or sorted(approval['units'])!=sorted(u['key'] for u in proof['unresolved'])):
                    raise ValueError('incident replay authorization differs from persisted evidence')
                if approval['physical_gpu']==PHYSICAL:
                    jobs['approved_reboot_retries']=approval['units']
                else:
                    jobs.pop('approved_reboot_retries', None)
            ledger(jobs)
        stopping={}
        def drain(sig, frame):
            stopping['reason']=f'controller received {signal.Signals(sig).name}'
        signal.signal(signal.SIGTERM,drain)
        signal.signal(signal.SIGINT,drain)
        expected={f'{arm}/{task}/{fold}' for arm,task,fold in UNITS}
        already_frozen=(OUT/'frozen.json').is_file()
        if already_frozen:
            freeze_info=read(OUT/'frozen.json')
            if (set(jobs['fit'])!={'/'.join(map(str,u)) for u in FIT_UNITS} or set(freeze_info['units'])!=expected
                    or freeze_info['plan']!=PLAN or freeze_info['primary']!=PRIMARY):
                raise ValueError('inherited freeze mismatch')
        elif jobs['test'] or any(j['phase']=='test' for j in jobs['attempts']):
            raise ValueError('inherited TEST attempt without freeze')
        reports=[0.]
        if not already_frozen:
            if not run_phase(jobs,'fit',stopping,reports):
                raise SystemExit(1)
            freeze(jobs)
        if not run_phase(jobs,'test',stopping,reports):
            raise SystemExit(1)
        write(OUT/'audit_started.json',dict(time=time.time(),phase='after complete formal TEST'))
        with (LOG/'final_audit.log').open('x') as stream:
            code=subprocess.call([sys.executable,'-m',AUDIT_MODULE],cwd=ROOT,
                                 env=environment(False),stdout=stream,stderr=subprocess.STDOUT)
        write(OUT/'audit.json',dict(exit=code,time=time.time()))
        record=status(jobs,'audit',{},'AUDIT_FAILED' if code else 'FORMAL_COMPLETE_REVIEW_PENDING',None)
        record['audit_exit']=code
        write(OUT/'status.json',record)
        snapshot(record,'final')
        if code:
            raise SystemExit(code)


if __name__=='__main__':
    main()
