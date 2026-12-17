"""Sole scheduler. Admit registered queues under per-UUID locks shared with SPSN."""
from collections import Counter
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

from scripts.add_response_common import (ROOT, OUT, LOG, GPU_UUIDS, DEADLINE, read_json, write,
    update, require, sha256, ROOTS)
from scripts.ph_stability_devices import resource_samples
from scripts.gpu_slots import reserve

GIB = 2**30
CARDS = tuple(GPU_UUIDS)
QUEUES = OUT/'queues'


def admit(sample, stage):
    return (sample['host_available'] > 60*GIB and sample['disk_free'] > 128*GIB
            and sample['cpu_load_1m'] < .82*sample['cpu_count'] and sample['io_full_avg10'] < 2.
            and sample['shm_free'] > (4 if stage=='pt' else 1)*GIB
            and sample['gpu_free'] > (15 if stage=='pt' else 7)*GIB)


def claim(devices, stage):
    stack = ExitStack()
    fds, slots = [], []
    try:
        for gpu in devices:
            lease = reserve(ROOT,GPU_UUIDS[gpu],stage)
            if lease is None:
                stack.close()
                return None
            stack.enter_context(lease)
            slots.append(lease.name)
            fds.extend(lease.fds)
        return stack, fds, slots
    except BaseException:
        stack.close()
        raise


def pt_inventory():
    jobs = []
    for source, seed in [(f'P{s}',s) for s in ROOTS] + [('P42replica',42)]:
        jobs.append(dict(key=source, stage='pt', devices=list(CARDS),
                         args=['scripts.add_response_pt','--out',str(OUT/'pretrain'/source),'--seed',str(seed)]))
    return jobs


def publish(name, tasks, after=()):
    require(name.isidentifier() and tasks and len({x['key'] for x in tasks})==len(tasks), 'queue identity')
    tmp = QUEUES/(name+'.pending')
    write(tmp,dict(time=time.time(), after=list(after), tasks=tasks))
    target = tmp.with_suffix('.json')
    os.link(tmp,target)
    tmp.unlink()


def disk_usage():
    sizes = subprocess.check_output(['du','-s','-B1','logs','results'],text=True)
    fields = {s.split()[1]: int(s.split()[0]) for s in sizes.splitlines()}
    with (LOG/'disk.jsonl').open('a') as log:
        print(json.dumps(dict(time=time.time(),total=sum(fields.values()),**fields)),file=log)


def guard():
    if (LOG/'STOP').exists() or time.time() >= DEADLINE:
        raise InterruptedError('quota or stop signal')


def start(name, spec, allocated):
    stack,fds,slots = allocated
    devices = spec['devices']
    stage, args = spec['stage'], spec['args']
    env = os.environ.copy()
    env.pop('UNI_POLY_SEED_POLICY',None)
    if len(devices) == 4:
        require(devices == list(CARDS) and stage=='pt', 'unregistered multi-card topology')
        env.update(UNI_OPT_DATA_PARALLEL='1',UNI_OPT_PHYSICAL_GPU='0',CUDA_VISIBLE_DEVICES='0,1,2,3')
    elif devices:
        require(len(devices)==1, 'one card per downstream job')
        env.update(UNI_OPT_PHYSICAL_GPU=str(devices[0]),CUDA_VISIBLE_DEVICES=GPU_UUIDS[devices[0]])
    else:
        require(stage=='cpu','no card selected')
        env.update(CUDA_VISIBLE_DEVICES='')
    cmd = [sys.executable,'-B','-u','-m',*args]
    path = LOG/name/(spec['key']+'.log')
    path.parent.mkdir(exist_ok=True,parents=True)
    rec = dict(name=name, stage=stage, key=spec['key'], devices=devices,
               uuids=[GPU_UUIDS[i] for i in devices],slots=slots,cmd=cmd,log=str(path),cwd=str(ROOT),
               started=time.time(),exit=None,visible=env['CUDA_VISIBLE_DEVICES'])
    try:
        guard()
        with path.open('x') as log:
            proc = subprocess.Popen(cmd,env=env,pass_fds=fds,stdout=log,stderr=subprocess.STDOUT)
        rec.update(pid=proc.pid)
        return rec,(proc,stack)
    except BaseException:
        stack.close()
        raise


def dispatch():
    require(Path.cwd()==ROOT and os.environ.get('TMUX'), 'require tmux at project root')
    queues, hashes, running, jobs = {}, {}, {}, {}
    finished, failed = set(),set()
    last_disk = last_status = last_resources = 0.
    status = 'STARTED'
    def save():
        counts = {k:dict(Counter(('waiting' if (k+'/'+x['key']) not in jobs else
            'running' if (k+'/'+x['key']) in running else
            'done' if jobs[k+'/'+x['key']]['exit']==0 else 'failed') for x in q['tasks']))
            for k,q in queues.items()}
        update(OUT/'jobs.json',jobs)
        update(OUT/'status.json',dict(time=time.time(),state=status,pid=os.getpid(),counts=counts,
            finished=sorted(finished),failed=sorted(failed),queue_hashes=hashes,
            active=list(running),deadline=DEADLINE))
    def reap():
        changed = False
        for key,(proc,stack) in list(running.items()):
            if proc.poll() is None:
                continue
            changed = True
            rec = jobs[key]
            rec.update(exit=proc.returncode,ended=time.time())
            del running[key]
            stack.close()
            with (LOG/'exits.jsonl').open('a') as log:
                print(json.dumps(rec),file=log)
            if proc.returncode:
                failed.add(rec['name'])
                print('FAILED',key,proc.returncode,rec['log'],flush=True)
        return changed
    try:
        while True:
            guard()
            changed = reap()
            for p in sorted(QUEUES.glob('*.json')):
                if p.stem not in queues:
                    hashes[p.stem] = sha256(p)
                    queues[p.stem] = read_json(p)
                    changed = True
            for name,q in queues.items():
                if name not in failed|finished and all((name+'/'+x['key']) in jobs and
                        jobs[name+'/'+x['key']]['exit']==0 for x in q['tasks']):
                    finished.add(name)
                    changed = True
                    print('COMPLETE',name,flush=True)
            if changed:
                save()  # commit completed prerequisites before new child processes
            if time.time()-last_disk >= 1800:
                disk_usage()
                last_disk=time.time()
            if time.time()-last_resources >= 4 or changed:
                samples = resource_samples(OUT,LOG)
                last_resources = time.time()
                with (LOG/'resources.jsonl').open('a') as log:
                    print(json.dumps(dict(time=last_resources,active=list(running),samples=samples)),file=log)
                blocked = set()
                for name,q in queues.items():
                    if name in finished|failed or not set(q['after']) <= finished:
                        continue
                    for spec in q['tasks']:
                        key = name+'/'+spec['key']
                        stage, devices = spec['stage'],spec['devices']
                        kind = 'pt' if stage=='pt' else 'downstream'
                        if key in jobs or any((d,kind) in blocked for d in devices):
                            continue
                        if not all(admit(samples[d],stage) for d in devices):
                            continue
                        lease = claim(devices,stage)
                        if lease is None:
                            if len(devices)==1:
                                blocked.add((devices[0],kind))
                            continue
                        jobs[key], running[key] = start(name,spec,lease)
                        changed = True
                        # Reserve headroom during cold starts, until actual memory is visible.
                        for d in devices:
                            samples[d]['gpu_free'] -= (9 if stage=='pt' else 3)*GIB
                        for sample in samples.values():
                            sample['host_available'] -= (10 if stage=='pt' else 4)*GIB
                        if devices and len(devices)==4:
                            blocked.update((d,kind) for d in devices)
            status = 'PAUSED_FAILED_QUEUE' if failed else 'RUNNING'
            if changed or time.time()-last_status>=30:
                save()
                last_status = time.time()
            if (OUT/'sealed').exists() and not running and len(finished|failed)==len(queues):
                status='FAILED' if failed else 'COMPLETE'
                save()
                return int(bool(failed))
            time.sleep(.75)
    except BaseException:
        status='INTERRUPTED'
        traceback.print_exc()
        for proc,_ in running.values():
            if proc.poll() is None:
                proc.terminate()
        for proc,_ in running.values():
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        reap()
        save()
        raise


def on_stop(signum,frame):
    signal.signal(signal.SIGTERM,signal.SIG_IGN)
    raise InterruptedError(signum)




def wait_for_receipt(status_path, dependency, parent_pid, timeout=60):
    """An r1 child may start between reap and the atomic ledger publish."""
    deadline = time.monotonic()+timeout
    while True:
        status = read_json(status_path)
        require(status['pid']==parent_pid and dependency not in status['failed'],
                'dependency handoff failed or writer changed')
        if dependency in status['finished']:
            return
        guard()
        if time.monotonic() > deadline:
            raise TimeoutError('controller did not publish '+dependency)
        time.sleep(.05)


def wait_for_r1_writer(argv):
    # r1 already has a live controller. Only its new dependent children need
    # this compatibility barrier, not library imports or independent audits.
    if len(argv)==3 and Path(argv[0]).name=='add_response_manifest.py' and argv[1]=='freeze':
        wait_for_receipt(OUT/'status.json','fit_'+argv[2],os.getppid())
    if len(argv)==6 and Path(argv[0]).name=='add_response_fold.py' and argv[1]=='test':
        queue = Path(argv[3]).relative_to(OUT/'entries').parts[0]
        require(queue in ('test_p123','test_p5'),'unregistered TEST queue')
        wait_for_receipt(OUT/'status.json','freeze_'+queue[5:],os.getppid())


if __name__ != '__main__':
    wait_for_r1_writer(sys.argv)
else:
    signal.signal(signal.SIGTERM,on_stop)
    with (OUT/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(not (OUT/'jobs.json').exists(), 'occupied ledger')
        QUEUES.mkdir(exist_ok=True)
        require((LOG/'cpu_pt.exit').read_text().strip() == '0', 'PT CPU checks incomplete')
        publish('pt_add',pt_inventory())
        raise SystemExit(dispatch())
