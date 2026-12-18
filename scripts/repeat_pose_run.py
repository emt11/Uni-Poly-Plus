"""Single-writer controller for UA3D-REPEAT-POSE/r1."""
import argparse
import fcntl
import hashlib
import os
import sys
import time
import subprocess
from contextlib import contextmanager
from pathlib import Path
from scripts.gpu_slots import reserve
from scripts.repeat_pose_common import (ROOT,CONFIG,DATA,OUT,LOG,CFG,PLAN,read,write,append,checked,
    require,digest,sha256,iso,host,code,preflight)


@contextmanager
def exclusive(path):
    with path.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield lock


def uid(arm,p,f,t,k):
    require((arm=='G0')==(f is None),'G0 FT collapse')
    return arm+'/'+('-'.join(map(str,(p,t,k) if f is None else (p,f,t,k))))


def sequence(p,f,t,k,passed):
    arms=CFG['neural_arms']
    shift=int(hashlib.sha256(f'{p}-{f}-{t}-{k}'.encode()).hexdigest()[:8],16)%7
    return [a for a in arms[shift:]+arms[:shift] if passed or a in ('N0','N1')]


def claim(root,unit,stage,record):
    if stage=='fit':
        require(not any((root/name).exists() for name in ('frozen.json','seal.json')),'training after freeze')
    else:
        require(stage=='test','stage')
        seal=read(root/'seal.json')
        require(seal['exit']==0 and seal['registration']==record['registration'],'unsealed')
        frozen=read(checked(root/'frozen.json',seal['sha']))
        require(unit in frozen['units'] and frozen['registration']==seal['registration'],'frozen ID')
    dest=root/('bundles' if stage=='fit' else 'predictions')/unit
    dest.mkdir(parents=True,exist_ok=False)
    write(dest/'claim.json',record)
    return dest


def complete(units,jobs,stage):
    require(set(jobs)==set(units) and all(j['exit']==0 and j['stage']==stage for j in jobs.values()),'incomplete '+stage)


def recover(root,stage,units,jobs):
    remaining=[]
    for u in units:
        item=jobs.get(u)
        path=root/('bundles' if stage=='fit' else 'predictions')/u
        if item is None:
            require(not path.exists(),'untracked claim '+u)
            remaining.append(u)
        else:
            require(item['exit']==0 and item['stage']==stage,'interrupted '+u)
            checked(path/'receipt.json',item['receipt'])
    return remaining


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('phase',choices=['preflight','prepare','register','run'])
    ap.add_argument('--plan',type=Path,required=True)
    args=ap.parse_args()
    require(args.plan.resolve()==CONFIG and Path.cwd()==ROOT and PLAN=='UA3D-REPEAT-POSE/r1','scope')
    require(all(p==p.resolve() for p in (DATA,OUT,LOG)),'unsafe output')
    with exclusive(OUT/'controller.lock') as lock:
        if args.phase=='preflight':
            return preflight()
        require(os.environ.get('TMUX') and read(OUT/'preflight.json')['config']==CFG and
            (LOG/'suite.exit').read_text().split()[0]=='0','protocol')
        if args.phase=='prepare':
            from scripts.repeat_pose_inputs import prepare
            return prepare()
        if args.phase=='register':
            from scripts.repeat_pose_register import register
            return register()
        return dispatch(lock)


def inventory():
    def query(section,fields):
        out=subprocess.check_output(['nvidia-smi','-i','2,3',f'--query-{section}={fields}',
            '--format=csv,noheader,nounits'],text=True,timeout=15)
        return [line.split(', ') for line in out.splitlines() if line]
    cards={}
    for i,h,free,util,temp in query('gpu','index,uuid,memory.free,utilization.gpu,temperature.gpu'):
        require(CFG['gpu'][i]==h,'GPU identity')
        cards[i]=dict(uuid=h,free=int(free),util=int(util),temp=int(temp),apps=[])
    require(set(cards)=={'2','3'},'GPU scope')
    for h,pid,mem in query('compute-apps','gpu_uuid,pid,used_gpu_memory'):
        for card in cards.values():
            if card['uuid']==h:
                card['apps'].append([int(pid),mem])
    return cards


def capacity(card,local,limit):
    return (len(local)<limit and len(card['apps'])==len(local) and card['temp']<80
            and card['free']>=14336 and card['util']<=95 and
            all(time.time()-j['start']>12 for j in local))


def receipt(stage,key):
    return OUT/('bundles' if stage=='fit' else 'predictions')/key/'receipt.json'


def inspection():
    sizes=subprocess.check_output(['du','-sc','-B1','logs','results'],text=True)
    used=int(sizes.splitlines()[-1].split()[0])
    append(OUT/'inspection.jsonl',dict(utc=iso(),usage=sizes,resources=host(),cards=inventory()))
    require(used<=300000000000,'storage review required')
    return used


def dispatch(lock):
    import signal
    from collections import deque
    from scripts.repeat_pose_worker import registry
    reg,h=registry()
    jobs_path=OUT/'jobs.json'
    jobs=read(jobs_path) if jobs_path.exists() else dict(fit={},test={},control={})
    active={}
    stopped=[]
    def halt(signum,frame):
        stopped.append(signum)
    for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):
        signal.signal(sig,halt)
    stamp=0
    used=inspection()
    last_du=time.time()

    def record(status,reason=None):
        nonlocal stamp,last_du,used
        now=time.time()
        if now-last_du>=1800:
            used=inspection()
            last_du=now
        completed={s:sum(j['exit']==0 for j in jobs[s].values()) for s in ('fit','test')}
        attempts={s:len(jobs[s]) for s in ('fit','test')}
        updates=sum(j['updates'] for j in jobs['fit'].values() if j.get('updates') is not None)
        for key,(proc,lease,j) in active.items():
            p=OUT/'bundles'/key/'consumption.json'
            if j['stage']=='fit' and p.exists():
                updates+=read(p)['steps']
        reserved=sum(j['steps'] for j in jobs['fit'].values())
        elapsed=sum(j['end']-j['start'] for s in ('fit','test') for j in jobs[s].values() if j['exit']==0)
        obj=dict(plan=PLAN,registration=h,revision='r1-gp4',status=status,reason=reason,utc=iso(),pid=os.getpid(),
            completed=completed,active=list(active),updates=updates,formal_test='COMPLETE' if
            completed['test']==len(reg['units']) else 'INCOMPLETE',independent_review='PENDING')
        budget=dict(planned=reg['counts'],attempts=attempts,updates=updates,reserved_updates=reserved,
            rows=sum(j.get('rows',0) for j in jobs['test'].values()),elapsed_worker_seconds=elapsed+sum(j['end']-j['start'] for j in jobs.get('failed_processes',[])),
            initial_utc=CFG['start_utc'],deadline=CFG['deadline'],predicted_state_bytes=48573187,
            disk_estimate_max_best=1470*51000000,logs_results_last_du=used,section10_excluded=CFG['section10_excluded'],
            new_pretraining=0,new_conformers=0,new_quantum=0,new_surface=0,new_ph=0,
            completed=completed,resource_log='resources.jsonl',preparation=jobs.get('preparation',{}))
        write(jobs_path,jobs,replace=True)
        write(OUT/'budget.json',budget,replace=True)
        write(OUT/'status.json',obj,replace=True)
        append(OUT/'resources.jsonl',dict(**obj,host=host(),gpu=inventory()))
        stamp=now
        print(obj,flush=True)

    def finish(key,kill=False):
        proc,lease,j=active[key]
        if kill and proc.poll() is None:
            proc.terminate()
        try:
            rc=proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            rc=proc.wait()
        lease.close()
        del active[key]
        j.update(exit=rc,end=time.time())
        append(OUT/'events.jsonl',j)
        path=receipt(j['stage'],key)
        if rc==0:
            r=read(path)
            require(r['unit']==key and r['uuid']==j['uuid'] and r['registration']==h and r['steps']==j['steps'],'receipt')
            j.update(receipt=sha256(path),peak=r['peak'],updates=r['steps'],rows=r.get('n',0))
        else:
            p=path.parent/'consumption.json'
            if j['stage']=='fit' and p.exists():
                j.update(updates=read(p)['steps'],last_attempted=read(p)['attempted'])

    def execute(stage):
        pending=deque(recover(OUT,stage,reg['order'],jobs[stage]))
        phase='FITTING' if stage=='fit' else 'FORMAL_TEST'
        record(phase)
        failure=None
        while active or pending:
            require(not stopped,'stop signal')
            changed=False
            for key,(p,lease,j) in list(active.items()):
                if p.poll() is not None:
                    finish(key)
                    changed=True
                    if j['exit']!=0:
                        failure=key
            if failure and not active:
                raise RuntimeError('failed job '+failure)
            for i,uuid in CFG['gpu'].items():
                if not pending or failure or stopped:
                    break
                local=[j for _,_,j in active.values() if j['gpu']==i]
                if len(local)>=CFG['max_per_gpu'] or any(time.time()-j['start']<12 for j in local):
                    continue
                resources=host()
                cards=inventory()
                if (resources['ram']<48*2**30 or resources['cpu']>.75 or resources['io']>8 or resources['disk']<120*2**30
                    or not capacity(cards[i],local,CFG['max_per_gpu'])):
                    continue
                lease=reserve(ROOT,uuid,'ft' if stage=='fit' else 'test')
                if not lease:
                    continue
                key=pending[0]
                require(key not in jobs[stage] and not stopped,'duplicate or stop')
                u=reg['units'][key]
                cmd=[sys.executable,'-B','-m','scripts.repeat_pose_worker',stage,key]
                path=LOG/stage/(key+'.log')
                path.parent.mkdir(exist_ok=True,parents=True)
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,CUDA_DEVICE_ORDER='PCI_BUS_ID',
                    POSE_FDS=','.join(map(str,lease.fds)),POSE_JOB=stage+'/'+key)
                j=dict(unit=key,gpu=i,uuid=uuid,stage=stage,steps=u['expected_steps'] if stage=='fit' else 0,
                    start=time.time(),exit=None,log=str(path),command=cmd,cwd=str(ROOT),slot=lease.name)
                append(OUT/'admission.jsonl',dict(**j,host=resources,cards=cards,local=len(local)))
                try:
                    with path.open('x') as log:
                        proc=subprocess.Popen(cmd,env=env,pass_fds=(*lease.fds,lock.fileno()),stdout=log,stderr=subprocess.STDOUT)
                except BaseException:
                    lease.close()
                    raise
                j['pid']=proc.pid
                jobs[stage][key]=j
                active[key]=(proc,lease,j)
                pending.popleft()
                append(OUT/'events.jsonl',j)
                changed=True
            if changed or time.time()-stamp>60:
                record('DRAINING' if failure else phase,failure)
            time.sleep(2)
        complete(reg['units'],jobs[stage],stage)
        record(phase)

    def control(name,module,*params):
        require(name not in jobs['control'] and not stopped,'control replay')
        cmd=[sys.executable,'-B','-m',module,*params]
        with (LOG/(name+'.log')).open('x') as stream:
            j=dict(start=time.time(),command=cmd,exit=None)
            proc=subprocess.Popen(cmd,pass_fds=(lock.fileno(),),stdout=stream,stderr=subprocess.STDOUT)
            j['pid']=proc.pid
            jobs['control'][name]=j
            record(name.upper())
            while proc.poll() is None:
                if stopped:
                    proc.terminate()
                time.sleep(1)
            j.update(exit=proc.wait(),end=time.time())
        record(name.upper())
        require(j['exit']==0,name+' failed')

    try:
        jobs['preparation']={p.stem:dict(exit=int(p.read_text().split()[0]),end=p.read_text().split()[1],
            start=p.with_suffix('.start').read_text()) for p in LOG.glob('*.exit') if p.stem!='run-gp4'}
        if not (OUT/'seal.json').exists():
            require(not jobs['test'] and not (OUT/'frozen.json').exists(),'training forbidden')
            execute('fit')
            control('seal','scripts.repeat_pose_worker','seal')
            frozen=read(OUT/'frozen.json')
            require(frozen['registration']==h and set(frozen['units'])==set(reg['units']),'freeze scope')
            for key,info in frozen['units'].items():
                checked(OUT/'bundles'/key/'best.pt',info['sha'])
            write(OUT/'seal.json',dict(exit=jobs['control']['seal']['exit'],registration=h,sha=sha256(OUT/'frozen.json'),
                       time=time.time(),utc=iso()))
            record('FROZEN')
        execute('test')
        control('score','scripts.repeat_pose_score')
        control('audit','scripts.repeat_pose_audit')
        record('COMPLETE')
    except BaseException as exc:
        for key in list(active):
            finish(key,True)
        record('BLOCKED',repr(exc))
        raise


if __name__=='__main__':
    main()
