"""Single, resumable, resource-bounded dispatcher. One invocation per sealed stage."""
import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess as sp
import sys
import time

from scripts.chainmap_common import (
    ROOT, LOG, OUT, CACHE, PLAN, GPU, ADMIT, STOP, append, write, read_json, sha256,
    iso, host, require, headroom, protected)
from scripts import gpu_slots

stop_signal = None


def halt(sig, frame):
    global stop_signal
    stop_signal=sig


def usage():
    cmd=['du','-sc','-B1','logs','results']
    both=sp.check_output(cmd,text=True)
    data=int(sp.check_output(['du','-s','-B1',str(CACHE)],text=True).split()[0])
    total=int(both.rstrip().splitlines()[-1].split()[0])
    append(OUT/'inspection.jsonl',dict(utc=iso(),cmd=cmd,du=both,total=total,cache=data,host=host()))
    require(data<180_000_000_000,'cache budget')
    require(total<300_000_000_000,'disk review required')


def gpu_inventory():
    def smi(section,fields):
        return [x.split(', ') for x in sp.check_output(
            ['nvidia-smi','-i','2,3',f'--query-{section}={fields}','--format=csv,noheader,nounits'],
            text=True,timeout=15).strip().splitlines() if x]
    result={}
    for index,uuid,free,load,temp in smi('gpu','index,uuid,memory.free,utilization.gpu,temperature.gpu'):
        index=int(index)
        require(GPU.get(index)==uuid,'physical GPU mapping changed')
        result[index]=dict(uuid=uuid,free=int(free),util=int(load),temp=int(temp),apps=[])
    require(set(result)==set(GPU),'missing GPU')
    for uuid,pid,mem in smi('compute-apps','gpu_uuid,pid,used_gpu_memory'):
        for card in result.values():
            if card['uuid']==uuid:
                card['apps'].append([int(pid),mem])
    return result


def sources():
    return {str(p.relative_to(ROOT)):sha256(p) for d in ('src','scripts','tests')
            for p in sorted((ROOT/d).rglob('*.py')) if p.is_file()}


def charge_limit(jobs,name):
    """Charge full jobs on admission. Unknown work is charged at its upper bound."""
    prefix=name.split('-',1)[0]+'-'
    limits={'P-':(3,1),'O-':(3,1),'fit-':(210,6),'solve-':(210,1),'test-':(210,0)}
    if prefix not in limits:
        return
    group=[j['name'] for j in jobs.values() if j['name'].startswith(prefix) and not j.get('no_algorithm')]
    base,margin=limits[prefix]
    projected=group+[name]
    require(len(set(projected))<=base and len(projected)-len(set(projected))<=margin,
            'cumulative attempt limit '+prefix)
    require(all(j['name']!=name or j['exit'] not in (None,0) for j in jobs.values()),'occupied work unit')


class Controller:
    def __init__(self,stage,revision):
        self.stage,self.revision=stage,revision
        self.active={}
        self.errors=[]
        self.jobs=read_json(OUT/'jobs.json') if (OUT/'jobs.json').exists() else {}
        require(all(e.get('exit') is not None for e in self.jobs.values()),'unreconciled worker')
        self.run=OUT/'control'/revision
        self.run.mkdir(parents=True)
        self.start=iso()
        self.last_status=self.last_du=0
        self.ref=sources()
        import zipfile
        with zipfile.ZipFile(self.run/'source.zip','x',compression=zipfile.ZIP_DEFLATED) as z:
            for f in list(self.ref)+['CURRENT_PLAN.md','AGENTS.md','TDL_PH_SURFACE_IDEAS.md']:
                z.write(ROOT/f,f)
        write(self.run/'start.json',dict(plan=PLAN,revision=revision,stage=stage,utc=self.start,cwd=str(ROOT),
              argv=sys.argv,exec=sys.executable,pid=os.getpid(),tmux=os.environ['TMUX_PANE'],
              sha=sha256(self.run/'source.zip'),files=self.ref,plan_sha=sha256(ROOT/'CURRENT_PLAN.md'),
              head=sp.check_output(['git','rev-parse','HEAD'],text=True).strip(),
              git=sp.check_output(['git','status','--short'],text=True),devices=gpu_inventory(),
              locks=sp.check_output(['lslocks'],text=True),host=host()))
        self.publish('RUNNING')

    def publish(self,status,reason=''):
        progress={}
        for path in [CACHE/'progress.json', *sorted(OUT.glob('*progress*.json'))]:
            if path.exists():
                progress[path.name]=read_json(path)
        for key in self.active:
            name=self.jobs[key]['name']
            if name.startswith(('P-','O-')):
                path=OUT/'pretrain'/name[0]/name[2:]/'consumption.json'
            elif name.startswith('fit-'):
                path=OUT/'parent'/name[4:]/'consumption.json'
            else:
                continue
            if path.is_file():
                data=read_json(path)
                progress[name]={k:data[k] for k in ('attempted','completed','epochs','rows','time','status') if k in data}
        event=dict(plan=PLAN,revision=self.revision,stage=self.stage,status=status,utc=iso(),
             pid=os.getpid(),started=self.start,active=list(self.active),completed=sum(e.get('exit')==0 for e in self.jobs.values()),
             failed=[k for k,e in self.jobs.items() if e.get('exit') not in (None,0)],
             reason=reason,progress=progress,independent_review='PENDING')
        write(OUT/'status.json',event,replace=True)
        self.last_status=time.time()
        if status!='RUNNING':
            write(self.run/'end.json',event)
        print(event,flush=True)

    def check(self):
        if stop_signal or (OUT/'STOP').exists() or time.time()>=STOP:
            raise InterruptedError('stop '+str(stop_signal))
        if time.time()-self.last_du >= 1750:
            usage()
            self.last_du=time.time()

    def tick(self):
        self.check()
        bad=[]
        for key,(proc,log,lease) in list(self.active.items()):
            rc=proc.poll()
            if rc is not None:
                proc.wait()
                log.close()
                if lease is not None:
                    lease.close()
                rec=self.jobs[key]
                rec.update(exit=rc,end=iso(),end_time=time.time())
                append(OUT/'events.jsonl',dict(event='reap',**rec))
                del self.active[key]
                write(OUT/'jobs.json',self.jobs,replace=True)
                if rc:
                    bad.append((key,rc))
        if bad:
            self.errors.extend(bad)
            self.publish('RUNNING',f'failure {bad} holding affected work')
            if self.stage!='train' or any('suite' in key for key,_ in bad):
                self.drain()
                raise RuntimeError('worker failure: '+str(bad))
        if time.time()-self.last_status>25:
            append(OUT/'resources.jsonl',dict(utc=iso(),host=host(),gpu=gpu_inventory(),active=list(self.active)))
            self.publish('RUNNING')

    def launch(self,name,args,cpus=1,gpu=None,stage='cpu'):
        self.check()
        if time.time()>=ADMIT:
            self.drain()
            raise TimeoutError('admission closed with unstarted work')
        key=f'{self.revision}--{name}'
        require(key not in self.jobs,'duplicate job')
        charge_limit(self.jobs,name)
        s=host()
        devices=gpu_inventory()
        append(OUT/'admission.jsonl',dict(utc=iso(),name=key,host=s,gpu=devices,request=gpu,cpus=cpus,
               active=list(self.active),stage=stage))
        if not headroom(s) or sum(self.jobs[k]['cpus'] for k in self.active)+cpus>24:
            return False
        lease=None
        jobfiles=[f for f in self.ref if f.startswith(('src/','scripts/'))]
        require(all(sha256(ROOT/f)==self.ref[f] for f in jobfiles),'training source changed during stage')
        require(not os.environ.get('UNI_POLY_SEED_POLICY'),'unexpected global RNG override')
        if gpu is not None:
            card=devices[gpu]
            local=[self.jobs[k] for k in self.active if self.jobs[k]['gpu']==gpu]
            if card['free']<14336 or card['temp']>=80 or card['util']>95:
                return False
            # Namespace PIDs in nvidia-smi may differ from worker PIDs. Require
            # a verified context marker before sharing with another local job.
            if len(card['apps'])<len(local) or any(not (OUT/'contexts'/(r['key']+'.json')).exists() for r in local):
                return False
            if stage=='pt':
                if local or len(card['apps'])>=2:
                    return False
            elif len(local)>=3 or any(r['stage']=='pt' for r in local) or len(card['apps'])>=4:
                return False
            lease=gpu_slots.reserve(ROOT,GPU[gpu],stage)
            if lease is None:
                return False
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='' if gpu is None else GPU[gpu],CHAINMAP_CPUS=str(cpus),
                 CHAINMAP_JOB=key,CHAINMAP_STAGE=stage,CUDA_DEVICE_ORDER='PCI_BUS_ID',
                 CHAINMAP_FDS=','.join(str(f) for f in lease.fds) if lease else '',
                 PYTHONPATH=str(ROOT),PYTHONDONTWRITEBYTECODE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',
                 OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
                 BLIS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',PYTHONHASHSEED='20261028')
        # Keep any framework caches separate from both model evidence and data/.
        for var,leaf in [('CUDA_CACHE_PATH','cuda'),('XDG_CACHE_HOME','xdg'),('TORCH_HOME','torch'),
                         ('TRITON_CACHE_DIR','triton'),('TORCHINDUCTOR_CACHE_DIR','inductor')]:
            runtime=CACHE/'runtime'/leaf
            require(runtime.resolve()==runtime,'nonlocal framework cache')
            runtime.mkdir(parents=True,exist_ok=True)
            env[var]=str(runtime)
        if gpu is not None:
            (OUT/'contexts').mkdir(exist_ok=True)
        path=LOG/(key+'.log')
        cmd=[sys.executable,'-B','-u',*args]
        rec=dict(key=key,name=name,stage=stage,gpu=gpu,uuid=env['CUDA_VISIBLE_DEVICES'],cpus=cpus,
            slot=lease.name if lease else None,cwd=str(ROOT),cmd=cmd,log=str(path),start=iso(),time=time.time(),exit=None)
        append(OUT/'events.jsonl',dict(event='claim',**rec))
        try:
            handle=path.open('xb')
            proc=sp.Popen(cmd,env=env,stdout=handle,stderr=sp.STDOUT,start_new_session=True,
                          pass_fds=tuple(lease.fds) if lease else ())
        except BaseException:
            if lease:
                lease.close()
            raise
        rec.update(pid=proc.pid)
        self.jobs[key]=rec
        self.active[key]=(proc,handle,lease)
        try:
            rec['start_tick']=int(Path(f'/proc/{proc.pid}/stat').read_text().rsplit(')',1)[1].split()[19])
        except FileNotFoundError:
            rec['start_tick']=None
        write(OUT/'jobs.json',self.jobs,replace=True)
        append(OUT/'events.jsonl',dict(event='launch',**rec))
        self.publish('RUNNING')
        return True

    def drain(self):
        while self.active:
            self.tick()
            if self.active:
                time.sleep(2)

    def solo(self,*args,**kwargs):
        while not self.launch(*args,**kwargs):
            self.tick()
            time.sleep(8)
        self.drain()

    def abort(self):
        for key,(proc,log,lease) in list(self.active.items()):
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
        for key,(proc,log,lease) in list(self.active.items()):
            try:
                rc=proc.wait(timeout=20)
            except sp.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL)
                rc=proc.wait()
            log.close()
            if lease:
                lease.close()
            self.jobs[key].update(exit=rc,end=iso(),end_time=time.time(),interrupted=True)
            append(OUT/'events.jsonl',dict(event='stop',**self.jobs[key]))
            del self.active[key]
        write(OUT/'jobs.json',self.jobs,replace=True)

    def run_stage(self):
        try:
            if self.stage=='prepare':
                self.solo('prepare',['-m','scripts.chainmap_prepare'],cpus=14)
            else:
                from scripts.chainmap_stages import execute
                execute(self)
            self.drain()
            usage()
        except BaseException as e:
            self.abort()
            self.publish('STOPPED',str(e))
            raise
        self.publish('PHASE_COMPLETE')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage')
    p.add_argument('revision')
    opts=p.parse_args()
    protected()
    require(os.environ['CUDA_VISIBLE_DEVICES']=='' and opts.revision.replace('-','').isalnum(),'controller settings')
    for folder in (OUT,CACHE,LOG):
        folder.mkdir(exist_ok=True,parents=True)
    signal.signal(signal.SIGTERM,halt)
    signal.signal(signal.SIGINT,halt)
    with (OUT/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        Controller(opts.stage,opts.revision).run_stage()
