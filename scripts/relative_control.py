"""One writer, frozen study and bounded admission for the Relative experiment."""
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

from scripts.run_spsn import (query_cards,context_counts,environment,read,write,sha,
                              SEEDS,WORKTREE,BASELINE,TASKS)
from scripts.spsn_recover import host_state,REGISTRATION
from scripts.gpu_slots import reserve
from scripts.relative_inputs import SPSN,MANIFEST
from src.training.relative_gp import ARMS,STEPS
from src.modules.relative import ARMS as ENC

ID = 'UA3D-RELATIVE-20261212/r1'
EXPERIMENT = 'results/ua3d_spsn_20261211'
CHAIN = 'results/ua3d_chain_20261212/r2/status.json'
CODE = ['scripts/relative_control.py','scripts/relative_inputs.py','scripts/relative_worker.py',
        'scripts/relative_sp_batch.py','scripts/relative_physics.py','scripts/relative_chem.py',
        'src/dataset/relative_contacts.py','src/modules/relative.py','src/training/relative_gp.py',
        'scripts/spsn_recover.py','scripts/run_spsn.py','scripts/gpu_slots.py','tests/test_relative.py']


def need(ok,message):
    if not ok:
        raise ValueError(message)


def groups(stage):
    if stage=='pt':
        return [(a,s) for s in SEEDS for a in ENC]
    if stage=='base':
        return [('BASE',s) for s in SEEDS]
    return [(a,s) for s in SEEDS for a in ARMS]


def units():
    return [f'{a}/{s}/{t}/{f}' for a,s in groups('ft') for t in TASKS for f in range(5)]


def admission(pt,host,card,contexts,active,other_ft):
    if (host['ram_gib']<56 or host['shm_gib']<2 or host['load']>.70 or host['io_full']>4.
            or host['memory_full']>.8 or card['temp_c']>=78 or card['free_mib']<18000):
        return 0
    if (not pt and other_ft) or other_ft>4:
        return 0
    foreign = max(0,contexts-active-(other_ft if pt else 0))
    lim = 2 if pt else 4
    if host['ram_gib']<80 or card['temp_c']>=72 or host['io_full']>2:
        lim = 1
    return max(0,min(lim-active-foreign,6-max(contexts,active+other_ft)))


def make_registration(root):
    project = root.parents[2]
    old = project/EXPERIMENT
    need(sha(old/'r1/registration.json')==REGISTRATION,'original registration')
    original = read(old/'r1/registration.json')
    need(sha(project/SPSN/'manifest.json')==MANIFEST,'input manifest')
    rows = read(project/SPSN/'manifest.json')['tasks']
    checks = ['contacts_r2','chemical']
    if (root/'cpu.exit').read_text().strip()!='0':
        need('1 failed, 9 passed' in (root/'cpu.log').read_text() and
             '5 passed' in (root/'cpu_r2/cpu.log').read_text(),'targeted CPU receipts')
        checks.append('cpu_r2/cpu')
    for name in checks:
        need((root/(name+'.exit')).read_text().strip()=='0','preflight '+name)
    checksums = read(old/'r5/handover.json')['inherited_sha256']
    base = {}
    for s in SEEDS:
        path = old/f'r1/jobs_r2/pt/BASE/{s}/output/deploy.pt'
        need(sha(path)==checksums[f'pt/BASE/{s}'],'parent PT')
        base[s] = dict(file=str(path.relative_to(project)),sha=checksums[f'pt/BASE/{s}'])
    counts,splits = {},{}
    for t in TASKS:
        f = project/f'data/splits/mips_paper5_outer/{t}.json'
        splits[t] = sha(f)
        full = list(range(len(rows[t])))
        folds = read(f)['folds']
        need(len(folds)==5 and sorted(i for x in folds for i in x['test_indices'])==full,'outer CV '+t)
        counts[t] = []
        for fold,x in enumerate(folds):
            parts = {k:x[k+'_indices'] for k in ('train','validation','test')}
            need(sorted(sum(parts.values(),[]))==full and fold==x['fold'],'fold roles')
            need(original['units'][f'A5/42/{t}/fold{fold}']['split_sha256']==splits[t],'paper split SHA')
            counts[t].append({k:len(v) for k,v in parts.items()})
    inputs = {k:sha(root/f'contacts_r2/{k}.json') for k in ('pt','views')}
    inputs['chemical'] = sha(root/'chemical/manifest.json')
    need(len(units())==630 and sum(map(len,rows.values()))==5875,'study size')
    return dict(plan=ID,time=time.time(),roots=SEEDS,arms=ARMS,primary='H',reference='G',
                base=base,counts=counts,splits=splits,cards=original['cards'],units=units(),
                code={f:sha(WORKTREE/f) for f in CODE},inputs=inputs,seed_rule='PT root, GP unique fit',
                goals=dict(absolute=.810,historical=BASELINE,delta=.010,retain_delta=.003),
                budget=dict(pt=12,pt_steps=36864,encode=3,ft=630,ft_steps=630*STEPS,
                            test=630,test_rows=105750),best='final',aggregation='fold, task, root')


def complete_fit(root,reg,inputs,book):
    need(set(book)==set(reg['units']) and len(book)==630,'incomplete fit set')
    frozen = {}
    for key in reg['units']:
        folder = root/'ft'/key
        rec = read(folder/'receipt.json')
        need(rec['key']==key and rec['inputs']==inputs and rec['steps']==STEPS and
             rec['stage']=='ft' and rec['end']<=book[key]['end'] and book[key]['exit']==0
             and rec['sha']==sha(folder/'best.pt'),'unverified fit '+key)
        frozen[key] = dict(file=str((folder/'best.pt').relative_to(root)),sha=rec['sha'])
    return dict(models=frozen,inputs=inputs,time=time.time())


class Study:
    def __init__(self,root,reg):
        self.root,self.reg,self.project = root,reg,root.parents[2]
        self.spsn = self.project/EXPERIMENT/'r5'
        self.ledger,self.active = {},{}
        self.reservations = {}
        self.last,self.disk_at,self.space = 0.,0.,0
        self.stage = 'INIT'
        self.hold = None
        self.failed = []
        self.registration = sha(root/'registration.json')
        self.inputs,self.freeze = None,None

    def record(self):
        now = time.time()
        if now-self.disk_at>=1800:
            self.space = int(subprocess.check_output(['du','-B1','-sc','logs','results'],
                              cwd=self.project,text=True).splitlines()[-1].split()[0])
            self.disk_at = now
        write(self.root/'jobs.json',self.ledger)
        write(self.root/'status.json',dict(phase=self.stage,time=now,pid=os.getpid(),
              started=self.reg['time'],registration=self.registration,failed=self.failed,
              running={k:self.ledger[k]['gpu'] for k in self.active},
              completed=dict(Counter(v['stage'] for v in self.ledger.values() if v.get('exit')==0)),
              disk_bytes=self.space,budget=self.reg['budget'],independent_review='PENDING'))

    def reap(self):
        for key,p in list(self.active.items()):
            if p.poll() is None:
                continue
            item = self.ledger[key]
            item.update(exit=p.wait(),end=time.time())
            del self.active[key]
            self.reservations.pop(key).close()
            print('exit',key,item['exit'],flush=True)
            if item['exit']:
                self.failed.append(key)
                continue
            receipt = read(Path(item['out'])/'consumption.json')
            fits = item['stage'] in ('ft','test')
            steps = dict(pt=3072,ft=35*STEPS,base=0,test=0)[item['stage']]
            rows = dict(pt=98304,ft=18786,base=5875,test=5875)[item['stage']]
            need(receipt['job']==key and receipt['gpu_uuid']==item['gpu_uuid'] and
                 receipt['registration']==self.registration and receipt['status']=='COMPLETE'
                 and receipt['units']==(35 if fits else 0) and receipt['rows']==rows
                 and receipt['steps']==receipt['attempted']==steps,'bad receipt '+key)
            item['consumption'] = receipt

    def launch(self,arm,seed,gpu):
        key = f'{self.stage}/{arm}/{seed}'
        lease = reserve(self.project,self.reg['cards'][str(gpu)],self.stage)
        if lease is None:
            return False
        try:
            self._launch(key,arm,seed,gpu,lease)
        except BaseException:
            lease.close()
            raise
        self.reservations[key] = lease
        return True

    def _launch(self,key,arm,seed,gpu,lease):
        out = self.root/key
        out.mkdir(parents=True)
        uuid = self.reg['cards'][str(gpu)]
        item = dict(root=str(self.root),key=key,arm=arm,seed=seed,stage=self.stage,
                    gpu=gpu,gpu_uuid=uuid,registration=self.registration,out=str(out),
                    inputs=self.inputs,freeze=self.freeze)
        write(out/'job.json',item)
        cmd = [sys.executable,'-B','-u','-m','scripts.relative_worker',str(out/'job.json')]
        with (out/'worker.log').open('x') as log:
            p = subprocess.Popen(cmd,env=environment(uuid),cwd=WORKTREE,stdout=log,stderr=subprocess.STDOUT,
                                 pass_fds=lease.fds)
        self.ledger[key] = dict(item,start=time.time(),cmd=cmd,pid=p.pid,slot=lease.name)
        self.active[key] = p
        print('start',key,gpu,p.pid,flush=True)

    def schedule(self,stage):
        self.stage = stage
        pending = groups(stage)
        pt = stage=='pt'
        for path,h in self.reg['code'].items():
            need(sha(WORKTREE/path)==h,'runtime source changed '+path)
        while pending or self.active:
            self.reap()
            self.record()
            if (self.root/'QUOTA_STOP').exists():
                raise InterruptedError('quota reset')
            if self.failed:
                if not self.active:
                    raise RuntimeError(self.failed)
                time.sleep(3)
                continue
            host,info,ctx = host_state(),query_cards(),context_counts()
            load = Counter(self.ledger[k]['gpu'] for k in self.active)
            ext = read(self.spsn/'status.json')
            spsn = Counter(r['gpu'] for r in ext['running'] if r['unit'].split('/')[0] in ('ft','test'))
            if time.time()-ext['time']>10 or ext['phase'] in ('COMPLETE','FAILED'):
                spsn.clear()
            chain = read(self.project/CHAIN)
            other = Counter()
            if pt and chain['phase'] in ('ft','test') and time.time()-chain['time']<10:
                other.update(int(k.split('-')[1]) for k in chain['running'] if k.startswith(('ft-','test-')))
            caps = {}
            for i,card in info.items():
                need(self.reg['cards'][str(i)]==card['uuid'],'GPU remapping')
                caps[i] = admission(pt,host,card,ctx[card['uuid']],load[i],spsn[i]+other[i])
            now = time.time()
            if now-self.last>30:
                with (self.root/'resources.jsonl').open('a') as f:
                    print(json.dumps(dict(time=now,stage=stage,host=host,cards=info,
                                          contexts=ctx,active=load,spsn=spsn,chain=other,free=caps)),file=f)
                self.last=now
            if not (self.root/'PAUSE').exists() and shutil.disk_usage(self.root).free>100*2**30:
                for gpu in sorted(info,key=lambda i:load[i]):
                    if not pending:
                        break
                    if caps[gpu] and not any(self.ledger[k]['gpu']==gpu and now-self.ledger[k]['start']<10
                                              for k in self.active):
                        if self.launch(*pending[0],gpu):
                            pending.pop(0)
            if pending or self.active:
                time.sleep(3)
        need(not self.failed,'failure')

    def downstream_window(self):
        # Own only the SPSN admission switch. Never control external CHAIN workers.
        self.stage = 'AWAIT_INPUTS'
        while True:
            self.record()
            need(not (self.root/'QUOTA_STOP').exists(),'quota')
            done = self.root/'physics/batch.exit'
            if done.exists():
                need(done.read_text().strip()=='0','physics worker')
                break
            time.sleep(10)
        control = self.spsn/'PAUSE'
        if read(self.spsn/'status.json')['phase'] not in ('FAILED','COMPLETE'):
            with control.open('x') as f:
                f.write(ID)
            self.hold = control
        self.stage = 'DRAIN_EXTERNAL_FT'
        while True:
            self.record()
            need(not (self.root/'QUOTA_STOP').exists(),'quota')
            chain = read(self.project/CHAIN)
            if chain['phase']=='COMPLETE' or (chain['phase'] in ('FAILED','INTERRUPTED') and
                                             not chain['running']):
                break
            time.sleep(10)

    def release(self):
        if (self.hold and self.hold.exists() and self.hold.read_text()==ID
                and not any((p/'QUOTA_STOP').exists() for p in (self.spsn,self.root))):
            self.hold.unlink()
            self.hold=None

    def input_lock(self):
        files = {}
        def add(k,path,h):
            need(sha(path)==h,k)
            files[k] = dict(file=str(path.relative_to(self.root)),sha=h)
        q = self.root/'physics/points.json'
        add('quantum',q,sha(q))
        chem = self.root/'chemical/manifest.json'
        need(sha(chem)==self.reg['inputs']['chemical'],'chemistry manifest')
        for task,h in read(chem).items():
            add('chem/'+task,chem.parent/(task+'.npz'),h)
        for k,item in self.ledger.items():
            c = item['consumption']
            out = Path(item['out'])
            if k.startswith('pt/'):
                add(k,out/'embedding.npz',c['embedding'])
            elif k.startswith('base/'):
                for t,h in c['embeddings'].items():
                    add('base/'+str(item['seed'])+'/'+t,out/(t+'.npz'),h)
        write(self.root/'input_lock.json',files)
        self.inputs = sha(self.root/'input_lock.json')

    def run(self):
        self.schedule('pt')
        for s in SEEDS:
            need(len({self.ledger[f'pt/{a}/{s}']['consumption']['init_sha256'] for a in ENC})==1,
                 'unpaired initial states')
        probes = np.array([read(Path(x['out'])/'probe.json') for x in self.ledger.values()])
        delta = float(np.abs(probes-probes[0]).max())
        need(delta<=1.e-4,'probe mismatch')
        write(self.root/'probes.json',dict(max_abs=delta))
        self.downstream_window()
        self.schedule('base')
        self.input_lock()
        self.schedule('ft')
        book = {k:self.ledger['ft/'+'/'.join(k.split('/')[:2])] for k in self.reg['units']}
        write(self.root/'freeze.json',complete_fit(self.root,self.reg,self.inputs,book))
        self.freeze = sha(self.root/'freeze.json')
        self.schedule('test')
        self.stage='COMPLETE'
        self.record()


def main(root):
    with (root/'control.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        need(not (root/'registration.json').exists(),'already registered')
        reg = make_registration(root)
        write(root/'registration.json',reg)
        study = Study(root,reg)
        try:
            study.run()
        except BaseException:
            study.stage='FAILED'
            for p in study.active.values():
                if p.poll() is None:
                    p.wait()
            study.reap()
            study.record()
            raise
        finally:
            study.release()


if __name__=='__main__':
    main(Path(sys.argv[1]))
