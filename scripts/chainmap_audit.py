"""Source and job reconciliation, global freeze and row-by-row verification."""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from scripts import chainmap_kernel as km
from scripts.chainmap_common import (ARMS,CACHE,FOLDS,FT,GPU,LOG,OUT,PLAN,PT,ROOT,SEEDS,
        TASKS,digest,headroom,iso,protected,read_json,require,sha256,write)
from scripts.chainmap_control import sources
from scripts.chainmap_gp import SCHEMA,load_gp,registered,current_files
from scripts.chainmap_network import checked,parent_config
from scripts.chainmap_stages import units,unit
from scripts.ph_stability_eval import load_cohort,prediction_scores

FEATURES=CACHE/'features'


def lines(path):
    with path.open() as f:
        return [json.loads(s) for s in f]


def good(jobs,name):
    valid=[x for x in jobs.values() if x['name']==name and x['exit']==0]
    require(len(valid)==1,f'missing or repeated completion {name}')
    job=valid[0]
    require(job['time']<job['end_time'] and job['cwd']==str(ROOT) and Path(job['log']).parent==LOG,
            'worker identity')
    if job['gpu'] is not None:
        ctx=read_json(OUT/'contexts'/(job['key']+'.json'))
        require(ctx['pid']==job['pid'] and ctx['slot']==job['slot'] and
                GPU[job['gpu']]==ctx['policy']['uuid']==job['uuid'],'worker device or lock mismatch')
    return job


def verify_splits():
    prep=read_json(OUT/'prepare.json')
    checked(OUT/'inputs.json',prep['inputs'])
    checked(CACHE/'rows.json',prep['rows'])
    checked(FT/'metadata.json',prep['down'])
    checked(PT/'chainmap.json',prep['pt'])
    current_files(read_json(OUT/'inputs.json')['files'])
    checked(FT/'graphs.lmdb/data.mdb',read_json(FT/'metadata.json')['sha256'])
    table=read_json(CACHE/'rows.json')
    require(table==read_json(FT/'rows.json'),'inconsistent row caches')
    for task,rows in table.items():
        for i,row in enumerate(rows):
            require(row['task']==task and row['row']==i,'cache task/row identity')
    return table,read_json(OUT/'inputs.json')['splits']


def budget(jobs):
    # Check the whole allocation, independent of validation performance.
    numeric={}
    for prefix,cap in [('P-',4),('O-',4),('fit-',216),('solve-',211),('test-',210)]:
        work=[j for j in jobs.values() if j['name'].startswith(prefix) and not j.get('no_algorithm')]
        require(len(work)<=cap,'cumulative attempts exceeded')
        numeric[prefix[:-1]]=dict(jobs=len(work),complete=sum(j.get('exit')==0 for j in work),
                                 failed=sum(j.get('exit') not in (0,None) for j in work),cap=cap)
    active=Counter()
    high=Counter()
    for x in lines(OUT/'events.jsonl'):
        if x['event'] not in ('launch','stop','reap'):
            continue
        d=1 if x['event']=='launch' else -1
        active['cpu']+=d*x['cpus']
        if x['gpu'] is not None:
            k=str(x['gpu'])
            require(GPU[x['gpu']]==x['uuid'],'unapproved card')
            active[k+('pt' if x['stage']=='pt' else 'down')]+=d
            require(active[k+'pt']<=1 and active[k+'down']<=3 and
                    active[k+'pt']*active[k+'down']==0,'oversubscription')
        require(0<=active['cpu']<=24,'CPU budget exceeded')
        high|=active
    return dict(attempts=numeric,peak=dict(high))


def endpoints(jobs):
    endpoints={}
    for family in ('P','O'):
        expected,rows,path=(10000,10080000,'step10000.pt') if family=='P' else (3072,786432,'deploy.pt')
        for s in SEEDS:
            key=f'{family}-{s}'
            job=good(jobs,key)
            folder=OUT/'pretrain'/family/str(s)
            seal=read_json(folder/'sealed.json')
            info=read_json(checked(folder/'consumption.json',seal['work_sha']))
            require((info['plan'],info['pid'],info['seed'],info['attempted'],info['completed'],info['rows'],
                    info['status'])==(PLAN,job['pid'],s,expected,expected,rows,'COMPLETE'),'pretrain ledger')
            require(seal['completed_at']<=job['end_time'] and seal['device']['uuid']==job['uuid']
                    and seal['seed']==s and seal['steps']==expected,'pretrain metadata')
            if family=='P':
                require(info['stream']['counters']==[60000]*3 and info['prepared']==rows,'P training budget')
            else:
                require(info['epochs']==24,'O training budget')
            checked(folder/path,seal['sha256'])
            endpoints[key]=seal['sha256']
    return endpoints


def verify_parent(job,row,split,pt_sha):
    s,ft,t,f=row
    folder=OUT/'parent'/unit(row)
    seal=read_json(folder/'sealed.json')
    best=read_json(folder/'best.json')
    state=read_json(checked(folder/'consumption.json',seal['work_sha']))
    updates=((len(split['train'])+23)//24)*70
    require(state['plan']==PLAN and state['pid']==job['pid'] and state['status']=='COMPLETE' and
            state['attempted']==state['completed']==updates and state['test_rows']==0 and
            (state['train_rows'],state['validation_rows'])==(70*len(split['train']),70*len(split['validation'])),
            'P training ledger')
    require(seal['device']['uuid']==job['uuid'] and state['ended']<=seal['completed_at']<=job['end_time'],
            'P provenance')
    history=lines(folder/'history.jsonl')
    cfg=parent_config(s,ft,t,f)
    require(len(history)==70 and [r['epoch'] for r in history]==list(range(1,71)) and
            all(np.isfinite(list(r['metrics'].values())).all() for r in history),'validation epoch history')
    earliest=min(history,key=lambda x:x['metrics']['rmse'])
    require(seal['epoch']==best['epoch']==earliest['epoch'] and seal['validation']==earliest['metrics']
            and best['validation']==seal['validation'] and best['estimator']=='BEST','P BEST mismatch')
    require(best['scaler']==seal['scaler']==read_json(folder/'scaler.json') and
            seal['config']==best['config']==read_json(folder/'config.json') and
            all(seal['config'][k]==v for k,v in cfg.items()) and seal['config']['pt_sha']==pt_sha
            and seal['train']==split['train'] and seal['test']==split['test'],'P controls')
    checked(folder/'best.pt',seal['sha256'])
    fields=('epoch','config','scaler','sha256','completed_at')
    return {k:seal[k] for k in fields},updates


def kernels(splits,table,feature):
    """Unlabelled contrast on all 35 training Gram matrices before fitting."""
    differences={}
    for task in TASKS:
        path=checked(FEATURES/(task+'.npz'),feature['matrix'][task])
        with np.load(path,allow_pickle=False) as data:
            require(data['keys'].tolist()==[v['key'] for v in table[task]],'matrix key mismatch')
            arrays={k:torch.as_tensor(data[k]) for k in ('W0','W1','H0','H1','S0','S1','hasH','hasS')}
        for f in FOLDS:
            name=f'{task}/{f}'
            while not headroom():
                time.sleep(3)
            idx=torch.tensor(splits[name]['train'])
            bank={k:km.switched(k,arrays,idx,idx) for k in ('W0','W1','H0','H1','S0','S1')}
            differences[name]=km.contrast(bank)
            del bank
    distinguishable={x:sum(d[x]['max_abs']>1.e-10 for d in differences.values()) for x in 'WHS'}
    write(OUT/'kernel_audit.json',dict(train_grams=differences,distinguishable=distinguishable,utc=iso()))
    require(len(differences)==35 and min(distinguishable.values())>0,'no paired kernel variation')
    print('Distinct training Grams',distinguishable,flush=True)


def register():
    require(not (OUT/'formal').exists() and not (OUT/'solve').exists(),'registration too late')
    jobs=read_json(OUT/'jobs.json')
    usage=budget(jobs)
    train=read_json(OUT/'training.json')
    require(train['units']==list(map(list,units())) and train['plan']==PLAN,'grid')
    for k in train['jobs']:
        good(jobs,k)
    table,splits=verify_splits()
    features=read_json(checked(OUT/'features.json',train['features']))
    manifest=read_json(checked(FEATURES/'manifest.json',features['manifest']))
    require(manifest['rows']==sha256(CACHE/'rows.json') and manifest['stats']==features['stats'],
            'changed descriptor inventory')
    checked(FEATURES/'diagnostics.json',manifest['diagnostics'])
    for k,v in manifest['sources'].items():
        checked(CACHE/k/'manifest.json',v)
    kernels(splits,table,manifest)
    pts=endpoints(jobs)
    registry={}
    total=0
    for row in units():
        s,ft,t,f=row
        key=unit(row)
        split=splits[f'{t}/{f}']
        parent,n=verify_parent(good(jobs,'fit-'+key),row,split,pts[f'P-{s}'])
        total+=n
        rows=[table[t][i] for i in split['test']]
        registry[key]=dict(seed=s,ft=ft,task=t,fold=f,train=split['train'],test=split['test'],
                            test_keys=[r['key'] for r in rows],test_identity=digest(rows),parent=parent,
                            O=pts[f'O-{s}'],matrix=manifest['matrix'][t])
    require(total==336000 and len(registry)==210,'training totals')
    common={str(p.relative_to(ROOT)):sha256(p) for p in (
        CACHE/'rows.json',FT/'metadata.json',FT/'rows.json',OUT/'prepare.json',OUT/'inputs.json',
        OUT/'training.json',OUT/'features.json',FEATURES/'manifest.json',OUT/'kernel_audit.json')}
    code={p:s for p,s in sources().items() if p.startswith(('src/','scripts/'))}
    write(OUT/'registration.json',dict(plan=PLAN,schema=SCHEMA,arms=list(ARMS),utc=iso(),units=registry,
        code=code,source=read_json(OUT/'inputs.json')['files'],common=common,endpoints=pts,
        kernel={k:km.slots(k) for k in ARMS[1:]},updates=total,budget=usage))
    write(OUT/'registered.json',dict(sha256=sha256(OUT/'registration.json'),time=time.time(),count=len(registry)))
    print('registered',len(registry),'neural folds and',len(registry)*6,'GP fits',flush=True)


def check_job(folder,job,uid,info,sha,mode):
    claim=read_json(folder/'claim.json')
    rec=read_json(folder/'complete.json')
    source=read_json(folder/'parent.json')
    arms=ARMS if mode=='test' else ARMS[1:]
    role='test' if mode=='test' else 'train'
    require(claim['registration']==sha and claim['arms']==list(arms) and claim['role']==role and
            claim['indices']==info[role] and claim['device']['uuid']==job['uuid'] and
            claim['pid']==job['pid'] and claim['uid']==rec['uid']==uid and rec['mode']==claim['mode']==mode and
            job['time']<claim['time']<=rec['time']<=job['end_time'] and
            rec['claim']==sha256(folder/'claim.json') and rec['parent']==sha256(folder/'parent.json') and
            source['passes']==1 and source['rows']==rec['rows']==len(info[role]) and
            source['source']==info['parent']['sha256'] and set(rec['receipts'])==set(arms),'fold provenance')
    calls=lines(folder/'calls.jsonl')
    require([r['arm'] for r in calls]==list(ARMS[1:]) and all(r['mode']==mode for r in calls),'GP calls')
    for a in arms:
        require(rec['receipts'][a]==read_json(folder/a/'done.json') and
                rec['receipts'][a]['rows']==len(info[role]),'individual receipt')
    return claim,rec


def seal():
    reg,sha=registered()
    require(not (OUT/'formal').exists(),'unsealed predictions')
    jobs=read_json(OUT/'jobs.json')
    usage=budget(jobs)
    good(jobs,'register')
    table,splits=verify_splits()
    current_files(reg['common'])
    require(reg['endpoints']==endpoints(jobs),'endpoint change')
    frozen={}
    stats=Counter()
    for uid,info in reg['units'].items():
        job=good(jobs,'solve-'+uid)
        folder=OUT/'solve'/uid
        claim,rec=check_job(folder,job,uid,info,sha,'solve')
        require(claim['seal'] is None and claim['time']>info['parent']['completed_at'],'fit chronology')
        checked(OUT/'parent'/uid/'best.pt',info['parent']['sha256'])
        checked(FEATURES/(info['task']+'.npz'),info['matrix'])
        train=info['train']
        keys=[r['key'] for r in table[info['task']]]
        ids=[keys[i] for i in train]
        audit=read_json(folder/'kernel.json')
        require(audit['pilot']==sorted(range(len(ids)),key=ids.__getitem__)[:512] and
                len(set(ids))==len(ids),'pilot membership')
        hashes={'P':info['parent']['sha256']}
        for arm in ARMS[1:]:
            code=rec['receipts'][arm]['sha256']
            pack=load_gp(uid,arm,info,sha,code)
            require(0<=pack['iterations']<=40 and pack['status'] in (0,1),'solver result')
            stats[str(pack['status'])]+=1
            hashes[arm]=code
        frozen[uid]=dict(registered=digest(info),sha=hashes,test=info['test'],test_keys=info['test_keys'],
                         test_identity=info['test_identity'],matrix=info['matrix'],order=info['O'])
    n=sum(len(x['sha']) for x in frozen.values())
    rows=sum(len(x['test'])*len(ARMS) for x in frozen.values())
    require(n==1470 and rows==246750 and sum(stats.values())==1260,'formal inventory')
    write(OUT/'frozen.json',dict(plan=PLAN,registration=sha,time=time.time(),utc=iso(),units=frozen,
        code=reg['code'],common=reg['common'],source=reg['source'],optimizer_status=dict(stats),budget=usage))
    write(OUT/'seal.json',dict(plan=PLAN,registration=sha,sha256=sha256(OUT/'frozen.json'),
        time=time.time(),utc=iso(),n=n,rows=rows))
    print('FROZEN',n,rows,dict(stats),flush=True)


def recompute():
    from scripts.chainmap_summary import report
    reg,sha=registered()
    seal=read_json(OUT/'seal.json')
    frozen=read_json(checked(OUT/'frozen.json',seal['sha256']))
    jobs=read_json(OUT/'jobs.json')
    usage=budget(jobs)
    freeze_job=good(jobs,'seal')
    require(sha==seal['registration']==frozen['registration'] and len(frozen['units'])==210 and
            frozen['time']<=seal['time']<=freeze_job['end_time'],'formal seal or time')
    cohort,auth=load_cohort(ROOT)
    require(all(reg['source'][p]==v for p,v in auth.items()),'source or cohort changed')
    current_files(reg['common'])
    table,splits=verify_splits()
    scores={}
    earliest=time.time()
    for uid,info in reg['units'].items():
        job=good(jobs,'test-'+uid)
        f=frozen['units'][uid]
        folder=OUT/'formal'/uid
        claim,rec=check_job(folder,job,uid,info,sha,'test')
        require(f['registered']==digest(info) and claim['seal']==seal['sha256'] and
                freeze_job['end_time']<job['time'],'formal chronology')
        earliest=min(earliest,claim['time'])
        s,ft,t,k=[info[x] for x in ('seed','ft','task','fold')]
        expected=splits[f'{t}/{k}']['test']
        require(f['test']==expected and f['test_identity']==digest([table[t][i] for i in expected]) and
                f['test_keys']==[table[t][i]['key'] for i in expected],'frozen row audit')
        for arm in ARMS:
            receipt=rec['receipts'][arm]
            path=checked(folder/arm/'predictions.csv',receipt['sha256'])
            require(receipt['source']==f['sha'][arm] and receipt['frozen_at']==seal['time'] and
                    claim['time']<=receipt['time']<=rec['time'],'sealed weight or TEST time')
            model=OUT/'parent'/uid if arm=='P' else OUT/'solve'/uid/arm
            checked(model/'best.pt',receipt['source'])
            with path.open(newline='') as stream:
                for i,r in zip(expected,csv.DictReader(stream),strict=True):
                    require((r['arm'],int(r['pt_seed']),int(r['ft_seed']),r['task'],int(r['fold']),int(r['row']),
                        r['normalized_smiles'])==(arm,s,ft,t,k,i,cohort[t]['rows'][i]['normalized_smiles']),
                        'formal row order or SMILES')
            metrics=prediction_scores(path,cohort[t],k)
            scores[arm+'/'+uid]=dict(**metrics,sha256=receipt['sha256'],source=receipt['source'])
    require((len(scores),sum(r['rows'] for r in scores.values()),sum(r['geometry_missing'] for r in scores.values()))
             ==(1470,246750,630),'incomplete formal scores')
    record=dict(plan=PLAN,utc=iso(),seal=seal,earliest_formal=earliest,budget=usage,scores=scores)
    write(OUT/'metrics.json',record)
    report(record)
    print('RECOMPUTED 1470 folds and 246750 predictions',flush=True)


if __name__=='__main__':
    protected()
    require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
    torch.set_num_threads(1)
    cli=argparse.ArgumentParser()
    cli.add_argument('mode',choices=('register','seal','recompute'))
    mode=cli.parse_args().mode
    {'register':register,'seal':seal,'recompute':recompute}[mode]()
