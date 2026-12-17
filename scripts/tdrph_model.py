"""Registered same-fold GP estimators and the single global TEST barrier."""
import hashlib
import os
import sys
import time

import numpy as np
import torch

from scripts import chainmap_audit as old, chainmap_gp as parent, tdrph_kernel as kernel
from scripts.chainmap_control import sources
from scripts.chainmap_network import save_pack
from scripts.contactph_model import load_state
from scripts.tdrph_common import CONTACT_DATA,CONTACT,CONTACT_SHA,PREREG_SHA,preregistration
from scripts.tdrph_common import (ARMS,CACHE,DISPOSABLE,FOLDS_TOTAL,GPU,GRID,OUT,PAIRS,PARENT_SHA,PLAN,PRIOR,
    PRIOR_SUMMARY,ROOT,ROWS_TOTAL,SEEDS,SOURCE,TASKS,append,checked,contract,digest,iso,job,live,
    read_json,require,sha256,worker_guard,write)
from scripts.order_response import check_pt_keys, setup_device, validate_info
from scripts.response_common import read_y
from scripts.response_readout import features


def register():
    job('suite')
    preregistration()
    contact = read_json(checked(CONTACT/'features.json',CONTACT_SHA))
    marker = read_json(CONTACT/'feature_seal.json')
    require(marker['sha256']==CONTACT_SHA and contact['counts']['ph']==3646 and
            contact['counts']['available']==3523,'previous feature manifest')
    checked(CONTACT_DATA/'index.json',contact['index'])
    for task in TASKS:
        checked(CONTACT_DATA/(task+'.npz'),contact['matrix'][task])
    origin,token = parent.registered()
    seal = read_json(SOURCE/'seal.json')
    frozen = read_json(checked(SOURCE/'frozen.json',seal['sha256']))
    source_report = read_json(checked(SOURCE/'summary.json',PRIOR_SUMMARY))
    require(token==PARENT_SHA==seal['registration']==frozen['registration'] and
            frozen['plan']==old.PLAN==source_report['plan'] and source_report['formal_test']=='COMPLETE'
            and (seal['n'],seal['rows'])==(1470,246750) and
            frozen['units'].keys()==origin['units'].keys()==GRID.keys(), 'unsealed parent cohort')
    jobs = read_json(SOURCE/'jobs.json')
    status = read_json(SOURCE/'status.json')
    require(status['status']=='PHASE_COMPLETE' and not status['active'] and old.good(jobs,'recompute')
            and old.endpoints(jobs)==origin['endpoints'], 'incomplete parent jobs')
    parent.current_files(origin['common'])
    rows,splits = old.verify_splits()
    overlap = check_pt_keys(rows)
    for uid,info in origin['units'].items():
        seed,_,task,f = GRID[uid]
        split = splits[f'{task}/{f}']
        validate_info(uid,info,split,rows[task],origin['endpoints'])
        pack,_ = old.verify_parent(old.good(jobs,'fit-'+uid),GRID[uid],split,origin['endpoints'][f'P-{seed}'])
        entry = frozen['units'][uid]
        require(pack==info['parent'] and entry['registered']==digest(info) and
                entry['sha']['P']==pack['sha256'] and entry['order']==info['O'] and
                entry['matrix']==info['matrix'] and entry['test']==info['test'], 'parent provenance')
    prior = read_json(checked(PRIOR/'features/manifest.json',read_json(SOURCE/'features.json')['manifest']))
    for task in TASKS:
        sha = prior['matrix'][task]
        checked(PRIOR/'features'/f'{task}.npz',sha)
        require({v['matrix'] for v in origin['units'].values() if v['task']==task}=={sha},'parent matrices')
    for name,sha in prior['sources'].items():
        checked(PRIOR/name/'manifest.json',sha)
    start = read_json(OUT/'start.json')
    code = sources()
    require(start['files']==code and start['contract']==contract(),'source drift at registration')
    data = dict(plan=PLAN,contract=contract(),code=code,parent_registry=token,parent_seal=seal['sha256'],
                contact_sha=CONTACT_SHA,contact_matrix=contact['matrix'],prereg=PREREG_SHA,
                parent_report=PRIOR_SUMMARY,units=origin['units'],common=origin['common'],source=origin['source'],
                rows_sha=sha256(PRIOR/'rows.json'),overlap=overlap,manifests=prior['sources'],time=time.time(),utc=iso())
    write(OUT/'registration.json',data)
    write(OUT/'registered.json',dict(sha256=sha256(OUT/'registration.json'),time=time.time()))
    print(iso(),len(GRID),'verified parents',overlap,flush=True)


def registered():
    sha = read_json(OUT/'registered.json')['sha256']
    data = read_json(checked(OUT/'registration.json',sha))
    require(data['contract']==contract() and data['units'].keys()==GRID.keys() and
            data['parent_registry']==PARENT_SHA and data['contact_sha']==CONTACT_SHA and
            data['prereg']==PREREG_SHA, 'registration drift')
    code = data['code'].copy()
    if (OUT/'cleanup.json').is_file():
        # Launch-only files may be retired after VERIFIED. Keep checking their sole archive.
        from zipfile import ZipFile
        with ZipFile(checked(OUT/'source.zip',read_json(OUT/'start.json')['sha'])) as archive:
            for name in read_json(OUT/'cleanup.json')['sources']:
                require(name in DISPOSABLE and hashlib.sha256(archive.read(name)).hexdigest()==code.pop(name),
                        'archived source identity')
    parent.current_files(code)
    checked(SOURCE/'registration.json',PARENT_SHA)
    return data,sha


def inventory():
    marker = read_json(OUT/'feature_seal.json')
    meta = read_json(checked(OUT/'features.json',marker['sha256']))
    require(marker['time']<=job('assemble')['end_time'] and meta['matrix'].keys()==set(TASKS)
            and meta['contact_sha']==CONTACT_SHA,
            'unaligned descriptors')
    return meta,marker['sha256']


def bind(reg,info,meta):
    rows,arrays = parent.bind_inputs(reg,info)
    task = info['task']
    with np.load(checked(CONTACT_DATA/f'{task}.npz',reg['contact_matrix'][task]),allow_pickle=False) as dataset:
        require(dataset['keys'].tolist()==[r['key'] for r in rows] and
                dataset['has_ph'].tolist()==[r['available'] for r in rows] and
                not np.any(dataset['has_surface'] & ~dataset['has_ph']) and
                not np.any(dataset['has_charge'] & ~dataset['has_surface']), 'feature row or mask')
        values = {k:torch.as_tensor(dataset[k],device='cuda') for k in dataset.files if k!='keys'}
    require(all(torch.isfinite(x).all() for x in values.values()),'invalid contact features')
    arrays['contact'] = values
    with np.load(checked(CACHE/f'{task}.npz',meta['matrix'][task]),allow_pickle=False) as ds:
        require(ds['keys'].tolist()==[r['key'] for r in rows] and
                not np.any(ds['has_T'] & ~np.array([r['available'] for r in rows])),
                'TDRPH matrix identity')
        arrays['tdrph'] = {k:torch.as_tensor(ds[k],device='cuda') for k in ds.files if k!='keys'}
    require(all(torch.isfinite(v).all() for v in arrays['tdrph'].values()),'nonfinite graph features')
    return rows,arrays


def verify_freeze(seal,frozen,reg,sha,fea):
    require(seal['plan']==frozen['plan']==PLAN and seal['registration']==frozen['registration']==sha
            and frozen['features']==fea and frozen['contact_sha']==CONTACT_SHA and
            frozen['prereg']==PREREG_SHA and (seal['folds'],seal['rows'])==(FOLDS_TOTAL,ROWS_TOTAL)
            and reg['time']<frozen['time']<=seal['time']<time.time()
            and frozen['units'].keys()==GRID.keys() and
            sum(len(v['test']) for v in frozen['units'].values())*len(ARMS)==ROWS_TOTAL,
            'incomplete global freeze')
    for uid,v in frozen['units'].items():
        require(v['input']==digest(reg['units'][uid]) and v['test']==reg['units'][uid]['test']
                and set(v['sha'])==set(ARMS) and all(len(h)==64 for h in [v['centers'],*v['sha'].values()]),
                'incomplete frozen unit '+uid)


def frozen_registry(reg,sha,fea):
    seal = read_json(OUT/'seal.json')
    frozen = read_json(checked(OUT/'frozen.json',seal['sha256']))
    verify_freeze(seal,frozen,reg,sha,fea)
    require(job('seal')['end_time']>=seal['time'],'seal worker still running')
    return frozen,seal


def claim(mode,uid):
    require(mode in ('solve','test') and uid in GRID, 'unregistered claim')
    if mode=='test':
        require((OUT/'seal.json').is_file(), 'premature TEST')
    else:
        require(not (OUT/'frozen.json').exists() and not (OUT/'test').exists(), 'fit after freeze')
    folder = OUT/mode/uid
    folder.mkdir(parents=True,exist_ok=False)
    return folder


@torch.inference_mode()
def worker(mode,uid):
    reg,sha = registered()
    meta,fea = inventory()
    info = reg['units'][uid]
    identity = dict(uid=uid,registration=sha,input=digest(info))
    formal = mode=='test'
    centers = seal = None
    if formal:
        frozen,seal = frozen_registry(reg,sha,fea)
        entry = frozen['units'][uid]
        fit = OUT/'solve'/uid
        states = {a:load_state(fit,a,entry['sha'][a],identity,len(info['train']),fea) for a in ARMS}
        centers = parent.read_weights(fit/'centers.pt',entry['centers'])
    rows,arrays = bind(reg,info,meta)
    role = 'test' if formal else 'train'
    idx = info[role]
    train = torch.tensor(info['train'],device='cuda')
    query = torch.tensor(idx,device='cuda')
    mu,sd = parent.scale(info)
    network,encoder = parent.parent_model(uid,info),parent.ordering(info)
    live()
    folder = claim(mode,uid)
    write(folder/'claim.json',dict(**identity,pid=os.getpid(),time=time.time(),role=role,indices=idx,
          uuid=os.environ['CUDA_VISIBLE_DEVICES'],features=fea,seal=seal['sha256'] if formal else None))
    pred = parent.forward(network,rows,idx)
    latent = features(encoder,arrays,'O',len(rows),train,query if formal else None)
    base,extra,centers = kernel.bank(arrays,latent,train,query,centers)
    receipt = dict(time_started=time.time(),identity=identity,mode=mode,rows=len(idx),arms={},
                   parent=hashlib.sha256(pred.cpu().numpy().tobytes()).hexdigest())
    if not formal:
        y = read_y(info['task'],info['fold'],idx,rows,role)
        require(np.allclose([mu,sd],[y.mean(),y.std()],atol=1.e-10,rtol=1.e-10),'fold scaler')
        rhs = torch.as_tensor((y-mu)/sd,device='cuda')-.5*pred
        pilot = sorted(range(len(idx)),key=lambda n:rows[idx[n]]['key'])[:512]
        receipt.update(pilot=pilot,centers=save_pack(folder/'centers.pt',centers),
                       diagnostics=kernel.diagnostics(extra))
    estimates = {}
    for arm in ARMS:
        live()
        dest = folder/arm
        dest.mkdir()
        append(folder/'calls.jsonl',dict(time=time.time(),arm=arm,mode=mode))
        if formal:
            estimates[arm] = mu+sd*(.5*pred+kernel.predict(states[arm],base,extra[arm]))
            require(estimates[arm].shape==(len(idx),) and torch.isfinite(estimates[arm]).all(), 'invalid TEST')
        else:
            model = kernel.fit(base,extra[arm],torch.tensor(pilot,device='cuda'),rhs)
            model.update(identity=identity,arm=arm,features=fea)
            checksum = save_pack(dest/'best.pt',model)
            restored = load_state(folder,arm,checksum,identity,len(idx),fea)
            require(torch.equal(restored.pop('alpha'),model.pop('alpha')) and restored==model,'GP readback')
            receipt['arms'][arm] = dict(sha=checksum,fit=model)
    if formal:
        truth = read_y(info['task'],info['fold'],idx,rows,role)
        for arm,estimate in estimates.items():
            path = folder/arm/'predictions.csv'
            parent.save_csv(path,arm,info,rows,idx,truth,estimate.cpu().numpy())
            receipt['arms'][arm] = dict(sha=sha256(path),model=entry['sha'][arm])
    receipt.update(time=time.time(),peak=torch.cuda.max_memory_allocated(),claim=sha256(folder/'claim.json'))
    write(folder/'complete.json',receipt)
    print(iso(),mode,uid,len(receipt['arms']),len(idx),flush=True)


def audit_unit(mode,uid,info,sha,fea,seal=None):
    folder = OUT/mode/uid
    j = job(mode+'-'+uid)
    rec = read_json(folder/'complete.json')
    c = read_json(checked(folder/'claim.json',rec['claim']))
    role = 'test' if mode=='test' else 'train'
    identity = dict(uid=uid,registration=sha,input=digest(info))
    require(rec['identity']==identity and all(c[k]==v for k,v in identity.items())
            and c['indices']==info[role] and c['role']==role and rec['mode']==mode and
            c['pid']==j['pid'] and c['uuid']==j['uuid']==GPU[j['gpu']] and c['features']==fea and
            c['seal']==(seal['sha256'] if seal else None) and
            j['time']<=c['time']<=rec['time_started']<=rec['time']<=j['end_time'] and
            len(info[role])==rec['rows'] and set(rec['arms'])==set(ARMS),'receipt or claim')
    calls = old.lines(folder/'calls.jsonl')
    require([v['arm'] for v in calls]==list(ARMS) and all(v['mode']==mode and
            c['time']<=v['time']<=rec['time'] for v in calls), 'arm calls')
    require(job('seal' if seal else 'assemble')['end_time']<j['time'],'premature launch')
    return rec


def seal_all():
    reg,sha = registered()
    meta,fea = inventory()
    require(not (OUT/'test').exists(),'previous formal work')
    parent.current_files(reg['common'])
    parent.current_files(reg['source'])
    rows = read_json(PRIOR/'rows.json')
    entries,status,distinct = {},{0:0,1:0},dict.fromkeys(PAIRS,0)
    for uid,info in reg['units'].items():
        live()
        rec = audit_unit('solve',uid,info,sha,fea)
        ids = [rows[info['task']][i]['key'] for i in info['train']]
        require(rec['pilot']==sorted(range(len(ids)),key=ids.__getitem__)[:512], 'pilot drift')
        for p in distinct:
            distinct[p] += int(rec['diagnostics'][p]['changed_rows']>0)
        folder = OUT/'solve'/uid
        checked(folder/'centers.pt',rec['centers'])
        checked(SOURCE/'parent'/uid/'best.pt',info['parent']['sha256'])
        hashes = {a:v['sha'] for a,v in rec['arms'].items()}
        for a,code in hashes.items():
            state = load_state(folder,a,code,rec['identity'],len(ids),fea)
            status[state['status']] += 1
        entries[uid] = dict(input=digest(info),test=info['test'],test_keys=info['test_keys'],
                            centers=rec['centers'],sha=hashes)
    for task in TASKS:
        checked(CACHE/f'{task}.npz',meta['matrix'][task])
        checked(CONTACT_DATA/f'{task}.npz',reg['contact_matrix'][task])
        checked(PRIOR/f'features/{task}.npz',reg['units'][f'42-42-{task}-0']['matrix'])
    for s in SEEDS:
        checked(SOURCE/f'pretrain/O/{s}/deploy.pt',reg['units'][f'{s}-42-egc-0']['O'])
    require(min(distinct.values())>0 and sum(status.values())==FOLDS_TOTAL, 'degenerate or incomplete fit')
    frozen = dict(plan=PLAN,registration=sha,features=fea,contact_sha=CONTACT_SHA,prereg=PREREG_SHA,units=entries,distinguishable=distinct,
                  optimizer=status,time=time.time(),utc=iso())
    write(OUT/'frozen.json',frozen)
    seal = dict(plan=PLAN,registration=sha,sha256=sha256(OUT/'frozen.json'),time=time.time(),utc=iso(),
               folds=sum(len(e['sha']) for e in entries.values()),
               rows=sum(len(e['test'])*len(ARMS) for e in entries.values()))
    verify_freeze(seal,frozen,reg,sha,fea)
    write(OUT/'seal.json',seal)
    print('FROZEN',seal,distinct,flush=True)


if __name__=='__main__':
    worker_guard()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    mode = sys.argv[1]
    if mode in ('solve','test'):
        setup_device()
        worker(mode,sys.argv[2])
    else:
        require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
        {'register':register,'seal':seal_all}[mode]()
