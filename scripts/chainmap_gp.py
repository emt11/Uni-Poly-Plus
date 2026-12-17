"""One matched training or sealed formal evaluation job for a single fold."""
import argparse
import csv
import hashlib
import os
import time

import numpy as np
import torch
from scripts import chainmap_kernel as km
from scripts.chainmap_common import (ARMS,CACHE,DOWN,FT,OUT,PLAN,ROOT,SPLIT,append,digest,
        iso,read_json,require,sha256,write)
from scripts.chainmap_network import checked,device,save_pack
from scripts.chainmap_stages import unit
from scripts.response_common import read_y
from scripts.response_gp import encoder,PILOT
from scripts.response_readout import features
from src.dataset.ua3d_pcgr_recovery_r1 import InputCache
from src.modules.compact_attention import CompactFT
from src.modules.glt_dual import strict_module_state

SCHEMA='chainmap-gp-r1'


def read_weights(path,sha):
    return torch.load(checked(path,sha),weights_only=True,map_location='cpu',mmap=True)


def current_files(names):
    for rel,identity in names.items():
        checked(ROOT/rel,identity)


def registered():
    start=read_json(OUT/'registered.json')
    val=read_json(checked(OUT/'registration.json',start['sha256']))
    require(val['plan']==PLAN and val['schema']==SCHEMA and len(val['units'])==210,'registration mismatch')
    current_files(val['code'])
    return val,start['sha256']


def freeze_entry(registration,uid):
    seal=read_json(OUT/'seal.json')
    frozen=read_json(checked(OUT/'frozen.json',seal['sha256']))
    require(seal['plan']==frozen['plan']==PLAN and seal['n']==1470 and
        seal['registration']==registration==frozen['registration'] and
        len(frozen['units'])==210 and frozen['time']<=seal['time']<time.time(),'incomplete global freeze')
    require(any(j['name']=='seal' and j['exit']==0 and j['end_time']>=seal['time']
                for j in read_json(OUT/'jobs.json').values()),'freeze worker has not exited')
    return frozen['units'][uid],seal


def bind_inputs(reg,info):
    task,fold=info['task'],info['fold']
    for p in (DOWN/f'{task}.jsonl',SPLIT/f'{task}.json'):
        checked(p,reg['source'][str(p.relative_to(ROOT))])
    current_files(reg['common'])
    rows=read_json(CACHE/'rows.json')[task]
    subset=[rows[i] for i in info['test']]
    require(digest(subset)==info['test_identity'] and [v['key'] for v in subset]==info['test_keys'],'evaluation identities')
    with np.load(checked(CACHE/f'features/{task}.npz',info['matrix']),allow_pickle=False) as source:
        require(source['keys'].tolist()==[r['key'] for r in rows] and
                source['hasC0'].tolist()==[r['available'] for r in rows],'physical feature/row mismatch')
        arrays={k:torch.as_tensor(source[k],device='cuda') for k in source.files if k!='keys'}
    require(all(torch.isfinite(v).all() for v in arrays.values()),'invalid descriptors')
    return rows,arrays


def parent_model(uid,info):
    record=info['parent']
    pack=read_weights(OUT/'parent'/uid/'best.pt',record['sha256'])
    require((pack['schema'],pack['estimator'],pack['config'],pack['scaler'],pack['epoch'])
            == ('add-response-ft-r1','BEST',record['config'],record['scaler'],record['epoch']),'P identity')
    with torch.random.fork_rng(devices=[]):
        model=CompactFT('ADD256')
    strict_module_state(model,pack['state_dict'])
    model.stage='joint'
    return model.eval().requires_grad_(False).cuda()


def ordering(info):
    seed=info['seed']
    pack=read_weights(OUT/f'pretrain/O/{seed}/deploy.pt',info['O'])
    require((pack['plan'],pack['arm'],pack['step'],pack['seed'])==(PLAN,'O',3072,seed),'O endpoint')
    net=encoder()
    net.load_state_dict(pack['state'],strict=True)
    return net.eval().requires_grad_(False).cuda()


def forward(model,rows,indices):
    from src.dataset.ua3m_paperfuse import collate
    cache=InputCache(FT)
    outputs=[]
    try:
        for start in range(0,len(indices),24):
            group=[rows[i] for i in indices[start:start+24]]
            samples=[dict(cache.get(r['task'],r['row'],r['key'],r['smiles']),y=torch.zeros(())) for r in group]
            batch=collate(samples)
            batch.y=None
            require(batch.identity==[r['smiles'] for r in group] and
                    batch.availability[:,1].tolist()==[r['available'] for r in group],'P input or mask mismatch')
            outputs.append(model.predict(batch.to('cuda'))[0].double())
    finally:
        cache.close()
    result=torch.cat(outputs)
    require(result.shape==(len(indices),) and torch.isfinite(result).all(),'nonfinite P prediction')
    return result


def columns(uid,arm,info,reg_sha):
    return dict(schema=SCHEMA,unit=uid,plan=PLAN,arm=arm,registration=reg_sha,source=info['parent']['sha256'],
                order=info['O'],features=info['matrix'],train=info['train'],slots=km.slots(arm),prior=.5)


def scale(info):
    scaler=info['parent']['scaler']
    mu,sd=scaler['mean'][0],scaler['scale'][0]
    require(scaler['fit']=='train' and scaler['transform']=='standard' and sd>0 and np.isfinite([mu,sd]).all(),
            'target scale')
    return mu,sd


def load_gp(uid,arm,info,registration,sha):
    state=read_weights(OUT/'solve'/uid/arm/'best.pt',sha)
    require(state['meta']==columns(uid,arm,info,registration) and
            tuple(state['weights'])==tuple(km.slots(arm)) and
            (state['mu'],state['sd'])==scale(info) and state['alpha'].shape==(len(info['train']),)
            and torch.isfinite(state['alpha']).all() and np.isfinite(list(state['weights'].values())).all() and
            np.isfinite([state['offset'],state['noise']]).all(),'inconsistent GP checkpoint')
    return state


def save_csv(path,arm,info,rows,indices,y,estimated):
    with path.open('x',newline='') as handle:
        writer=csv.writer(handle)
        writer.writerow(['arm','pt_seed','ft_seed','task','fold','row','y_true','y_pred','sample_key',
                         'geometry_available','normalized_smiles'])
        for i,v,p in zip(indices,y,estimated,strict=True):
            r=rows[i]
            writer.writerow([arm,info['seed'],info['ft'],info['task'],info['fold'],i,float(v),float(p),
                             r['key'],int(r['available']),r['smiles']])


@torch.inference_mode()
def run(mode,seed,ft,task,fold):
    policy=device()
    uid=unit((seed,ft,task,fold))
    formal=mode=='test'
    reg,sha=registered()
    info=reg['units'][uid]
    require((seed,ft,task,fold)==tuple(info[k] for k in ('seed','ft','task','fold')),'fold identity')
    folder=OUT/('formal' if formal else 'solve')/uid
    states={}
    if formal:
        sealed,seal=freeze_entry(sha,uid)
        require(set(sealed['sha'])==set(ARMS) and sealed['sha']['P']==info['parent']['sha256']
                and sealed['registered']==digest(info) and sealed['test']==info['test']
                and sealed['test_keys']==info['test_keys'],'frozen fold changed')
        for arm in ARMS[1:]:
            states[arm]=load_gp(uid,arm,info,sha,sealed['sha'][arm])
    else:
        require(not (OUT/'frozen.json').exists() and not (OUT/'formal').exists(),'fit after freeze')
    rows,arrays=bind_inputs(reg,info)
    network=parent_model(uid,info)
    net=ordering(info)
    train=torch.tensor(info['train'],device='cuda')
    role='test' if formal else 'train'
    idx=info[role]
    query=torch.tensor(idx,device='cuda')
    mu,sd=scale(info)
    if not formal:
        truth=read_y(task,fold,idx,rows,role)
        require(np.allclose([mu,sd],[truth.mean(),truth.std()],rtol=1.e-10,atol=1.e-10),'scaler drift')
        ids=[rows[i]['key'] for i in idx]
        require(len(set(ids))==len(idx),'ambiguous pilot')
        pilot=torch.as_tensor(sorted(range(len(idx)),key=ids.__getitem__)[:PILOT],device='cuda')
    # Create the exclusive claim only after all inputs have been verified.
    folder.mkdir(parents=True,exist_ok=False)
    start=dict(plan=PLAN,uid=uid,time=time.time(),mode=mode,pid=os.getpid(),arms=list(ARMS if formal else ARMS[1:]),
               registration=sha,role=role,indices=idx,device=policy,seal=seal['sha256'] if formal else None)
    write(folder/'claim.json',start)
    parent=forward(network,rows,idx)
    parent_hash=hashlib.sha256(parent.cpu().numpy().tobytes()).hexdigest()
    write(folder/'parent.json',dict(utc=iso(),rows=len(idx),source=info['parent']['sha256'],
                                  sha256=parent_hash,passes=1))
    prior=.5*parent
    latent=features(net,arrays,'O',len(rows),train,query if formal else None)
    terms=km.bank(arrays,latent,train,query)
    receipts={}
    if formal:
        results={'P':mu+sd*parent}
        for arm in ARMS[1:]:
            append(folder/'calls.jsonl',dict(arm=arm,time=time.time(),mode=mode))
            results[arm]=mu+sd*(prior+km.predict(states[arm],arm,terms))
        require(all(v.shape==(len(idx),) and torch.isfinite(v).all() for v in results.values()),'formal prediction')
        # Only now load the fold's TEST labels. No estimator is updated here.
        truth=read_y(task,fold,idx,rows,'test')
        for arm,preds in results.items():
            dest=folder/arm
            dest.mkdir()
            path=dest/'predictions.csv'
            save_csv(path,arm,info,rows,idx,truth,preds.cpu().numpy())
            receipts[arm]=dict(time=time.time(),rows=len(idx),sha256=sha256(path),
                               source=sealed['sha'][arm],frozen_at=seal['time'])
            write(dest/'done.json',receipts[arm])
    else:
        residual=torch.as_tensor((truth-mu)/sd,device='cuda')-prior
        write(folder/'kernel.json',dict(differences=km.contrast(terms),pilot=pilot.cpu().tolist()))
        for arm in ARMS[1:]:
            dest=folder/arm
            dest.mkdir()
            append(folder/'calls.jsonl',dict(arm=arm,time=time.time(),mode=mode))
            model=km.fit(arm,terms,pilot,residual)
            path=dest/'best.pt'
            artifact=dict(meta=columns(uid,arm,info,sha),mu=mu,sd=sd,**model)
            checksum=save_pack(path,artifact)
            loaded=load_gp(uid,arm,info,sha,checksum)
            require(torch.equal(loaded.pop('alpha'),artifact.pop('alpha')) and loaded==artifact,'GP readback')
            receipts[arm]=dict(time=time.time(),rows=len(idx),sha256=checksum,
                               diagnostics={k:v for k,v in model.items() if k!='alpha'})
            write(dest/'done.json',receipts[arm])
    write(folder/'complete.json',dict(time=time.time(),mode=mode,uid=uid,rows=len(idx),receipts=receipts,
         claim=sha256(folder/'claim.json'),parent=sha256(folder/'parent.json'),peak=torch.cuda.max_memory_allocated()))
    print(iso(),uid,mode,len(receipts),len(idx),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('mode',choices=('solve','test'))
    cli.add_argument('seed',type=int)
    cli.add_argument('ft',type=int)
    cli.add_argument('task')
    cli.add_argument('fold',type=int)
    run(**vars(cli.parse_args()))
