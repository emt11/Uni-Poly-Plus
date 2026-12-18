"""Matched GP solves, exclusive claims and global TEST barrier."""
import os
import time
import numpy as np
import torch
from scripts import overlap_kernel as kernel, chainmap_gp as parent
from scripts.chainmap_network import save_pack
from scripts.order_response import setup_device
from scripts.response_common import read_y
from scripts.response_readout import features
from scripts.overlap_common import (OUT, DATA, ROOT, BD, C, ARMS, CFG, checked, read, write, append,
    sha256, digest, iso, require, registered, guard)


def claim(folder,token):
    folder.mkdir(parents=True,exist_ok=False)
    write(folder/'claim.json',dict(**token,pid=os.getpid(),time=time.time(),gpu=os.environ['CUDA_VISIBLE_DEVICES']))


def inventory():
    sha=read(OUT/'feature_seal.json')['sha256']
    info=read(checked(OUT/'feature_manifest.json',sha))
    for k,h in info['proof'].items():
        checked(OUT/k,h)
    require(read(OUT/'physics_audit.json')['passed'] and read(OUT/'pilot_summary.json')['passed'],'physics gates')
    return info['matrix'],sha


def freeze():
    reg,token=registered()
    _,fea=inventory()
    units={}
    total=0
    for uid,u in reg['units'].items():
        path=OUT/'fit'/uid
        rec=read(path/'done.json')
        require(rec['token']==dict(uid=uid,registration=token,features=fea,seal=None)
            and set(rec['arms'])==set(ARMS) and len((path/'calls.jsonl').read_text().splitlines())==8,'fit completeness')
        checked(path/'transforms.pt',rec['transforms'])
        for a,h in rec['arms'].items():
            checked(path/a/'best.pt',h)
        units[uid]=dict(arms=rec['arms'],transforms=rec['transforms'],input=u,done=sha256(path/'done.json'))
        total+=len(u['test'])*8
    require(len(units)==210 and total==282000,'global freeze count')
    write(OUT/'frozen.json',dict(units=units,registration=token,features=fea,source=reg['sources'],
        kernels=[*kernel.ORIGINAL,'G',kernel.EXTRA],utc=iso(),pid=os.getpid()))
    write(OUT/'seal.json',dict(sha256=sha256(OUT/'frozen.json'),time=time.time(),gp=1680,rows=total))


def barrier(token,fea):
    marker=read(OUT/'seal.json')
    receipt=read(OUT/'freeze_exit.json')
    require(receipt['exit']==0 and receipt['end']>=marker['time'],'freeze exit')
    frozen=read(checked(OUT/'frozen.json',marker['sha256']))
    require(frozen['registration']==token and frozen['features']==fea and len(frozen['units'])==210
        and all(set(v['arms'])==set(ARMS) for v in frozen['units'].values()),'incomplete freeze')
    return frozen['units'],marker['sha256']


def inputs(reg,u,rows,matrix):
    t=u['task']
    keys=[r['key'] for r in rows]
    a={}
    for path,h,cols in [(C/f'features/{t}.npz',u['matrix'],
            ['x','O','M','gram','fp','valid','ground',*kernel.ORIGINAL[5:]]),
            (BD/f'{t}.npz',reg['sorted'][t],['sorted'])]:
        with np.load(checked(path,h)) as f:
            require(f['keys'].tolist()==keys,'input identity')
            a.update({k:torch.as_tensor(f[k],device='cuda') for k in cols})
    with np.load(checked(DATA/f'{t}.npz',matrix[t])) as f:
        require(f['keys'].tolist()==keys,'feature alignment')
        x={k:torch.as_tensor(f[k],device='cuda') for k in ('mask','D','S','Raw','N','T')}
        heavy=f['heavy']
    require(all(torch.isfinite(v).all() for v in [*a.values(),*x.values()]),'nonfinite input')
    return a,x,keys,heavy


def train(folder,uid,u,rows,base,kernels,pred,transforms,receipt):
    idx=u['train']
    mu,sd=parent.scale(u)
    y=read_y(u['task'],u['fold'],idx,rows,'train')
    require(np.allclose([mu,sd],[y.mean(),y.std()],rtol=1e-10,atol=1e-10),'target scaler')
    rhs=torch.as_tensor((y-mu)/sd,device='cuda')-.5*pred
    pilot=sorted(range(len(idx)),key=lambda n:rows[idx[n]]['key'])[:512]
    p=torch.tensor(pilot,device='cuda')
    receipt.update(pilot=pilot,transforms=save_pack(folder/'transforms.pt',transforms),fits={})
    sub=lambda x:x[p[:,None],p[None,:]]
    common={k:sub(x) for k,x in base.items()}
    ds={k:kernel.diagnostics(x) for k,x in common.items()}
    receipt['diagnostics']=ds
    receipt['cka']={'D-'+k:kernel.alignment(kernels['D'],m) for k,m in
        dict(response=base['response'],tensor=base['tensor'],fp=base['fp'],N=kernels['N']).items()}
    for arm in ARMS:
        path=folder/arm
        path.mkdir()
        mats=kernel.terms(base,kernels,arm)
        extra=mats['extra']
        require(torch.allclose(extra,extra.T,atol=1e-10,rtol=1e-10),'extra symmetry')
        small=dict(common,extra=sub(extra))
        ds[arm]=kernel.diagnostics(small['extra'])
        receipt['cka'][arm+'-G']=kernel.alignment(extra,base['G'])
        append(folder/'calls.jsonl',dict(arm=arm,start=time.time()))
        model=kernel.fit(mats,small,rhs,p)
        model.update(uid=uid,arm=arm,token=receipt['token'])
        sha=save_pack(path/'best.pt',model)
        saved=parent.read_weights(path/'best.pt',sha)
        estimate=kernel.predict(saved,mats)
        require(torch.equal(saved['alpha'],model['alpha']) and
                torch.allclose(estimate+saved['noise']*saved['alpha'].cuda(),rhs,atol=1e-7,rtol=1e-7),'GP readback')
        receipt['arms'][arm]=sha
        receipt['fits'][arm]={k:v for k,v in model.items() if k not in ('alpha','token')}


@torch.inference_mode()
def run(mode,uids):
    guard()
    torch.set_num_threads(1)
    setup_device()
    reg,token=registered()
    matrix,fea=inventory()
    formal=mode=='test'
    if formal:
        frozen,seal=barrier(token,fea)
    else:
        require(mode=='fit' and not (OUT/'frozen.json').exists(),'fit stage')
        seal=None
    for rel,h in reg['inputs'].items():
        checked(ROOT/rel,h)
    allrows=read(C/'rows.json')
    for uid in uids:
        torch.cuda.reset_peak_memory_stats()
        u=reg['units'][uid]
        rows=allrows[u['task']]
        role='test' if formal else 'train'
        idx=u[role]
        j=torch.tensor(u['train'],device='cuda')
        i=torch.tensor(idx,device='cuda')
        states=None
        if formal:
            entry=frozen[uid]
            require(entry['input']==u,'input drift')
            fit_dir=OUT/'fit'/uid
            states=parent.read_weights(fit_dir/'transforms.pt',entry['transforms'])
        a,x,keys,heavy=inputs(reg,u,rows,matrix)
        network,encoder=parent.parent_model(uid,u),parent.ordering(u)
        folder=OUT/mode/uid
        identity=dict(uid=uid,registration=token,features=fea,seal=seal)
        claim(folder,identity)
        pred=parent.forward(network,rows,idx)
        latent=features(encoder,a,'O',len(rows),j,i if formal else None)
        base,old=kernel.bank(a,latent,j,i,states['base'] if formal else None)
        kernels,new=kernel.response_terms(x,keys,heavy,j,i,states['response'] if formal else None)
        receipt=dict(token=identity,arms={},rows=len(idx),pid=os.getpid(),gpu=os.environ['CUDA_VISIBLE_DEVICES'])
        if not formal:
            train(folder,uid,u,rows,base,kernels,pred,dict(base=old,response=new),receipt)
        else:
            mu,sd=parent.scale(u)
            estimates={}
            for arm in ARMS:
                model=parent.read_weights(fit_dir/arm/'best.pt',entry['arms'][arm])
                require((model['uid'],model['arm'])==(uid,arm) and model['token']==dict(identity,seal=None),'model identity')
                append(folder/'calls.jsonl',dict(arm=arm,start=time.time()))
                yhat=mu+sd*(.5*pred+kernel.predict(model,kernel.terms(base,kernels,arm)))
                require(yhat.shape==(len(idx),) and torch.isfinite(yhat).all(),'invalid prediction')
                estimates[arm]=yhat.cpu().numpy()
            truth=read_y(u['task'],u['fold'],idx,rows,'test')
            for arm,est in estimates.items():
                path=folder/(arm+'.csv')
                parent.save_csv(path,arm,u,rows,idx,truth,est)
                receipt['arms'][arm]=sha256(path)
        receipt.update(end=time.time(),peak=torch.cuda.max_memory_allocated())
        write(folder/'done.json',receipt)
        del a,x,base,kernels,latent,network,encoder
        print(iso(),mode,uid,flush=True)
