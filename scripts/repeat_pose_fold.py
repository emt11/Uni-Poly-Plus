"""Registered neural fit and feature-only inference."""
import hashlib
import random
import time
from pathlib import Path
import numpy as np
import torch

from scripts.repeat_pose_common import (CFG,PLAN,OUT,C,DATA,FT,append,checked,endpoint,
    read,require,sha256,write,digest)
from scripts.add_response_writeback import snapshot
from src.dataset import repeat_pose as ds
from src.dataset.ua3d_pcgr_recovery_r1 import InputCache
from src.modules.repeat_pose import RepeatPose,recipe,state_sha
from src.modules.ua3d_base_opt_r6 import optimizer_ft
from src.modules.glt_dual import strict_module_state


def load(path,h):
    return torch.load(checked(path,h),map_location='cpu',weights_only=True,mmap=True)


def order_net(seed,h,device='cpu'):
    from scripts.response_gp import encoder
    pt=load(endpoint('O',seed),h)
    require((pt['seed'],pt['step'],pt['arm'])==(seed,3072,'O'),'O endpoint')
    net=encoder()
    strict_module_state(net,pt['state'])
    return net.eval().requires_grad_(False).to(device)


def save(path,value):
    with path.open('xb') as stream:
        torch.save(value,stream)
    return sha256(path)


def load_bundle(path,sha,device='cpu'):
    b=load(Path(path),sha)
    require(b['plan']==PLAN and b['columns']==ds.COLUMNS,'bundle schema')
    net=RepeatPose(b['recipe'])
    strict_module_state(net,b['state'])
    order=order_net(b['pt'],b['O'],'cpu')
    return net.eval().to(device),order,b


def numpy_tree(x):
    if isinstance(x,dict):
        return {k:numpy_tree(v) for k,v in x.items()}
    return x.numpy() if isinstance(x,torch.Tensor) else x


def context(xs,order,b):
    a={name:np.stack([x['features'][name] for x in xs]) for name in ds.COLUMNS}
    require(a['hasC0'].tolist()==[x['available'] for x in xs],'missing graph')
    return ds.transform(a,ds.encode(order,a),numpy_tree(b['transform']))


@torch.inference_mode()
def predict_features(bundle,features,*,standardized=False):
    """One or more unlabelled samples with id, graph, ids, pose, available, features."""
    net,order,b=bundle
    xs=[features] if isinstance(features,dict) else list(features)
    require(xs and all(set(x)=={'id','graph','ids','pose','available','features'} and
        x['id'][0]==b['task'] and set(x['features'])==set(ds.COLUMNS) for x in xs),'unlabelled schema')
    ctx=context(xs,order,b)
    out=forward(net,[dict(x,ctx=v) for x,v in zip(xs,ctx)])
    return out if standardized else out*b['sd']+b['mu']


def samples(u,rows,indices):
    cache=InputCache(FT)
    result=[]
    try:
        with np.load(checked(C/'features'/f"{u['task']}.npz",u['inputs']['matrix'])) as f:
            require(f['keys'].tolist()==[r['key'] for r in rows],'row identity')
            a=ds.subset(f,indices)
        manifest=read(checked(DATA/'pose_manifest.json',u['inputs']['pose']))
        for i,r in enumerate(indices):
            x=rows[r]
            ident=(x['task'],x['row'],x['key'],x['smiles'])
            require(ident[:2]==(u['task'],r),'raw row')
            g=cache.get(*ident)
            d=manifest[x['key']]
            require(d['atom_sha']==hashlib.sha256(g['two_d'].mips_x.numpy().tobytes()).hexdigest(),'atom order')
            with np.load(checked(DATA/'pose'/f"{x['key']}.npz",d['sha'])) as p:
                pose={k:p[k] for k in p.files}
            result.append(dict(id=ident,graph=g,ids=list(range(len(g['two_d'].mips_x))),pose=pose,
                available=x['available'],features={k:v[i] for k,v in a.items()}))
    finally:
        cache.close()
    return result


@torch.no_grad()
def forward(net,xs):
    dev=next(net.parameters()).device
    was=net.training
    net.eval()
    result=[]
    try:
        for i in range(0,len(xs),24):
            b=ds.pack(xs[i:i+24],net.arm).to(dev)
            require(b.y is None,'label in inference')
            result.extend(net.predict(b)[0].double().cpu().tolist())
    finally:
        net.train(was)
    return np.asarray(result)


def stages(model,stage):
    opt,_=optimizer_ft(model,stage)
    sched=torch.optim.lr_scheduler
    lr=(sched.CosineAnnealingLR(opt,10,eta_min=3.e-5) if stage=='head' else
        sched.CosineAnnealingWarmRestarts(opt,10,eta_min=1.e-6))
    return opt,lr


def fit(u,rows,y,yv,dest,device):
    cfg=recipe(u['arm'],u['pt'],u['task'],u['fold'])
    pt=load(endpoint('P',u['pt']),u['inputs']['P'])
    net=RepeatPose(cfg,pt)
    require(state_sha(net)==u['init_sha'],'initial weights')
    net.to(device)
    train,valid=[u['roles'][r] for r in ('train','validation')]
    cache=load(DATA/u['context'],u['feature_sha'])
    require(cache['indices']==train+valid,'context identity')
    xs=samples(u,rows,train+valid)
    ready=[dict(x,ctx=v.numpy()) for x,v in zip(xs,cache['ctx'],strict=True)]
    tr,va=ready[:len(train)],ready[len(train):]
    mu,sd=u['mu'],u['sd']
    loader=ds.batches(tr,(y-mu)/sd,u['arm'],u['ft'])
    random.seed(u['ft'])
    np.random.seed(u['ft'])
    torch.manual_seed(u['ft'])
    best=float('inf')
    steps=epoch=0
    order=hashlib.sha256()
    progress=dest/'consumption.json'
    for stage,epochs in [('head',10),('joint',60)]:
        opt,lr=stages(net,stage)
        for _ in range(epochs):
            epoch+=1
            net.train()
            seen=[]
            total=0.
            rates=lr.get_last_lr()
            for b in loader:
                seen.extend(x[1] for x in b.keys)
                write(progress,dict(steps=steps,attempted=steps+1,epoch=epoch,time=time.time()),replace=True)
                opt.zero_grad(set_to_none=True)
                loss,parts=net.training_loss(b.to(device))
                require(torch.isfinite(loss),'FT loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
                opt.step()
                total+=float(loss.detach())*len(b.keys)
                steps+=1
            require(sorted(seen)==sorted(train),'epoch coverage')
            order.update(np.asarray(seen,dtype='<i8').tobytes())
            lr.step()
            with torch.random.fork_rng(devices=[0] if device=='cuda' else []):
                val=float(np.mean((forward(net,va)*sd+mu-yv)**2)**.5)
                diag=float(np.mean((forward(net,tr[:24])*sd+mu-y[:24])**2)**.5)
            entry=dict(epoch=epoch,stage=stage,lr=rates,train_loss=total/len(train),train_eval_rmse=diag,
                       validation_rmse=val,order=order.hexdigest(),steps=steps,time=time.time())
            append(dest/'history.jsonl',entry)
            if val<best:
                best,selected,weights=val,entry,snapshot(net)
            write(progress,dict(steps=steps,attempted=steps,epoch=epoch,time=time.time()),replace=True)
    require(steps==u['expected_steps'] and epoch==70,'terminal work')
    strict_module_state(net,weights)
    expected=forward(net,tr[:24])*sd+mu
    b=dict(plan=PLAN,recipe=cfg,state=weights,pt=u['pt'],ft=u['ft'],task=u['task'],fold=u['fold'],
        O=u['inputs']['O'],geometry=CFG['geometry'],columns=ds.COLUMNS,transform=cache['transform'],
        missing='zero blocks after projection; ground, valid, pose flags retained',mu=mu,sd=sd,
        unit=digest(u),selected=selected,environment=u['environment'],code=u['code'])
    path=dest/'best.pt'
    h=save(path,b)
    loaded=load_bundle(path,h,device)
    actual=predict_features(loaded,xs[:24])
    np.testing.assert_allclose(expected,actual,atol=1.e-5,rtol=1.e-5)
    return dict(sha=h,selected=selected,steps=steps,order=order.hexdigest(),
        reload_max=float(abs(expected-actual).max()),history=sha256(dest/'history.jsonl'))
