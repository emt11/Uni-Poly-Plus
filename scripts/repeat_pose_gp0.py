"""Isolated intercept-only mean diagnostic for the archived B kernel bank."""
import numpy as np
import torch
from scripts import contactph_kernel as kernel, response_gp as gp
from scripts.order_response_kernel import order_similarity
from scripts.repeat_pose_common import BD,C,checked,require
from src.dataset.repeat_pose import COLUMNS


def bank(a,z,train,query,stats=None):
    base=dict(gp.covariances('D',a,z,train,query))
    require(tuple(base)==kernel.ORIGINAL,'G0 base')
    centers={}
    def block(name,m):
        x,centers[name]=kernel.center(m,a['valid'],train,query,None if stats is None else stats[name])
        return x
    chem=(block('sorted',order_similarity(a['sorted'],train,query))+block('fp',base['fp']))/2
    field=(block('response',base['response'])+block('tensor',base['tensor']))/2
    extra=block('product',chem*field)
    require(all(torch.isfinite(v).all() for v in (*base.values(),extra)),'nonfinite kernel')
    return base,extra,centers


def arrays(task,inputs,rows,device):
    with np.load(checked(C/'features'/f'{task}.npz',inputs['matrix'])) as f:
        a={k:torch.as_tensor(f[k],device=device) for k in (*COLUMNS,'comp','density','backbone','gram','fp')}
    with np.load(checked(BD/f'{task}.npz',inputs['sorted'])) as f:
        require(f['keys'].tolist()==[r['key'] for r in rows],'G0 row order')
        a['sorted']=torch.as_tensor(f['sorted'],device=device)
    return a


@torch.inference_mode()
def execute(u,rows,net,device,*,target=None,model=None):
    fit=model is None
    require((target is not None)==fit and u['ft'] is None and u['arm']=='G0','G0 identity')
    a=arrays(u['task'],u['inputs'],rows,device)
    idx=u['roles']['train']
    train=torch.tensor(idx,device=device)
    q=train if fit else torch.tensor(u['roles']['test'],device=device)
    z=torch.zeros((len(rows),256),device=device)
    for ix in ([train] if fit else [train,q]):
        z[ix]=net(32*torch.cat((a['x'][ix],a['O'][ix]),1))
    base,extra,centers=bank(a,z,train,q,None if fit else model['centers'])
    if fit:
        pilot=sorted(range(len(idx)),key=lambda i:rows[idx[i]]['key'])[:512]
        result=kernel.fit(base,extra,torch.tensor(pilot,device=device),torch.as_tensor(target,dtype=torch.double,device=device))
        return dict(solution=result,centers=centers,pilot=pilot)
    return kernel.predict(model['solution'],base,extra).cpu().numpy()
