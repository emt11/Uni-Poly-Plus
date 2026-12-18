"""Fold transforms and row-aware batches. No label reader on the inference path."""
import numpy as np
import torch
from src.dataset.ua3m_paperfuse import collate, ModalBatch
from scripts.repeat_pose_common import require

ELECTRONIC=('homo','lumo','gap','frontier','charge','response','tensor')
COLUMNS=('x','O','M','hasC0','ground','valid')+ELECTRONIC


def pca(x):
    x=np.asarray(x,dtype='d')
    require(x.ndim==2 and len(x)>0 and np.isfinite(x).all(),'PCA input')
    mu=x.mean(0)
    y=x-mu
    _,s,v=np.linalg.svd(y,full_matrices=False)
    r=min(32,int((s>s[0]*1.e-10).sum()))
    basis=np.zeros((x.shape[1],32))
    vec=v[:r]
    basis[:,:r]=(vec*np.sign(vec[np.arange(r),abs(vec).argmax(1)])[:,None]).T
    return dict(mu=mu,basis=basis,singular=s,variance=s*s/max(1,len(x)-1),
                scale=max(1.e-8,float(np.mean((y@basis)**2)**.5)),n=len(x),rank=r)


def electronics(a):
    x=np.concatenate([a[k] for k in ELECTRONIC],1).astype('d')
    g,v,c=a['ground'],a['valid'],a['hasC0']
    require(x.shape==(len(c),52) and all(t.dtype==bool for t in (g,v,c)) and
            (v<=g).all() and (g<=c).all(),'electronic schema')
    return ((x[:,:41],g),(x[:,41:],v))


def fit_common(a):
    state={'M':pca(a['M'][a['hasC0']])}
    for name,(x,valid) in zip(('ground','valid'),electronics(a)):
        vals=x[valid]
        require(np.isfinite(vals).all(),name)
        mu=vals.mean(0) if len(vals) else np.zeros(x.shape[1])
        sd=vals.std(0) if len(vals) else np.ones_like(mu)
        state[name]=dict(mu=mu,scale=np.where(sd>1.e-10,sd,1.),n=len(vals))
    return state


def transform(a,latent,state):
    def project(name,x):
        s=state[name]
        return (((x-s['mu'])@s['basis'])/s['scale']).clip(-5,5)
    m=project('M',a['M'])
    m[~a['hasC0']]=0
    blocks=[project('O',latent),m]
    for name,(x,v) in zip(('ground','valid'),electronics(a)):
        s=state[name]
        z=((x-s['mu'])/s['scale']).clip(-5,5)
        z[~v]=0
        blocks.append(z if s['n'] else np.zeros_like(z))
    x=np.column_stack([*blocks,a['ground'],a['valid']]).astype('f')
    require(x.shape==(len(m),118) and np.isfinite(x).all(),'context')
    return x


def subset(arrays,rows):
    return {k:arrays[k][rows] for k in COLUMNS}


@torch.no_grad()
def encode(net,a):
    net.eval().requires_grad_(False)
    x=torch.as_tensor(np.concatenate([a['x'],a['O']],1),dtype=torch.float32)
    return net(x.to(next(net.parameters()).device)*32).cpu().numpy()


class PoseBatch(ModalBatch):
    def __init__(self,base,keys,ctx,psi,valid):
        super().__init__(base.two_d,base.three_d,base.three_d_rows,base.morgan_fp,base.availability,base.identity,base.y)
        self.keys,self.ctx,self.psi,self.valid=keys,ctx,psi,valid

    def to(self,device,non_blocking=False):
        return PoseBatch(super().to(device,non_blocking),self.keys,*(x.to(device,non_blocking=non_blocking)
                         for x in (self.ctx,self.psi,self.valid)))


def align(ids,pose,mode):
    index={int(v):i for i,v in enumerate(pose['canonical_id'])}
    require(len(index)==len(ids)==len(set(ids)) and set(ids)==set(index),'canonical IDs')
    rows=[index[i] for i in ids]
    return pose['psi_'+mode][rows],pose['pose_valid'][rows]


def pack(samples,arm,labels=None):
    """Each sample includes an unlabelled InputCache item, pose, identity and context."""
    keys,graphs,ctx,psi,mask=[],[],[],[],[]
    for i,x in enumerate(samples):
        g=x['graph']
        task,row,key,smiles=x['id']
        require(g['identity']==smiles and x['pose']['key']==key and g['available']==x['available'],'graph identity')
        ids=x['ids']
        require(len(g['two_d'].mips_x)==len(ids),'2D rows')
        a,m=align(ids,x['pose'],arm if arm in ('A','I') else 'J')
        require(g['available'] or not m.any(),'pose without C0')
        psi.append(a)
        mask.append(m)
        keys.append(x['id'])
        ctx.append(x['ctx'])
        graphs.append(dict(g,y=torch.tensor(0. if labels is None else labels[i],dtype=torch.float32)))
    b=collate(graphs)
    if labels is None:
        b.y=None
    require(torch.equal(b.two_d.canonical_graph_index,torch.repeat_interleave(torch.arange(len(samples)),
                        torch.tensor(list(map(len,mask))))),'graph order')
    return PoseBatch(b,keys,torch.tensor(np.stack(ctx),dtype=torch.float32),
                     torch.tensor(np.concatenate(psi),dtype=torch.float32),torch.from_numpy(np.concatenate(mask)))


def batches(samples,labels,arm,seed):
    data=list(zip(samples,labels,strict=True))
    def combine(batch):
        xs,ys=zip(*batch)
        return pack(xs,arm,ys)
    return torch.utils.data.DataLoader(data,batch_size=24,shuffle=True,num_workers=0,drop_last=False,
        generator=torch.Generator().manual_seed(seed),collate_fn=combine)
