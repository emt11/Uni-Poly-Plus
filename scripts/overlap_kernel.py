"""Training-only state for the archived B covariance and the eight 17th terms."""
import numpy as np
import torch
import torch.nn.functional as F
from scripts import response_gp as gp
from scripts.contactph_kernel import center, ORIGINAL
from scripts.order_response_kernel import order_similarity
from scripts.overlap_common import CFG, ARMS, salted, require

EXTRA=dict(AS='S',XS='S',AD='D',XD='D',XR='Raw',XT='T',XN='N',XQ='Q')


def donors(keys,heavy,mask,train):
    """All values in the donor index are valid training rows."""
    pool={keys[i]:i for i in train if mask[i]}
    require(len(pool)>=2,'insufficient donors')
    sizes=np.array([heavy[i] for i in pool.values()])
    edges=np.quantile(sizes,[.25,.5,.75])
    bins=np.searchsorted(edges,heavy)
    groups=[[g] for g in range(4)]
    hashed=lambda k:salted(CFG['q_salt'],k)
    def members(group):
        return sorted((k for k,i in pool.items() if bins[i] in group),key=hashed)
    while True:
        small=next((i for i,g in enumerate(groups) if len(members(g))<2),None)
        if small is None:
            break
        i=min(small,len(groups)-2)
        groups[i:i+2]=[groups[i]+groups[i+1]]
    result=[-1]*len(keys)
    for group in groups:
        bank=members(group)
        rotated=dict(zip(bank,bank[1:]+bank[:1]))
        for i,key in enumerate(keys):
            if mask[i] and bins[i] in group:
                other=rotated[key] if key in rotated else bank[int(hashed(key),16)%len(bank)]
                require(other!=key,'fixed point')
                result[i]=pool[other]
    require([(i>=0) for i in result]==list(mask),'donor coverage')
    return dict(groups=groups,edges=edges.tolist(),index=result)


def scaler(x):
    require(len(x)>=2 and torch.isfinite(x).all(),'invalid scaler training data')
    sd=x.std(0,unbiased=False)
    active=sd>1e-10
    return x.mean(0).cpu(),torch.where(active,sd,1.).cpu(),active.cpu()


def transform(x,state,drop=True):
    loc,sd,active=(t.to(x.device) for t in state)
    z=((x-loc)/sd).clamp(-5,5)
    if drop:
        require(active.any(),'constant descriptor')
        return z[:,active]
    return z


def squared(a,b):
    return (a.square().sum(1)[:,None]+b.square().sum(1)[None,:]-2*(a@b.T)).clamp_min(0.)


def rbf(z,mask,i,j):
    k=torch.exp(-.5*squared(z[i],z[j])/z.shape[1])
    return k.masked_fill(~(mask[i,None]&mask[j][None,:]),0.)


def response_terms(x,keys,heavy,train,query,state=None):
    mask=x['mask']
    if state is None:
        require(torch.equal(train,query),'query scaler')
        state=dict(scales={k:scaler(x[k][train[mask[train]]]) for k in ('S','D','Raw','T','N')},
            donors=donors(keys,heavy,mask.cpu().tolist(),train.tolist()))
    kernels={}
    for k,s in state['scales'].items():
        z=transform(x[k],s)
        kernels[k]=rbf(z,mask,query,train)
        if k=='D':
            ix=torch.as_tensor(state['donors']['index'],device=z.device)
            kernels['Q']=rbf(z[ix.clamp_min(0)],mask,query,train)
    return kernels,state


def bank(a,latent,j,i,state=None):
    # Freeze even the historical training means and scales for later queries.
    fitting=state is None
    if fitting:
        require(torch.equal(j,i),'training bank')
        state=dict(latent=latent[j].double().mean(0).cpu(),scales={},centers={})
    def cosine(x):
        v=F.normalize(x.double(),dim=1)
        return v[i]@v[j].T
    s=cosine(a['O'])
    h=cosine(latent.double()-state['latent'].to(i.device))
    base=dict(periodic=a['gram'][i[:,None],j[None,:]].double(),fp=a['fp'][i[:,None],j[None,:]].double(),
        order=s/(2.-s),latent=.5*(h+h.square()),trimer=cosine(a['M']))
    for k in ORIGINAL[5:]:
        mask=None if k in ('comp','backbone','density') else a['valid' if k in ('response','tensor') else 'ground']
        if fitting:
            state['scales'][k]=scaler(a[k].double()[j if mask is None else j[mask[j]]])
        scale=state['scales'][k]
        z=transform(a[k].double(),scale,False)
        if mask is not None:
            z=torch.cat((z*mask[:,None],(~mask[:,None]).double()),1)
        p=max(int(scale[2].sum()),1)
        u,v=z[i],z[j]
        base[k]=.45*(u@v.T)/p+.55*torch.exp(-.5*squared(u,v)/p)
    require(tuple(base)==ORIGINAL,'original terms')
    def block(k,x):
        y,stats=center(x,a['valid'],j,i,None if fitting else state['centers'][k])
        if fitting:
            state['centers'][k]=stats
        return y
    chem=(block('sorted',order_similarity(a['sorted'],j,i))+block('fp',base['fp']))/2
    field=(block('response',base['response'])+block('tensor',base['tensor']))/2
    base['G']=block('product',chem*field)
    return base,state


def terms(base,kernels,arm):
    k=kernels[EXTRA[arm]]
    return dict(base,extra=k if arm in ('AS','AD') else base['G']*k)


def diagnostics(mat):
    a=mat.cpu().numpy()
    require(np.isfinite(a).all() and np.allclose(a,a.T,atol=1e-9,rtol=0),'Gram symmetry')
    eig=np.linalg.eigvalsh(a)
    require(eig[0]>=-1e-9*max(1.,eig[-1]),'Gram PSD')
    p=np.maximum(eig,0)
    pos=p[p>0]/max(p.sum(),1e-30)
    return dict(min_eig=float(eig[0]),max_eig=float(eig[-1]),rank=float(np.exp(-pos@np.log(pos))) if len(pos) else 0.,
        condition=float(eig[-1]/eig[0]) if eig[0]>1e-14*max(1.,eig[-1]) else None,
        scale=float(max(.03,np.diag(a).mean()-a.mean())))


def alignment(a,b):
    def unit(x):
        u=x-x.mean(0)-x.mean(1)[:,None]+x.mean()
        norm=u.norm()
        return u/norm if norm>1e-12 else None
    u,v=unit(a),unit(b)
    return float((u*v).sum()) if u is not None and v is not None else None


def fit(mats,sub,rhs,idx):
    state=gp.amplitudes(sub,rhs[idx].cpu().numpy())
    c=gp.combine(state,mats.items())
    require(torch.allclose(c,c.T,rtol=1e-10,atol=1e-10),'covariance symmetry')
    c.diagonal().add_(state['noise'])
    chol=torch.linalg.cholesky(c)
    dual,u=torch.cholesky_solve(torch.stack([rhs,torch.ones_like(rhs)],1),chol).T
    offset=dual.sum()/u.sum()
    alpha=dual-offset*u
    require(alpha.sum().abs()<1e-6 and torch.allclose(c@alpha+offset,rhs,atol=1e-7,rtol=1e-7),'GP residual')
    return dict(**state,alpha=alpha.cpu(),offset=float(offset))


def predict(state,mats):
    c=gp.combine(state,mats.items())
    return c@state['alpha'].to(c.device)+state['offset']
