"""Paired additive kernels for CHAINMAP. Common and switched slots are distinct."""
import numpy as np
import torch

from scripts import response_gp as reference
from scripts.chainmap_common import ARMS,require
from scripts.chainmap_topology import SINGLE_DIMS

ORIGINAL=('periodic','fp','order','latent','trimer','comp','backbone','density','homo','lumo',
          'gap','frontier','charge','response','tensor')
NEW=('W','W_pair','H','H_pair','S','S_pair')
INTERVENTIONS={'C':'000','W':'100','H':'010','S':'001','J':'111'}


def slots(arm):
    require(arm in ARMS[1:],'unregistered kernel arm')
    result={k:k for k in ORIGINAL}
    if arm!='D':
        for name,setting in zip('WHS',INTERVENTIONS[arm],strict=True):
            result[name]=name
            result[name+'_pair']=name+setting
    return result


def standardize(x,mask,train):
    chosen=train if mask is None else train[mask[train]]
    require(len(chosen)>=2,'no eligible training population')
    raw=x.double()
    loc=raw[chosen].mean(0)
    sd=raw[chosen].std(0,unbiased=False)
    norm=((raw-loc)/torch.where(sd>1.e-10,sd,1.)).clamp(-5,5)
    if mask is not None:
        norm=norm*mask[:,None]
    return norm,(sd>1.e-10).sum()


def switched(key,arrays,train,query):
    """Every scale and active dimension comes from valid training rows only."""
    x=arrays[key]
    if key=='H':
        first,n1=standardize(x[:,:SINGLE_DIMS],arrays['hasC0'],train)
        other,n2=standardize(x[:,SINGLE_DIMS:],arrays['hasH'],train)
        norm=torch.cat([first,other,(~arrays['hasC0'])[:,None].double(),(~arrays['hasH'])[:,None].double()],1)
        size=n1+n2
    else:
        mask=None if key.startswith('W') else arrays['has'+key[0]]
        norm,size=standardize(x,mask,train)
        if mask is not None:
            norm=torch.cat([norm,(~mask)[:,None].double()],1)
    left,right=norm[query],norm[train]
    dot=left@right.T
    d2=(left.square().sum(1)[:,None]+right.square().sum(1)[None,:]-2*dot).clamp_min(0.)
    dim=size.clamp_min(1)
    return .45*dot/dim+.55*torch.exp(-.5*d2/dim)


def bank(arrays,latent,train,query):
    terms=dict(reference.covariances('D',arrays,latent,train,query))
    require(tuple(terms)==ORIGINAL,'D kernel drift')
    for name in 'WHS':
        for suffix in ('','0','1'):
            key=name+suffix
            terms[key]=switched(key,arrays,train,query)
    require(all(value.shape==(len(query),len(train)) and torch.isfinite(value).all()
                for value in terms.values()),'nonfinite kernel')
    return terms


def contrast(terms):
    differences={}
    for signal in 'WHS':
        x,y=terms[signal+'0'],terms[signal+'1']
        delta=torch.linalg.vector_norm(y-x)
        differences[signal]=dict(max_abs=float((y-x).abs().max()),frobenius=float(delta),
                    relative=float(delta/torch.linalg.vector_norm(x).clamp_min(1.e-12)))
    return differences


def pick(terms,arm):
    for dest,src in slots(arm).items():
        yield dest,terms[src]


def amplitudes(terms,rhs):
    if tuple(terms)==ORIGINAL:
        return reference.amplitudes(terms,rhs)
    require(tuple(terms)==ORIGINAL+NEW,'paired kernel order')
    # Use the same restricted likelihood with one prior share spread over
    # the six topology/surface slots. None of the learned weights are tied.
    k=np.stack([v.detach().cpu().numpy() for v in terms.values()])
    require(np.isfinite(k).all() and np.allclose(k,k.transpose(0,2,1),atol=1.e-9,rtol=0.),'pilot covariance')
    scale=np.maximum(.03,np.diagonal(k,axis1=1,axis2=2).mean(1)-k.mean((1,2)))
    mats=(k/scale[:,None,None]).reshape(len(k),-1)
    y=np.asarray(rhs,dtype='d')
    require(y.std()>1.e-9 and np.isfinite(y).all(),'training residual')
    prior=np.log(np.r_[np.full(15,.92/16),np.full(6,.92/(16*6)),.08])
    result=reference.minimize(reference.objective,prior,args=(mats,(y-y.mean())/y.std(),prior),jac=True,
           method='L-BFGS-B',bounds=[(-11.,3.)]*len(prior),
           options={'maxiter':40,'ftol':1.e-8,'gtol':1.e-5,'maxls':30})
    require(result.status in (0,1) and result.nit<=40 and np.isfinite(result.x).all() and
            np.isfinite(result.fun) and np.isfinite(result.jac).all(),str(result.message))
    return dict(weights=dict(zip(terms,(np.exp(result.x[:-1])/scale).tolist())),
                noise=float(np.exp(result.x[-1])),iterations=int(result.nit),status=int(result.status),
                grad_inf=float(abs(result.jac).max()),value=float(result.fun))


def fit(arm,terms,pilot,rhs):
    selected={name:v[pilot[:,None],pilot[None,:]] for name,v in pick(terms,arm)}
    solution=amplitudes(selected,rhs[pilot].cpu().numpy())
    matrix=reference.combine(solution,pick(terms,arm))
    require(torch.allclose(matrix,matrix.T,rtol=1.e-10,atol=1.e-10),'asymmetric solve')
    matrix.diagonal().add_(solution['noise'])
    chol=torch.linalg.cholesky(matrix)
    dual,u=torch.cholesky_solve(torch.stack([rhs,torch.ones_like(rhs)],1),chol).T
    offset=dual.sum()/u.sum()
    alpha=dual-offset*u
    require(torch.isfinite(alpha).all() and alpha.sum().abs()<1.e-6 and
            torch.allclose(matrix@alpha+offset,rhs,atol=1.e-7,rtol=1.e-7),'invalid GP solve')
    return dict(**solution,alpha=alpha.cpu(),offset=float(offset))


def predict(model,arm,terms):
    cov=reference.combine(model,pick(terms,arm))
    return cov@model['alpha'].to(cov.device)+model['offset']
