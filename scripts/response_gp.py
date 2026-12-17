"""Restricted likelihood for one additive kernel, with a flat intercept."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
import torch
from torch import nn
from torch.nn import functional as F
from scripts.chain_common import require

AMPLITUDE_SD=1.6
PILOT=512


def encoder():
    return nn.Sequential(nn.Linear(3072,768), nn.SiLU(), nn.LayerNorm(768),
                         nn.Linear(768,256), nn.LayerNorm(256))


def covariances(arm, arrays, z, train, query):
    """No input other than the train rows may set a feature scale or center."""
    codes=('A','O','Q','D','L','S','U')
    require(arm in codes,'kernel recipe')
    seq='A' if arm=='A' else 'O'
    i,j=query,train

    def block(name):
        return arrays[name][i[:,None],j[None,:]].double()

    def cos(v):
        v=F.normalize(v.double(),dim=1)
        return v[i]@v[j].T

    def real(key,mask=None):
        x=arrays[key].double()
        r=j if mask is None else j[arrays[mask][j]]
        require(r.numel()>=2,'no valid training data')
        loc=x[r].mean(0)
        sd=x[r].std(0,unbiased=False)
        norm=((x-loc)/torch.where(sd>1.e-10,sd,1.)).clamp(-5,5)
        if mask is not None:
            avail=arrays[mask][:,None]
            norm=torch.cat([norm*avail,(~avail).double()],1)
        a,b=norm[i],norm[j]
        # Mixture within a descriptor family allows smooth and linear effects.
        dot=a@b.T
        d2=(a.square().sum(1)[:,None]+b.square().sum(1)[None,:]-2*dot).clamp_min(0.)
        dim=sd.gt(1.e-10).sum().clamp_min(1)
        return .45*dot/dim+.55*torch.exp(-.5*d2/dim)

    yield 'periodic',block('gram')
    yield 'fp',block('fp')
    s=cos(arrays[seq])
    yield 'order',s/(2.-s)
    z=z.double()
    h=cos(z-z[j].mean(0))
    yield 'latent',.5*(h+h.square())
    yield 'trimer',cos(arrays['M'])
    for key in ('comp','backbone','density'):
        yield key,real(key)
    if arm in ('A','O'):
        return
    for key in ('homo','lumo','gap','frontier','charge'):
        yield key,real(key,'ground')
    if arm=='Q':
        return
    for key in ('response','tensor'):
        yield key,real(key,'valid')
    if arm in ('L','S','U'):
        yield 'local',real('shuffled' if arm=='S' else 'local','valid')


def objective(theta, mats, y, prior):
    """Profile out the constant. Gradient includes the restricted determinant."""
    n=len(y)
    w=np.exp(theta)
    C=(w[:-1]@mats).reshape(n,n)
    C.flat[::n+1]+=w[-1]
    f=cho_factor(C,lower=True,overwrite_a=True,check_finite=False)
    precision=cho_solve(f,np.eye(n),check_finite=False)
    u=precision.sum(1)
    den=u.sum()
    P=precision-np.outer(u,u)/den
    dual=P@y
    val=.5*(np.log(den)+y@dual+2*np.log(f[0].diagonal()).sum())
    J=P-np.outer(dual,dual)
    gradient=.5*w*np.r_[mats@J.ravel(),np.trace(J)]
    reg=(theta-prior)/AMPLITUDE_SD
    return val+.5*(reg@reg),gradient+reg/AMPLITUDE_SD


def amplitudes(terms, y):
    k=np.stack([b.detach().cpu().numpy() for b in terms.values()])
    require(np.isfinite(k).all() and np.allclose(k,k.transpose(0,2,1),atol=1e-9,rtol=0.),'pilot kernel')
    scale=np.maximum(.03,np.diagonal(k,axis1=1,axis2=2).mean(1)-k.mean((1,2)))
    mats=(k/scale[:,None,None]).reshape(len(k),-1)
    a=np.asarray(y,dtype='d')
    require(a.std()>1.e-9 and np.isfinite(a).all(),'training residual')
    prior=np.log(np.r_[np.full(len(k),.92/len(k)),.08])
    res=minimize(objective,prior,args=(mats,(a-a.mean())/a.std(),prior),jac=True,
                 method='L-BFGS-B',bounds=[(-11.,3.)]*len(prior),
                 options={'maxiter':40,'ftol':1e-8,'gtol':1e-5,'maxls':30})
    require(res.status in (0,1) and res.nit<=40 and np.isfinite(res.x).all() and
            np.isfinite(res.fun) and np.isfinite(res.jac).all(),str(res.message))
    return dict(weights=dict(zip(terms,(np.exp(res.x[:-1])/scale).tolist())),
                noise=float(np.exp(res.x[-1])),iterations=int(res.nit),status=int(res.status),
                grad_inf=float(abs(res.jac).max()),value=float(res.fun))


def combine(model,terms):
    total=None
    keys=[]
    for key,mat in terms:
        keys.append(key)
        weight=model['weights'][key]
        if total is None:
            total=mat*weight
        else:
            total.add_(mat,alpha=weight)
    require(keys==list(model['weights']) and torch.isfinite(total).all(),'invalid GP kernel')
    return total


def fit(arm,arrays,z,train,identities,rhs):
    """Training-only pilot determines amplitudes. All training rows enter the solve."""
    require(len(set(identities))==len(identities)==len(train)==len(rhs),'GP train order')
    pilot=torch.as_tensor(sorted(range(len(train)),key=identities.__getitem__)[:PILOT],device=train.device)
    terms=dict(covariances(arm,arrays,z,train,train[pilot]))
    model=amplitudes({k:v[:,pilot] for k,v in terms.items()},rhs[pilot].cpu().numpy())
    del terms
    matrix=combine(model,covariances(arm,arrays,z,train,train))
    require(torch.allclose(matrix,matrix.T,rtol=1.e-10,atol=1.e-10),'asymmetric solve')
    matrix.diagonal().add_(model['noise'])
    chol=torch.linalg.cholesky(matrix)
    dual,u=torch.cholesky_solve(torch.stack([rhs,torch.ones_like(rhs)],1),chol).T
    offset=dual.sum()/u.sum()
    alpha=dual-offset*u
    require(torch.isfinite(alpha).all() and alpha.sum().abs()<1.e-6 and
            torch.allclose(matrix@alpha+offset,rhs,atol=1.e-7,rtol=1.e-7),'failed solve')
    return dict(**model,alpha=alpha.cpu(),offset=float(offset))


def predict(state,arm,arrays,z,train,query):
    mat=combine(state,covariances(arm,arrays,z,train,query))
    return mat@state['alpha'].to(mat.device)+state['offset']
