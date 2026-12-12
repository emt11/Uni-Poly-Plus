"""A single Gaussian process on periodic, quantum and incidence features.

The offset has a flat prior. A restricted likelihood learns all log-variances
on training data. There is no validation selection, search or model averaging.
"""
import math

import torch
import torch.nn.functional as F

STEPS = 64
ARMS = ('B','G','T','P','H','H0')


def transform(x,good,train,*,standard=False):
    valid = good[train]
    if not valid.any():
        raise ValueError('no valid training examples in feature family')
    a = x[train][valid]
    v = x-a.mean(0)
    if standard:
        scale = a.std(0,correction=0)
        v = torch.where(scale>1.e-9,v/scale.clamp_min(1.e-9),0.).clamp(-4.,4.)
    return torch.where(good[:,None],v,0.)


def kernels(data,train,query,arm):
    if arm not in ARMS:
        raise ValueError(arm)
    blocks,weights = {},[]
    def add(name,k,prior):
        blocks[name] = k
        weights.append(prior)
    def latent(name,x,valid,weight):
        v = F.normalize(transform(x,valid,train),dim=1,eps=1.e-10)
        sim = v[query]@v[train].T
        add(name,(sim+sim.square())*.5,weight)
    def material(name,x,valid,weight):
        v = transform(x,valid,train,standard=True)
        d = v.shape[1]
        a,b = v[query],v[train]
        s = (a@b.T)/d
        dist = (a.square().mean(1,keepdim=True)+b.square().mean(1)[None,:]-2*s).clamp_min(0)
        add(name+'_linear',s,weight)
        add(name+'_radial',torch.exp(-dist*.5)*valid[query,None]*valid[None,train],weight)
        return v
    for name in ('wl','path','fp'):
        add(name,data[name][query[:,None],train],.11)
    valid = torch.ones(len(data['chem']),device=train.device,dtype=torch.bool)
    material('repeat',data['chem'],valid,.06)
    for j,name in enumerate(('z2','z3','zfp')):
        latent(name,data['base'][:,j],data['available'][:,j],.13)
    if arm!='H0':
        present = data['qvalid']
        v = material('physics',data['q'],present,.05)
        for j,name in enumerate(('homo','lumo','gap','midpoint')):
            add(name,v[query,j,None]*v[train,j][None,:],.04)
    if arm!='B':
        mean,sd = data['contact'].chunk(2,dim=1)
        geom = data['available'][:,1]
        latent('incidence',mean[:,:128],geom,.08)
        latent('profile',mean[:,128:],geom,.04)
        latent('variation',sd,geom,.025)
    result = torch.stack(list(blocks.values()),dim=0).contiguous()
    if not torch.isfinite(result).all():
        raise FloatingPointError('nonfinite kernel input')
    return tuple(blocks),result,result.new_tensor(weights+[.07]).log()


def posterior(c,y,need_inverse):
    L = torch.linalg.cholesky(c)
    t,u = torch.cholesky_solve(torch.stack([y,torch.ones_like(y)],dim=1),L).unbind(1)
    s = u.sum()
    intercept = t.sum()/s
    alpha = t-intercept*u
    value = .5*(alpha@y+s.log())+L.diag().log().sum()
    if not need_inverse:
        return value,intercept,alpha
    p = torch.cholesky_inverse(L)-u[:,None]*u[None,:]/s
    return value,.5*(p-alpha[:,None]*alpha[None,:])


def covariance(k,theta):
    w = theta.exp()
    n = k.shape[-1]
    v = (w[:-1]@k.flatten(1)).view(n,n)
    v.diagonal().add_(w[-1])
    return v


def objective(k,theta,initial,y):
    loss,g = posterior(covariance(k,theta),y,True)
    grad = torch.cat((k.flatten(1)@g.reshape(-1),g.trace().view(1)))*theta.exp()
    offset = theta-initial
    return loss+.5*offset.square().sum()/2.25, grad+offset/2.25


def fit(k,y,initial,*,steps=STEPS):
    if y.ndim!=1 or tuple(k.shape)!=(len(initial)-1,len(y),len(y)) or y.dtype!=torch.float64:
        raise ValueError('training dimensions or dtype')
    mean,scale = y.mean(),y.std(correction=0)
    if not (scale>1.e-10 and y.isfinite().all()):
        raise ValueError('invalid train labels')
    z = (y-mean)/scale
    theta = torch.nn.Parameter(initial.clone(),requires_grad=False)
    optimizer = torch.optim.Adam([theta],lr=.10)
    history = []
    for step in range(steps):
        loss,theta.grad = objective(k,theta,initial,z)
        norm = theta.grad.norm()
        if not torch.isfinite(loss+norm):
            raise FloatingPointError('invalid training objective')
        history.append(torch.stack([loss,norm]))
        optimizer.step()
        theta.clamp_(min=-9.,max=3.)
    c = covariance(k,theta)
    loss,offset,alpha = posterior(c,z,False)
    err = (c@alpha+offset-z).abs().max()
    if not (err<1.e-7 and torch.isfinite(loss)):
        raise FloatingPointError('invalid final posterior')
    return dict(theta=theta.detach(),alpha=alpha,intercept=offset,mean=mean,sd=scale,
                loss=loss,history=torch.stack(history),residual=err)


def predict(blocks,state):
    w = state['theta'][:-1].exp()
    contributions = (blocks@state['alpha'])*w[:,None]*state['sd']
    y = state['mean']+state['sd']*state['intercept']+contributions.sum(0)
    if not torch.isfinite(y).all():
        raise FloatingPointError('invalid prediction')
    return y,contributions
