"""Single-property residual readouts of the same fold-specific, frozen native model."""
from src.training import seed_policy
from functools import lru_cache
import os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from scripts.path_degree_fold import ROOT,CACHE,SPLITS,MID
from scripts.run_ua3d_base_ptmid_r1 import read
from src.dataset.ua3d_base_scratch3_r1 import loader
from src.modules import ua3d_base_ptmid_r1 as mid

ITEM=os.environ['UNI_OPT_ITEM']
ARMS={'27':('A','LATENT','STAT','SPECTRAL'),'28':('A','ZFP','RAWFP')}[ITEM]
PARENT=ROOT/'results/ua3d_optimization_20261124/06/r1'
SURFACE=ROOT/'results/ua3d_optimization_20261124/27/r1/surface'


def parent_unit(task,fold):
    frozen=read(PARENT/'frozen.json')
    u=frozen['units'][f'BASE/{task}/{fold}']
    cfg=u['config']
    if (frozen['plan'],cfg['arm'],cfg['task'],cfg['fold'],cfg['pt'])!=('UA3D-OPT-06-20261124','BASE',task,fold,str(MID)):
        raise ValueError('frozen A fold identity')
    return u


def load_backbone(unit):
    pack=torch.load(unit['best'],map_location='cpu',weights_only=False,mmap=True)
    if (pack['schema'],pack['config'],pack['scaler'],pack['epoch'],pack['estimator'])!=(
        'ua3d-opt-06-ft-r1',unit['config'],unit['scaler'],unit['epoch'],'BEST'):
        raise ValueError('frozen A parent checkpoint')
    result=mid.ft_model('MID50')
    mid.native.strict_module_state(result,pack['state_dict'])
    result.stage='joint'
    return result.eval().requires_grad_(False)


@lru_cache(maxsize=1)
def surfaces():
    rows=read(SURFACE/'rows.json')
    if read(SURFACE/'metadata.json')['status']!='COMPLETE':
        raise ValueError('surface inventory incomplete')
    with np.load(SURFACE/'features.npz',allow_pickle=False) as f:
        return rows,f['stat'],f['spec'],f['reason']


def surface_values(ds,positions,device):
    records,stat,spec,reasons=surfaces()
    targets=[]
    for p in positions:
        row=ds.indices[p]
        e=records[ds.task][row]
        if (e['row'],e['key'],e['smiles'],e['available'])!=(row,ds.keys[p],ds.smiles[p],
                                 ds.cache.mapping[ds.task][row]['available']):
            raise ValueError('surface feature row identity')
        targets.append(e['surface_index'])
    mask=np.array([idx is not None and reasons[idx]=='PASS' for idx in targets])
    stat_values=np.zeros((len(mask),16),np.float32)
    spec_values=np.zeros((len(mask),128),np.float32)
    ids=[idx for idx,valid in zip(targets,mask) if valid]
    stat_values[mask],spec_values[mask]=stat[ids],spec[ids]
    return dict(mask=torch.as_tensor(mask,device=device),stat=torch.as_tensor(stat_values,device=device),
                spec=torch.as_tensor(spec_values,device=device))


@torch.no_grad()
def extract(model,ds,positions,device):
    pos=list(positions)
    data={k:[] for k in ('yb','z','fp','y')}
    ids=[]
    for batch in loader(ds,pos):
        batch=batch.to(device)
        pred,_,z=model.predict(batch)
        ids+=list(batch.identity)
        for k,v in (('yb',pred),('z',torch.cat(z,dim=1)),('fp',batch.morgan_fp),('y',batch.y.flatten())):
            if not torch.isfinite(v).all():
                raise ValueError('nonfinite frozen features')
            data[k].append(v.detach())
    if ids!=[ds.smiles[i] for i in pos]:
        raise ValueError('fixed backbone order')
    values={k:torch.cat(items) for k,items in data.items()}
    if ITEM=='27':
        values.update(surface_values(ds,pos,device))
    return values


def projection(n,k,rng):
    return torch.randn(n,k,generator=rng)/n**.5


class Residual(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        if arm=='A':
            return
        with seed_policy.initialization_rng(120200+int(ITEM)):
            rng=None if seed_policy.ordinary() else torch.Generator().manual_seed(120200+int(ITEM))
            if ITEM=='27':
                self.register_buffer('p16',projection(768,16,rng))
                self.register_buffer('p128',projection(768,128,rng))
                self.head=nn.Sequential(nn.Linear(912,128),nn.GELU(),nn.Linear(128,1))
                last=self.head[-1]
                stats=(('z',768),('stat',16),('spec',128))
            else:
                self.register_buffer('p128',projection(256 if arm=='ZFP' else 2048,128,rng))
                self.head=last=nn.Linear(128,1)
                stats=(('projected',128),)
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
            for name,width in stats:
                self.register_buffer(name+'_mean',torch.zeros(width))
                self.register_buffer(name+'_scale',torch.ones(width))

    def fp_projection(self,d):
        x=d['z'][:,-256:] if self.arm=='ZFP' else d['fp']
        return x@self.p128

    @torch.no_grad()
    def fit_statistics(self,data,train):
        if self.arm=='A':
            return
        subset={k:v[train] for k,v in data.items()}
        if ITEM=='27':
            mask=subset['mask']
            if not mask.any():
                raise ValueError('no usable train surface')
            stats=dict(z=subset['z'],stat=subset['stat'][mask],spec=subset['spec'][mask])
        else:
            stats=dict(projected=self.fp_projection(subset))
        for name,x in stats.items():
            x=x.double()
            mean=x.mean(0)
            scale=x.std(0,unbiased=False)
            scale=torch.where(scale==0,torch.ones_like(scale),scale)
            if not torch.isfinite(mean).all() or not torch.isfinite(scale).all():
                raise ValueError('nonfinite training-fold statistics')
            getattr(self,name+'_mean').copy_(mean)
            getattr(self,name+'_scale').copy_(scale)

    def forward(self,data):
        yb=data['yb']
        if self.arm=='A':
            return yb
        if ITEM=='28':
            x=(self.fp_projection(data)-self.projected_mean)/self.projected_scale
            return yb+self.head(x).flatten()
        z=(data['z']-self.z_mean)/self.z_scale
        s,v=z@self.p16,z@self.p128
        if self.arm in ('STAT','SPECTRAL'):
            s=s+(data['stat']-self.stat_mean)/self.stat_scale
        if self.arm=='SPECTRAL':
            v=v+(data['spec']-self.spec_mean)/self.spec_scale
        pred=yb+self.head(torch.cat([z,s,v],dim=1)).flatten()
        return torch.where(data['mask'],pred,yb)


model=Residual
