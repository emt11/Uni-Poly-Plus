"""A matched graph/simplex encoder for covalent-relative contact persistence."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

N_CLASSES = 11
WIDTH = 64
ARMS = ('G','T','P','H')


def to_device(a,device):
    x = {k:torch.as_tensor(v,device=device) for k,v in a.items()}
    for k in ('group','z','edge','tri','hop'):
        x[k] = x[k].long()
    x['size'] = int(a['group'][-1])+1
    return x


def aggregate(x,indices,n,weights=None):
    w = x.new_ones(len(x),1) if weights is None else weights.to(x.dtype).reshape(-1,1)
    src = torch.cat((x*w,w),dim=1)
    total = src.new_zeros((n,src.shape[1])).index_add_(0,indices,src)
    return total[:,:-1] / total[:,-1:].clamp_min(1.)


def dense(n):
    return nn.Sequential(nn.Linear(n,WIDTH), nn.SiLU(), nn.Linear(WIDTH,WIDTH), nn.LayerNorm(WIDTH))


class RelativeEncoder(nn.Module):
    def __init__(self,arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.embedding = nn.Embedding(N_CLASSES+1,16)
        self.register_buffer('centers',torch.linspace(1.25,4.5,14))
        self.edge = dense(32+14+6+9)
        self.face = dense(WIDTH)
        self.update = dense(2*WIDTH)
        self.atom = dense(16+WIDTH)
        self.recover = nn.Linear(WIDTH,N_CLASSES)
        self.count = nn.Linear(2*WIDTH,N_CLASSES)

    def forward(self,b,masked=None):
        z = b['z'].clone()
        if masked is not None:
            z[masked] = N_CLASSES
        x = self.embedding(z)
        i,j = b['edge'].T
        a,c = x[i],x[j]
        radial = torch.exp(-.5*((b['d'][:,None]-self.centers)/.25).square())
        scale = b['live' if self.arm in ('P','H') else 'present'].to(x.dtype)
        hop = F.one_hot(b['hop']-1,6).to(x.dtype)
        edge = self.edge(torch.cat([a+c,(a-c).abs(),radial,hop,scale],dim=1))
        if self.arm in ('T','H'):
            tri = b['tri']
            face = self.face(edge[tri].mean(1))
            upper = aggregate(face.repeat_interleave(3,dim=0),tri.reshape(-1),len(edge))
        else:
            # Same edge-wise map, with the incidence map replaced by identity.
            upper = self.face(edge)
        edge = edge+self.update(torch.cat((edge,upper),dim=1))
        lower = aggregate(edge.repeat_interleave(2,dim=0),b['edge'].flatten(),len(x))
        vertex = self.atom(torch.cat([x,lower],dim=1))
        g,n,mid = b['group'],b['size'],b['center']
        incident = mid[i] | mid[j]
        nodes = aggregate(vertex,g,n,mid)
        pool = aggregate(edge,g[i],n,incident)
        summary = torch.cat([nodes,pool],dim=1)
        if masked is not None:
            frequencies = aggregate(F.one_hot(b['z'],N_CLASSES).float(),g,n,mid)
            atom_loss = F.cross_entropy(self.recover(vertex[masked]),b['z'][masked])
            aux = F.mse_loss(self.count(summary).softmax(-1),frequencies)
            return atom_loss+.25*aux
        # Retain scale-local information without treating correlated classes as independent bars.
        profiles = aggregate((edge[:,:16,None]*scale[:,None,:]).flatten(1),g[i],n,incident)
        return torch.cat([summary,profiles],dim=1)


def pool_views(matrix,counts):
    if matrix.ndim!=2 or min(counts)<1 or max(counts)>3 or sum(counts)!=len(matrix):
        raise ValueError('views must be contiguous and valid')
    parts = np.split(matrix,np.cumsum(counts)[:-1])
    return np.stack([np.concatenate([p.mean(0),p.std(0)]) for p in parts])
