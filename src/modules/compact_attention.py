"""Six-layer width-256 native graphs with identical parameters for dot/additive edge scores."""

from src.training import seed_policy
import torch
from torch import nn
from torch_geometric.utils import softmax
from src.modules import ua3d_base_ptmid_r1 as mid
from src.modules.glt_dual import MIPSLocalAtomEmbedding,MIPSSinglePathNodeBias,TransformerBlock,mean_pool

WIDTH=256


class EdgeAttention(nn.Module):
    def __init__(self,dropout,add):
        super().__init__()
        self.add=add
        self.qkv=nn.Linear(WIDTH,3*WIDTH)
        self.dropout=nn.Dropout(dropout)

    def forward(self,states,source,target,bias):
        q,k,v=self.qkv(states).reshape(-1,3,8,32).unbind(1)
        x,y=q[source].float(),k[target].float()
        score=(torch.tanh(x+y) if self.add else x*y).sum(-1)*WIDTH**-.5
        att=softmax(score+bias.float(),target,num_nodes=len(states)).to(v)
        return torch.zeros_like(v).index_add(0,target,self.dropout(att)[:,:,None]*v[source]).reshape(-1,WIDTH)


class Block(TransformerBlock):
    def __init__(self,p,o8,add):
        nn.Module.__init__(self)
        self.norm1,self.norm2=nn.LayerNorm(WIDTH),nn.LayerNorm(WIDTH)
        self.attention=EdgeAttention(p,add)
        self.output=nn.Linear(WIDTH,WIDTH)
        self.dropout=nn.Dropout(p)
        self.ffn=nn.Sequential(nn.Linear(WIDTH,4*WIDTH),nn.GELU(),nn.Dropout(p) if o8 else nn.Identity(),nn.Linear(4*WIDTH,WIDTH))


class WidthEncoder:
    def compact(self,arm,source=None):
        p=.1 if self.pretraining else 0.
        add=arm=='ADD256'
        if arm not in ('DOT256','ADD256'):
            raise ValueError('compact operator')
        with seed_policy.initialization_rng(120226):
            o,e=self.o8,self.encoder3d
            o.atom_embedding=MIPSLocalAtomEmbedding(WIDTH)
            o.path_bias=MIPSSinglePathNodeBias(WIDTH,8,2)
            o.layers=nn.ModuleList([Block(p,True,add) for _ in range(6)])
            e.endpoint=nn.Linear(101,WIDTH)
            e.distance_projection=nn.Linear(256,WIDTH)
            e.angle_value=nn.Linear(128,WIDTH)
            e.triplet=nn.Sequential(nn.Linear(2*WIDTH,WIDTH),nn.GELU(),nn.Linear(WIDTH,WIDTH))
            e.layers=nn.ModuleList([Block(p,False,add) for _ in range(6)])
            for mod in e.modules():
                if isinstance(mod,nn.Linear):
                    nn.init.normal_(mod.weight,std=.02)
                    if mod.bias is not None:
                        nn.init.zeros_(mod.bias)
            e.mask_token=nn.Parameter(torch.empty(WIDTH))
            nn.init.normal_(e.mask_token,std=.02)
            self.norm2,self.norm3=nn.LayerNorm(WIDTH),nn.LayerNorm(WIDTH)
            self.A2,self.A3=nn.Linear(WIDTH,256),nn.Linear(WIDTH,256)
            if self.pretraining:
                self.atom_head[0]=nn.Linear(WIDTH,256)
                self.line_head[0]=nn.Linear(WIDTH,256)
        if source is not None:
            state=self.state_dict()
            if set(state)!=set(source):
                raise ValueError('native and compact parameter roles')
            for k,t in source.items():
                if state[k].shape==t.shape and state[k].dtype==t.dtype:
                    state[k]=t
            mid.native.strict_module_state(self,state)

    def encode_modalities(self,batch,labels=None):
        fp=batch.morgan_fp
        if (fp.shape!=(len(batch.identity),2048) or not ((fp==0)|(fp==1)).all()
                or not ((fp.sum(-1)>0)&(fp.sum(-1)<2048)).all()):
            raise ValueError('compact FP schema')
        if (self.pretraining and not batch.availability.all()) or (labels is not None and 'fp_target' in labels):
            raise ValueError('compact PT availability or targets')
        split_3d = batch.three_d is not None and self.encoder3d.mask_token.device != fp.device
        encoded_3d = self.encode_3d(batch.three_d, labels) if split_3d else None
        fp_device = next(self.fp_encoder.parameters()).device
        zfp = self.encode_fp(fp, fp_device) if fp_device != fp.device else None
        with self.rng_context(0,fp.device):
            atoms,_=self.o8(batch.two_d)
        h2=self.norm2(mean_pool(atoms,batch.two_d.canonical_graph_index,len(fp)))
        h3=h2.new_zeros((len(fp),WIDTH))
        bonds=None
        if batch.three_d is not None and not split_3d:
            bonds,graph,valid=self.encode_3d(batch.three_d,labels)
            if not valid.all():
                raise ValueError('invalid geometry in compact 3D subbatch')
            h3=h3.index_copy(0,batch.three_d_rows,self.norm3(graph))
        if zfp is None:
            zfp = self.encode_fp(fp, fp_device)
        if split_3d:
            bonds,graph,valid=encoded_3d
            if not valid.all():
                raise ValueError('invalid geometry in compact 3D subbatch')
            bonds=bonds.to(fp.device,non_blocking=True)
            graph=graph.to(fp.device,non_blocking=True)
            h3=h3.index_copy(0,batch.three_d_rows,self.norm3(graph))
        if self.pretraining:
            self.counters=[n+1 for n in self.counters]
        return [self.A2(h2),self.A3(h3)*batch.availability[:,1:2].to(h3),
                zfp.to(fp.device,non_blocking=True)],atoms,bonds


class CompactFT(WidthEncoder,mid.base.BaseOptFuse):
    def __init__(self,arm):
        super().__init__(False,ft=mid.FT)
        self.compact(arm)
