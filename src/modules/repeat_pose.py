"""One direct prediction head. No supervised parent, GP or prediction store."""
import torch
from torch import nn
from src.modules.add_response import AddResponse
from src.modules.add_response_pt import tensor_digest
from src.modules.ua3d_base_scratch3_r1 import new_head
from scripts.repeat_pose_common import TASKS, CFG, require, digest


def recipe(arm,pt,task,fold):
    from scripts.add_response_common import FT
    require(arm in CFG['neural_arms'],'unknown arm')
    return dict(arm='A50',pose_arm=arm,pt_seed=pt,source=f'P{pt}',task=task,fold=fold,
        features=False,head_seed=20261025+100*TASKS.index(task)+fold,
        ft=dict(FT,phead=.3 if arm=='J30' else .5))


def state_sha(model):
    return digest({k:tensor_digest(t) for k,t in model.state_dict().items()})


class RepeatPose(AddResponse):
    def __init__(self,cfg,pt=None):
        head=new_head(cfg['task'],cfg['fold']) if pt is not None else None
        super().__init__(cfg,pt,head)
        self.arm=cfg['pose_arm']
        self.original=sum(p.numel() for p in self.parameters())
        with torch.random.fork_rng(devices=[]),torch.no_grad():
            torch.default_generator.manual_seed(cfg['head_seed']+1000000)
            self.Wg=nn.Linear(8,16)
            self.Wa=nn.Linear(256,16)
            self.ln=nn.LayerNorm(256,eps=1e-5,elementwise_affine=False)
            for layer in (self.Wg,self.Wa):
                nn.init.xavier_uniform_(layer.weight)
                layer.bias.zero_()
            wide=nn.Linear(391,256)
            wide.weight.zero_()
            wide.weight[:,:256].copy_(self.head[0].weight)
            wide.bias.copy_(self.head[0].bias)
            self.head[0]=wide
        self.encoder3d.mask_token.requires_grad_(False)
        require(sum(p.numel() for p in self.parameters())-self.original==38816,'parameter delta')

    def pool(self,batch,atoms):
        ok=batch.valid
        require(atoms.shape==(len(ok),256),'atom alignment')
        ids=batch.two_d.canonical_graph_index[ok]
        h=nn.functional.silu(self.Wg(2*batch.psi[ok]-1))*(2*self.Wa(self.ln(atoms[ok])).sigmoid())
        out=h.new_zeros(len(batch.keys),16).index_add(0,ids,h)
        n=h.new_zeros(len(batch.keys),1).index_add(0,ids,h.new_ones((len(ids),1)))
        return out/n.clamp_min(1),(n>0).to(h)

    def predict(self,batch):
        z,atoms,_=self.encode_modalities(batch)
        f,weights=self.fuse(z,batch.availability)
        h,flag=self.pool(batch,atoms)
        ctx=batch.ctx
        if self.arm in ('N0','N1'):
            h=h*0
        if self.arm in ('N0','J0'):
            ctx=ctx.clone()
            ctx[:,64:116]=0
        y=self.head(torch.cat((f,ctx,h,flag),1)).view(-1)
        if not torch.isfinite(y).all() or not torch.isfinite(weights).all() or torch.count_nonzero(z[1][~batch.availability[:,1]]):
            raise FloatingPointError('prediction or missing modality')
        return y,weights,z
