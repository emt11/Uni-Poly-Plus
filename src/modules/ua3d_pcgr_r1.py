"""Registered covariant Gaussian and independent scalar implicit-surface slots."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from src.modules import ua3d_base_ptstable_r8 as source
from src.modules.ua3d_base_opt_r6 import alignment_terms

ARMS=('B0_MATCH','C00','G10','S01','GS11','GSC11')
G_ARMS=('G10','GS11','GSC11');S_ARMS=('S01','GS11','GSC11')
SCHEMA='ua3d-pcgr-best-r1'

def mlp(widths):
    layers=[]
    for a,b in zip(widths[:-1],widths[1:]):layers.extend((nn.Linear(a,b),nn.SiLU()))
    return nn.Sequential(*layers)

def boundary_field(q,pos,radii,category,atom_mask):
    """Differentiable arbitrary-query S input; production caches this fixed map."""
    onehot=F.one_hot(category,num_classes=8).to(q)*atom_mask[...,None]
    blocks=[]
    for start in range(0,q.shape[1],128):
        query=q[:,start:start+128];total=q.new_zeros((len(q),query.shape[1],8,3))
        for at in range(0,pos.shape[1],64):
            dist=torch.linalg.vector_norm(query[:,None]-pos[:,at:at+64,None],dim=-1)
            edge=torch.exp(-.5*((dist[...,None]-radii[:,at:at+64,None,None]-q.new_tensor([-1.,0.,1.]))/.5).square())
            total=total+torch.einsum('bnqk,bnc->bqck',edge,onehot[:,at:at+64])
        blocks.append(torch.log1p(total).flatten(-2))
    return torch.cat(blocks,dim=1)

class Gaussian(nn.Module):
    def __init__(self):
        super().__init__();self.chem=nn.Sequential(nn.Linear(11,32),nn.SiLU(),nn.Linear(32,3))
        nn.init.zeros_(self.chem[-1].weight)
        with torch.no_grad():self.chem[-1].bias.copy_(torch.tensor([0.,0.,math.log(.01/.99)]))
    def parameters_at(self,chem,radii,tensor):
        raw=self.chem(chem);amplitude=.5+torch.sigmoid(raw[...,0]);scale=radii*(.35+.30*torch.sigmoid(raw[...,1]));eta=2*torch.sigmoid(raw[...,2])
        identity=torch.eye(3,dtype=chem.dtype,device=chem.device)
        covariance=scale[...,None,None]**2*(identity+eta[...,None,None]*tensor)
        return amplitude,covariance
    def forward(self,q,pos,radii,category,chem,tensor,atom_mask):
        amp,cov=self.parameters_at(chem,radii,tensor);lower=torch.linalg.cholesky(cov)
        scales=q.new_tensor([.5,1.,2.]);onehot=F.one_hot(category,num_classes=8).to(q)*atom_mask[...,None]
        chunks=[]
        for start in range(0,q.shape[1],128):
            query=q[:,start:start+128];rho=q.new_zeros((len(q),len(query[0]),8,3))
            for at in range(0,pos.shape[1],64):
                delta=(query[:,None]-pos[:,at:at+64,None]).transpose(-1,-2)
                solved=torch.linalg.solve_triangular(lower[:,at:at+64],delta,upper=False)
                distance=solved.square().sum(-2)
                values=amp[:,at:at+64,None,None]*torch.exp(-.5*distance[...,None]/scales.square())
                rho=rho+torch.einsum('bnqk,bnc->bqck',values,onehot[:,at:at+64])
            chunks.append(torch.log1p(rho).flatten(-2))
        return torch.cat(chunks,dim=1)

class PCGR(nn.Module):
    def __init__(self,arm):
        super().__init__()
        if arm not in ARMS[1:]:raise ValueError('PCGR arm')
        self.arm=arm;self.gaussian=Gaussian();self.context=nn.Linear(768,24)
        self.g=mlp([48,128,128]);self.s=mlp([48,128,128])
        self.pg=mlp([256,128]);self.ps=mlp([256,128]);self.norm=nn.LayerNorm(256);self.output=nn.Linear(256,256)
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)
        self.density=nn.Linear(128,24);self.occupancy=nn.Linear(128,1);self.distance=nn.Linear(128,1)
    def forward(self,z,geometry,availability):
        rows=[i for i,g in enumerate(geometry) if g is not None]
        if rows!=availability.nonzero().view(-1).tolist():raise ValueError('PCGR availability/geometry bijection')
        result=z[0].new_zeros((len(z[0]),256))
        if not rows:return result,None
        valid=[geometry[i] for i in rows];nq=256 if self.arm=='C00' else 512
        q=torch.stack([g['q'][:nq] for g in valid]);context=self.context(torch.cat(z,-1)[rows])[:,None].expand(-1,nq,-1)
        if self.arm in G_ARMS:
            lengths=q.new_tensor([len(g['pos']) for g in valid],dtype=torch.long)
            pos=pad_sequence([g['pos'] for g in valid],batch_first=True)
            radii=pad_sequence([g['radii'] for g in valid],batch_first=True,padding_value=1.)
            category=pad_sequence([g['category'] for g in valid],batch_first=True)
            chem=pad_sequence([g['chem'] for g in valid],batch_first=True)
            tensor=pad_sequence([g['tensor'] for g in valid],batch_first=True)
            mask=torch.arange(pos.shape[1],device=q.device)[None]<lengths[:,None]
            gfield=self.gaussian(q,pos,radii,category,chem,tensor,mask)
        else:gfield=q.new_zeros((len(rows),nq,24))
        sfield=torch.stack([g['boundary'][:nq] for g in valid]) if self.arm in S_ARMS else torch.zeros_like(gfield)
        gh=self.g(torch.cat((gfield,context),-1));sh=self.s(torch.cat((sfield,context),-1))
        pg=self.pg(torch.cat((gh[:,:128].mean(1),gh[:,128:256].mean(1)),-1))
        ps=self.ps(torch.cat((sh[:,:128].mean(1),sh[:,128:256].mean(1)),-1))
        injection=self.output(self.norm(torch.cat((pg,ps),-1)))
        result=result.index_copy(0,torch.tensor(rows,device=q.device),injection)
        heads=dict(rows=rows,query_positions=len(rows)*nq,tower_queries=2*len(rows)*nq)
        if self.arm in G_ARMS:
            heads.update(log_density=self.density(gh[:,256:]),logit=self.occupancy(gh[:,256:]).squeeze(-1))
        if self.arm in S_ARMS:heads['sdf']=self.distance(sh[:,256:]).squeeze(-1)
        return result,heads

def balanced(value):
    """Each sample: mean within the three fixed strata, then equal stratum mean."""
    return torch.stack((value[:,:128].mean(1),value[:,128:192].mean(1),value[:,192:256].mean(1)),dim=1).mean(1).mean()

def geometric_loss(output,geometry,arm):
    if output is None or arm in ('B0_MATCH','C00'):return None,{}
    valid=[geometry[i] for i in output['rows']]
    distance=torch.stack([g['dstar'][256:] for g in valid]);teacher=torch.stack([g['teacher'][256:] for g in valid])
    target=torch.sigmoid(-distance/.2);parts={}
    if arm in G_ARMS:
        parts['LD']=balanced(F.smooth_l1_loss(output['log_density'],teacher,reduction='none',beta=1).mean(-1))
        parts['LO']=balanced(F.binary_cross_entropy_with_logits(output['logit'],target,reduction='none'))
    if arm in S_ARMS:
        parts['LS']=balanced(F.smooth_l1_loss(output['sdf'].clamp(-3,3)/3,distance.clamp(-3,3)/3,reduction='none',beta=1))
    if arm=='GSC11':parts['LC']=balanced((torch.sigmoid(output['logit'])-torch.sigmoid(-output['sdf']/.2)).square())
    loss=sum(value*(.02 if key=='LC' else .1) for key,value in parts.items())
    return loss,parts

class Model(nn.Module):
    def __init__(self,base,arm):
        super().__init__();self.base=base;self.arm=arm
        if arm not in ARMS:raise ValueError('unregistered arm')
        if arm!='B0_MATCH':
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(20261111);self.pcgr=PCGR(arm)
        self.last_geometry=None
    def predict(self,batch):
        z,_,_=self.base.encode_modalities(batch);f,weights=self.base.fuse(z,batch.availability)
        self.last_geometry=None
        if hasattr(self,'pcgr'):
            injection,self.last_geometry=self.pcgr(z,batch.geometry,batch.availability[:,1]);f=f+injection
        if not torch.isfinite(f).all() or not torch.isfinite(weights).all():raise FloatingPointError('nonfinite PCGR fusion')
        if torch.count_nonzero(z[1][~batch.availability[:,1]]):raise ValueError('missing3D native not zero')
        return self.base.head(f).view(-1),weights,z
    def training_loss(self,batch):
        pred,weights,z=self.predict(batch);mse=F.mse_loss(pred,batch.y.view(-1))
        sums,counts=alignment_terms(self.base.contrastive_features(z),batch.availability,batch.identity)
        align=sum(v/counts[k].clamp_min(1) for k,v in sums.items());entropy=source.native.entropy(weights)
        loss=mse+.08*align-.08*entropy
        auxiliary,parts=geometric_loss(self.last_geometry,batch.geometry,self.arm)
        if auxiliary is not None:loss=loss+auxiliary
        return loss,dict(mse=mse,align=align,entropy=entropy,**parts)

def initialize(pt,head,task,fold,arm):return Model(source.initialize(pt,head,task,fold),arm)

def optimizer(model,stage):
    if stage not in ('head','joint'):raise ValueError('FT stage')
    model.base.stage=stage
    def native(name):return name.startswith(tuple('base.'+n+'.' for n in source.NATIVE))
    for name,p in model.named_parameters():p.requires_grad_(name!='base.encoder3d.mask_token' and (stage=='joint' or not native(name)))
    groups=[]
    if stage=='joint':groups.append(dict(name='native',params=[p for n,p in model.named_parameters() if native(n) and p.requires_grad],lr=1e-4))
    groups.append(dict(name='modal_fusion_head_pcgr',params=[p for n,p in model.named_parameters() if not native(n) and p.requires_grad],lr=3e-4 if stage=='head' else 1e-3))
    opt=torch.optim.AdamW(groups,weight_decay=.02,betas=(.9,.999),eps=1e-8)
    coverage=optimizer_coverage(model,opt,stage)
    return opt,[dict(name=g['name'],lr=g['lr'],parameters=sum(p.numel() for p in g['params'])) for g in opt.param_groups],coverage

def optimizer_coverage(model,opt,stage):
    ids=[id(p) for g in opt.param_groups for p in g['params']]
    if len(ids)!=len(set(ids)) or set(ids)!={id(p) for p in model.parameters() if p.requires_grad}:raise ValueError('optimizer PCGR complete unique coverage')
    if any(g['weight_decay']!=.02 or g['betas']!=(.9,.999) or g['eps']!=1e-8 for g in opt.param_groups):raise ValueError('optimizer numeric contract')
    return dict(stage=stage,trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),optimizer_tensors=len(ids))

def gradient_coverage(model,stage,has3d):
    actual={n:p for n,p in model.named_parameters() if p.requires_grad and p.grad is not None}
    if any(not torch.isfinite(p.grad).all() for p in actual.values()):raise FloatingPointError('nonfinite parameter gradient')
    for name in ('base.A2','base.fp_encoder','base.fusion','base.head'):
        if not any(n.startswith(name+'.') for n in actual):raise ValueError('gradient disconnect '+name)
    if has3d and hasattr(model,'pcgr'):
        for name in ('pcgr.context','pcgr.g','pcgr.s','pcgr.pg','pcgr.ps','pcgr.norm','pcgr.output'):
            if not any(n.startswith(name+'.') for n in actual):raise ValueError('PCGR gradient disconnect '+name)
        for active,name in ((model.arm in G_ARMS,'pcgr.gaussian'),(model.arm in G_ARMS,'pcgr.density'),(model.arm in G_ARMS,'pcgr.occupancy'),(model.arm in S_ARMS,'pcgr.distance')):
            if active and not any(n.startswith(name+'.') for n in actual):raise ValueError('geometry gradient disconnect '+name)
    if stage=='joint':
        for name in source.NATIVE:
            if name in ('encoder3d','norm3') and not has3d:continue
            if not any(n.startswith('base.'+name+'.') for n in actual):raise ValueError('native gradient disconnect '+name)
    return dict(parameter_tensors_with_gradient=len(actual),parameter_elements_with_gradient=sum(p.numel() for p in actual.values()),
        missing=[n for n,p in model.named_parameters() if p.requires_grad and n not in actual])
