"""Two fixed transfer factors; BASE architecture/math remain source-native."""
import torch
from src.modules import ua3d_base_stabilize_r1 as old
PLAN='UA3D-E3-ANCHOR-20261106-01';REVISION='r1';FT_SCHEMA='ua3d-e3-anchor-best-r1';ARMS=('A_SP','B_FPLOCK','AB');GROUPS=('S42_A','S142','S242');TASKS=old.TASKS;NATIVE=old.NATIVE
FACTORS=dict(A_SP=dict(sp=True,fp_lock=False),B_FPLOCK=dict(sp=False,fp_lock=True),AB=dict(sp=True,fp_lock=True));SP_LAMBDA=.001

def is_native(name):return name.startswith(tuple(n+'.' for n in NATIVE))
def initialize(pack,head,task,fold):return old.initialize_ft(pack,head,task,fold)
def optimizer(model,stage,fp_lock):
    opt,groups=old.optimizer_ft(model,stage)
    if fp_lock:
        for p in model.fp_encoder.parameters():p.requires_grad_(False)
        excluded={id(p) for p in model.fp_encoder.parameters()}
        for g in opt.param_groups:g['params']=[p for p in g['params'] if id(p) not in excluded]
        for actual,meta in zip(opt.param_groups,groups):meta['parameters']=sum(p.numel() for p in actual['params'])
    optimizer_coverage(model,opt,stage,fp_lock);return opt,groups

def optimizer_coverage(model,opt,stage,fp_lock):
    ids=[id(p) for g in opt.param_groups for p in g['params']]
    if len(ids)!=len(set(ids)) or set(ids)!={id(p) for p in model.parameters() if p.requires_grad}:raise ValueError('optimizer complete unique coverage')
    for name,p in model.named_parameters():
        expected=name!='encoder3d.mask_token' and (stage=='joint' or not is_native(name)) and not (fp_lock and name.startswith('fp_encoder.'))
        if p.requires_grad!=expected:raise ValueError('stage/FP freeze mismatch '+name)
    if any(g['weight_decay']!=.02 for g in opt.param_groups):raise ValueError('AdamW weight decay changed')
    return dict(stage=stage,trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),optimizer_parameters=len(ids),fp_lock=fp_lock)

class NativeAnchor:
    """Not a Module: targets never enter state_dict, optimizer or inference."""
    def __init__(self,model,pt_state):
        params=dict(model.named_parameters());self.names=tuple(n for n in params if is_native(n) and n!='encoder3d.mask_token');self.targets={};self.source=pt_state;self.versions={}
        for name in self.names:
            p=params[name];value=pt_state[name]
            if p.dtype!=torch.float32 or value.dtype!=torch.float32 or p.shape!=value.shape:raise ValueError('SP source FP32 shape/dtype')
            target=value.detach().to(device=p.device,dtype=torch.float32).clone()
            if target.requires_grad or target.data_ptr()==p.data_ptr() or not torch.equal(p.detach(),target):raise ValueError('SP initial source/storage mismatch')
            self.targets[name]=target;self.versions[name]=target._version
        if not self.names:raise ValueError('empty native anchor')
        with torch.no_grad():
            if float(self.squared_sum(model))!=0.:raise ValueError('SP initial distance must be exactly0')
    def squared_sum(self,model):
        params=dict(model.named_parameters());first=params[self.names[0]];total=torch.zeros((),device=first.device,dtype=torch.float32)
        with torch.autocast(first.device.type,enabled=False):
            for name in self.names:total=total+(params[name].float()-self.targets[name]).square().sum()
        return total
    def unchanged(self,model,direct=False):
        params=dict(model.named_parameters())
        for name,target in self.targets.items():
            if target.requires_grad or target.grad is not None or target._version!=self.versions[name] or target.data_ptr()==params[name].data_ptr():raise ValueError('SP target mutated/gradient/storage')
            if direct and not torch.equal(target.cpu(),self.source[name]):raise ValueError('SP target differs from original PT')
        return True

def objective(model,batch,anchor,stage):
    base,parts=model.training_loss(batch)
    if anchor is not None and stage=='joint':
        raw=anchor.squared_sum(model);weighted=(SP_LAMBDA/2)*raw;loss=base+weighted
    else:
        raw=base.detach().new_zeros(());weighted=raw;loss=base
    return loss,parts,dict(base=base.detach(),sp_raw=raw.detach(),sp_coefficient=SP_LAMBDA/2 if anchor is not None and stage=='joint' else 0.,sp_weighted=weighted.detach())

def gradient_coverage(model,stage,fp_lock,has3d):
    params=dict(model.named_parameters());missing=[n for n,p in params.items() if p.requires_grad and p.grad is None]
    if fp_lock and any(p.requires_grad or p.grad is not None for p in model.fp_encoder.parameters()):raise ValueError('FP parameter grad while locked')
    if stage=='joint':
        for prefix in NATIVE:
            if prefix in ('encoder3d','norm3') and not has3d:continue
            if not any(p.grad is not None for n,p in params.items() if n.startswith(prefix+'.') and p.requires_grad):raise ValueError('native gradient disconnect '+prefix)
    return dict(trainable_parameters=sum(p.requires_grad for p in params.values()),with_grad=sum(p.requires_grad and p.grad is not None for p in params.values()),missing=missing,FP_grad_none=all(p.grad is None for p in model.fp_encoder.parameters()))
