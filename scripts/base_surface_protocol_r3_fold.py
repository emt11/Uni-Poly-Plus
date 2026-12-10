"""One task-fold run with canonical atom surface pooling or a modified regression objective."""
from functools import partial
import json
import math
import os
import sys
import time

import numpy as np
import torch
from torch import nn

from scripts.base_surface_protocol_r3_contract import CACHE, CFG, DOWN, GPUS, LEGACY, MUTABLE, OUT, SPLITS, fold_key, read, recipe, sha, unit_dir, write
from scripts.base_surface_protocol_r3_cache import FIELDS, surface_rows, tokens
from scripts.base_optimization_r1_fold import MatchedBase, load_parent, optimizer_ft, pack_read, scheduler_for
from scripts.periodic_opt_device import PHYSICAL, UUID, initialize
from src.dataset.ua3d_base_scratch3_r1 import Data
from src.dataset.ua3m_paperfuse import ModalBatch, collate
from src.modules import ua3d_base_opt_r6 as base
from src.modules.ua3m_paperfuse import entropy
from src.training.glt_dual_runtime import require_tmux, save_checkpoint
from src.training.seed_policy import initialization_rng
from src.training.ua2d_a020_fp_fusion import scaler_validate, transform
from src.training.ua2d_p10k_nofp_align import metrics
from src.training.ua3m_paperfuse import save_predictions, seed_all

PREFIX = MUTABLE + ('surface.',)


class Pool(nn.Module):
    def __init__(self):
        super().__init__()
        width = CFG['surface']['encoder_width']
        self.elements = nn.Embedding(119,16,padding_idx=0)
        self.encoder = nn.Sequential(nn.Linear(len(FIELDS)+10+16,width),nn.GELU(),nn.Linear(width,width))
        self.value = nn.Linear(width,256)

    def forward(self, batch):
        values,elements,valid,_ = batch.surface
        encoded = self.encoder(torch.cat((values,self.elements(elements)),dim=-1))
        count = valid.sum(-1,keepdim=True)
        projected = self.value(encoded)
        pooled = (projected*valid[...,None]).sum(1)/count.clamp_min(1)
        return pooled,count[:,0]>0


class SurfaceGate(nn.Module):
    def __init__(self, parent):
        super().__init__()
        self.task_number,self.task_type = parent.task_number,parent.task_type
        self.gate = parent.gate
        self.surface_input = nn.Linear(256,512,bias=False)
        nn.init.zeros_(self.surface_input.weight)
        old = self.gate[-1]
        expanded = nn.Linear(512,4)
        with torch.no_grad():
            expanded.weight[:3].copy_(old.weight)
            expanded.bias[:3].copy_(old.bias)
            expanded.weight[3].zero_()
            expanded.bias[3].fill_(CFG['surface']['initial_gate_bias'])
        self.gate[-1] = expanded

    def forward(self,z,available):
        count = len(z[0])
        number = torch.zeros(count,device=z[0].device,dtype=torch.long)
        task = self.task_number(number)+self.task_type(torch.ones_like(number))
        h = self.gate[0](torch.cat((*z[:3],task),dim=-1))+self.surface_input(z[3])
        weights = self.gate[2](self.gate[1](h)).masked_fill(~available,-torch.inf).softmax(-1)
        return (torch.stack(z,dim=1)*weights[:,:,None]).sum(1),weights


class JointModel(MatchedBase):
    def __init__(self,cfg):
        super().__init__(cfg['fit'])
        self.scaler = load_parent(self,cfg)
        self.objective = cfg['objective']
        self.surface_enabled = cfg['surface'] is not None
        if self.surface_enabled:
            # Fresh surface parameters are identical across matched task/fold/seed arms.
            with initialization_rng(cfg['seed']):
                self.surface = Pool()
                self.fusion = SurfaceGate(self.fusion)

    def predict(self,batch):
        if not self.surface_enabled:
            return super().predict(batch)
        z,_,_ = self.encode_modalities(batch)
        extra,valid = self.surface(batch)
        available = torch.cat((batch.availability,valid[:,None]),dim=-1)
        f,weights = self.fuse([*z,extra],available)
        if not torch.isfinite(weights).all() or not torch.isfinite(f).all():
            raise FloatingPointError('nonfinite surface gate')
        return self.head(f).view(-1),weights,z

    def training_loss(self,batch):
        if not self.surface_enabled and self.ft['align']!=0:
            return super().training_loss(batch)
        pred,weights,z = self.predict(batch)
        square = (pred-batch.y.view(-1)).square()
        mse = square.mean()
        if self.ft['align']==self.ft['entropy']==0:
            return mse,{}
        sums,counts = base.alignment_terms(self.contrastive_features(z),batch.availability,batch.identity)
        align = sum(v/counts[k].clamp_min(1) for k,v in sums.items())
        return mse+self.ft['align']*align-self.ft['entropy']*entropy(weights), {}


class JointData(Data):
    def __init__(self,cfg,formal,scaler,objective_params):
        super().__init__(cfg['task'],cfg['fold'],formal,DOWN,SPLITS,CACHE)
        self.cfg = cfg
        self.objective_params = objective_params
        self.surfaces = {}
        self.norm = cfg['fold_statistics']
        if self.norm is not None:
            self.norm = [np.asarray(self.norm[k],dtype=np.float32) for k in ('mean','scale')]
        self.scaler = scaler
        self.targets = transform(self.raw_targets,self.scaler)

    def __getitem__(self,index):
        sample = super().__getitem__(index)
        arm = self.cfg['surface']
        if arm:
            row = self.indices[index]
            entry = surface_rows()[self.task][row]
            if (entry['row'],entry['key'],entry['smiles'],entry['available'],entry['atom_count']) != (
                    row,self.keys[index],sample['identity'],sample['available'],len(sample['two_d'].mips_x)):
                raise ValueError('surface/Base row, key, geometry or canonical atom mismatch')
            sid = entry['sid']
            if sid is not None and sid not in self.surfaces:
                value,z,valid,_,_ = tokens(sid,arm!='S1')
                norm = (value-self.norm[0])/self.norm[1]
                self.surfaces[sid] = tuple(map(torch.from_numpy,(norm,z,valid)))
            sample['surface'] = self.surfaces[sid] if sid is not None else None
        return sample


class Batch(ModalBatch):
    def to(self,device,non_blocking=False):
        batch = super().to(device,non_blocking)
        if hasattr(self,'surface'):
            batch.surface = tuple(v.to(device) for v in self.surface)
        return batch


def collate_joint(samples, arm):
    batch = collate(samples)
    batch.__class__ = Batch
    if arm:
        counts = [len(p['two_d'].mips_x) for p in samples]
        shape = (len(counts),max(counts))
        value = torch.zeros((*shape,len(FIELDS)+10))
        z = torch.zeros(shape,dtype=torch.long)
        valid = torch.zeros(shape,dtype=torch.bool)
        atom = torch.arange(shape[1])[None,:]<torch.tensor(counts)[:,None]
        for i,(p,n) in enumerate(zip(samples,counts,strict=True)):
            if p['surface'] is not None:
                value[i,:n],z[i,:n],valid[i,:n] = p['surface']
        batch.surface = value,z,valid,atom
    return batch


def loader(ds,indices,seed=None):
    return torch.utils.data.DataLoader(torch.utils.data.Subset(ds,indices),batch_size=24,
        shuffle=seed is not None,num_workers=0,collate_fn=partial(collate_joint,arm=ds.cfg['surface']),
        generator=torch.Generator().manual_seed(seed) if seed is not None else None)


def optimizer_for(model,stage,cfg):
    fit = cfg['fit']
    if stage=='head' and cfg['protocol'] in ('P1','P3'):
        model.stage = stage
        for key,value in model.named_parameters():
            value.requires_grad_(key.startswith('head.'))
        parameters = list(model.head.parameters())
        opt = torch.optim.AdamW(parameters,lr=fit['head_lr'],weight_decay=fit['weight_decay'])
        return opt,[dict(name='regression_head',lr=fit['head_lr'],parameters=sum(v.numel() for v in parameters))]
    return optimizer_ft(model,stage,fit,extra_shared=('surface.',) if cfg['surface'] else ())


def evaluate(model, ds, iterator, state, kind, device='cuda:0'):
    model.eval()
    y,p = [],[]
    with torch.no_grad():
        for b in iterator:
            pred,_,_ = model.predict(b.to(device))
            y.append(b.y.view(-1).numpy())
            p.append(pred.cpu().numpy())
            state[kind+'_rows'] += len(pred)
    target = transform(np.concatenate(y),ds.scaler,True)
    prediction = transform(np.concatenate(p),ds.scaler,True)
    if ds.cfg['objective']=='identity':
        target = ds.raw_targets[ds.validation]
    return target,prediction,metrics(target,prediction)


def train(cfg,model,ds,dest,state):
    fit = cfg['fit']
    train_loader,val = loader(ds,ds.train,cfg['seed']),loader(ds,ds.validation)
    seed_all(cfg['seed'])
    best = math.inf
    with (dest/'history.jsonl').open('x',buffering=1) as journal:
        for stage,epochs in (('head',fit['head_epochs']),('joint',fit['epochs']-fit['head_epochs'])):
            opt,groups = optimizer_for(model,stage,cfg)
            scheduler = scheduler_for(stage,opt,fit)
            for stage_index in range(epochs):
                rates = [g['lr'] for g in opt.param_groups]
                model.train()
                losses = []
                for b in train_loader:
                    state['attempted_updates'] += 1
                    state['train_rows'] += len(b.y)
                    opt.zero_grad(set_to_none=True)
                    loss,_ = model.training_loss(b.to('cuda:0'))
                    if not torch.isfinite(loss):
                        raise FloatingPointError('nonfinite training loss')
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),fit['gradient_clip'],error_if_nonfinite=True)
                    opt.step()
                    state['completed_updates'] += 1
                    losses.append(float(loss.detach()))
                if cfg['protocol']=='P3' and stage=='joint':
                    scheduler.step(stage_index)
                else:
                    scheduler.step()
                y,p,score = evaluate(model,ds,val,state,'validation')
                state['epochs'] += 1
                epoch = state['epochs']
                if not all(math.isfinite(v) for v in score.values()):
                    raise FloatingPointError('nonfinite validation metric')
                if score['rmse']<best:
                    best = score['rmse']
                    entry = dict(schema='ua3d-base-surface-protocol-best-r3', estimator='BEST',config=cfg,
                                 epoch=epoch, stage=stage, scaler=ds.scaler, objective_params=ds.objective_params,
                                 validation=score)
                    save_checkpoint(dest/'best.pt',{**entry,'mutable_state':{
                        k:v for k,v in model.state_dict().items() if k.startswith(PREFIX)}})
                    write(dest/'best.json',entry)
                    save_predictions(dest/'validation_best.npz',ds,y,p,epoch=epoch)
                journal.write(json.dumps(dict(epoch=epoch,stage=stage,groups=groups,lr=rates,loss=float(np.mean(losses)),
                                              validation=score),allow_nan=False)+'\n')
                write(dest/'consumption.json',state)


def run(phase,name,task,fold):
    require_tmux()
    if PHYSICAL not in GPUS:
        raise ValueError('physical GPU outside contract')
    registry = read(OUT/'registry.json')
    if phase=='smoke':
        return smoke(registry)
    cfg = recipe(name,task,fold,registry)
    dest = unit_dir(phase,name,task,fold)
    dest.mkdir(parents=True)
    write(dest/'config.json',cfg)
    state = dict(status='RUNNING',start_time=time.time(), pid=os.getpid(),physical_gpu=PHYSICAL, gpu_uuid=UUID,
                 epochs=0,attempted_updates=0,completed_updates=0,train_rows=0,validation_rows=0,test_rows=0,train_eval_rows=0)
    write(dest/'consumption.json',state)
    ds = None
    try:
        state['device'] = initialize()
        seed_all(cfg['seed'])
        model = JointModel(cfg)
        if phase=='fit':
            if (OUT/'frozen.json').exists():
                raise ValueError('FT after formal freeze')
            ds = JointData(cfg,False,target_scaler(cfg),{})
            scaler_validate(ds.raw_targets,ds.train,cfg['parent']['scaler'])
            train(cfg,model.to('cuda:0'),ds,dest,state)
        else:
            frozen = read(OUT/'frozen.json')
            unit = frozen['units'][name][fold_key(task,fold)]
            if frozen['time']>=state['start_time'] or sha(unit['best'])!=unit['sha256']:
                raise ValueError('frozen BEST mismatch')
            pack = pack_read(unit['best'])
            if pack['config']!=cfg or pack['epoch']!=unit['epoch'] or pack['scaler']!=target_scaler(cfg):
                raise ValueError('frozen configuration mismatch')
            tensors = model.state_dict()
            if set(pack['mutable_state'])!={k for k in tensors if k.startswith(PREFIX)}:
                raise ValueError('checkpoint tensor coverage')
            tensors.update(pack['mutable_state'])
            base.strict_module_state(model,tensors)
            ds = JointData(cfg,True,pack['scaler'],pack['objective_params'])
            if (ds.indices,ds.keys.tolist(),ds.smiles)!=(unit['indices'],unit['keys'],unit['smiles']):
                raise ValueError('frozen TEST sample identity mismatch')
            y,p,score = evaluate(model.to('cuda:0'),ds,loader(ds,ds.validation),state,'test')
            save_predictions(dest/'predictions.npz',ds,y,p,smiles=np.asarray(ds.smiles),
                epoch=unit['epoch'],best_sha256=unit['sha256'])
            write(dest/'metrics.json',score)
        state['status'] = 'COMPLETE'
    except BaseException:
        state['status'] = 'FAILED'
        raise
    finally:
        if ds is not None:
            ds.close()
        state.update(end_time=time.time(),peak_cuda_bytes=torch.cuda.max_memory_allocated())
        write(dest/'consumption.json',state)


def target_scaler(cfg):
    if cfg['objective']=='identity':
        return dict(mean=[0.],scale=[1.],fit='identity',transform='identity')
    return cfg['parent']['scaler']


def smoke(registry):
    initialize()
    for name,task in [('S4-seed42','egb'),('S5-seed42','egb'),('P1-seed42','ei'),
                      ('P2-seed42','eps'),('P3-seed42','egc'),('P3-seed42','xc')]:
        cfg = recipe(name,task,0,registry)
        ds = JointData(cfg,False,target_scaler(cfg),{})
        try:
            model = JointModel(cfg).to('cuda:0')
            chosen = ds.train[:4]
            if task=='egb':
                chosen += [i for i in ds.train if not surface_rows()[task][ds.indices[i]]['available']][:1]
                assert len(chosen)==5
            b = next(iter(loader(ds,chosen))).to('cuda:0')
            for stage in ('head','joint'):
                opt,groups = optimizer_for(model,stage,cfg)
                model.zero_grad(set_to_none=True)
                model.train()
                p,w,_ = model.predict(b)
                if cfg['surface'] and not (w[~b.availability[:,1],3]==0).all():
                    raise ValueError('missing surface gate')
                loss,_ = model.training_loss(b)
                loss.backward()
                grads = [v.grad for v in model.parameters() if v.grad is not None]
                if not torch.isfinite(p).all() or not grads or not all(torch.isfinite(v).all() for v in grads):
                    raise ValueError('invalid smoke gradients')
                if stage=='head' and cfg['protocol'] in ('P1','P3') and any(
                        not n.startswith('head.') for n,v in model.named_parameters() if v.requires_grad):
                    raise ValueError('invalid strict head trainability')
                print(name,task,stage,'PASS',groups,flush=True)
        finally:
            ds.close()


if __name__=='__main__':
    phase,name,task,fold = sys.argv[1:]
    run(phase,name,task,int(fold))
