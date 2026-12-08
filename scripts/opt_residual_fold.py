"""Fit or formally deploy a frozen backbone with one registered residual head."""
from src.training import seed_policy
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from scripts.opt_registry import ITEM,ARMS,OUT,SCHEMA,TASKS,config,dataset
from scripts.opt_residual import Residual,extract,parent_unit,load_backbone
from scripts.periodic_cell_fold import torch_write
from scripts.periodic_opt_device import PHYSICAL, attempt_gpu, initialize as device_init
from scripts.run_ua3d_base_ptmid_r1 import read,write
from src.modules.ua3d_stability import versions
from src.modules.ua3m_paperfuse import strict_module_state
from src.training.ua2d_a020_fp_fusion import scaler_validate,transform
from src.training.ua2d_p10k_nofp_align import metrics
from src.training.ua3d_base_scratch3_r1 import seed_all
from src.training.ua3m_paperfuse import save_predictions


def batches(data,positions):
    for start in range(0,len(positions),24):
        selected=positions[start:start+24]
        yield {k:v[selected] for k,v in data.items()}


@torch.no_grad()
def evaluate(head,data,positions,scaler):
    head.eval()
    y,p=[],[]
    for piece in batches(data,positions):
        y.append(piece['y'].cpu().numpy())
        p.append(head(piece).cpu().numpy())
    truth=transform(np.concatenate(y),scaler,True)
    prediction=transform(np.concatenate(p),scaler,True)
    return truth,prediction,metrics(truth,prediction)


def package(folder,kind,common,model):
    best=kind=='BEST'
    torch_write(folder/('best.pt' if best else 'terminal.pt'),dict(**common,estimator=kind,state_dict=model.state_dict()))
    if best:
        write(folder/'best.json',common)


def fit(folder,cfg,state,unit,ds,backbone,head):
    scaler=unit['scaler']
    scaler_validate(ds.raw_targets,ds.train,scaler)
    ds.targets=transform(ds.raw_targets,scaler)
    if cfg['arm']=='A':
        stamp=dict(config=cfg,schema=SCHEMA,scaler=scaler,epoch=unit['epoch'],stage='frozen_parent',
                   parent_only=True,source_best=unit['best'])
        package(folder,'BEST',stamp,head)
        package(folder,'terminal',stamp,head)
        return
    data=extract(backbone,ds,range(len(ds)),torch.device('cuda:0'))
    head.fit_statistics(data,ds.train)
    write(folder/'statistics_source.json',dict(train_rows=[ds.indices[i] for i in ds.train],task=ds.task,
                fit_rows=len(ds.train),eligible_surface=int(data['mask'][ds.train].sum()) if ITEM=='27' else None))
    if not seed_policy.ordinary():
        seed_all()
    gen=torch.Generator().manual_seed(42)
    # Same sampler and batch staging as the original property loaders, on compact train positions.
    order=torch.utils.data.DataLoader(ds.train,batch_size=24,shuffle=True,num_workers=0,generator=gen)
    opt=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.02)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=70,eta_min=1e-6)
    best=math.inf
    with (folder/'history.jsonl').open('x',buffering=1) as log:
        for epoch in range(1,71):
            head.train()
            for pos in order:
                x={k:v[pos] for k,v in data.items()}
                state['attempted']+=1
                state['train_rows']+=len(pos)
                write(folder/'consumption.json',state)
                opt.zero_grad(set_to_none=True)
                pred=head(x)
                loss=F.mse_loss(pred,x['y'])
                if not torch.isfinite(loss):
                    raise FloatingPointError('frozen A residual training loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(),5.,error_if_nonfinite=True)
                opt.step()
                state['completed']+=1
            sch.step()
            _,_,met=evaluate(head,data,ds.validation,scaler)
            if not math.isfinite(met['rmse']):
                raise FloatingPointError('residual validation')
            state['epochs']=epoch
            state['validation_rows']+=len(ds.validation)
            stamp=dict(config=cfg,schema=SCHEMA,scaler=scaler,epoch=epoch,stage='residual',validation=met)
            if met['rmse']<best:
                best=met['rmse']
                package(folder,'BEST',stamp,head)
            if epoch==70:
                package(folder,'terminal',stamp,head)
            log.write(json.dumps(dict(epoch=epoch,metrics=met,next_lr=sch.get_last_lr()),allow_nan=False)+'\n')
            write(folder/'consumption.json',state)
    if state['completed']!=70*len(order):
        raise ValueError('residual optimizer budget')


def test(folder,cfg,state,unit,ds,backbone,head,frozen,target):
    if frozen['time']>=state['started'] or target['config']!=cfg or target['scaler']!=unit['scaler']:
        raise ValueError('residual TEST freeze or scaler')
    pack=torch.load(target['best'],map_location='cpu',mmap=True,weights_only=False)
    if (pack['config'],pack['schema'],pack['epoch'],pack['scaler'],pack['estimator'])!=(
            cfg,SCHEMA,target['epoch'],target['scaler'],'BEST'):
        raise ValueError('residual checkpoint provenance')
    strict_module_state(head,pack['state_dict'])
    if ds.indices!=target['indices'] or ds.keys.tolist()!=target['keys'] or ds.smiles!=target['smiles']:
        raise ValueError('residual TEST row identity')
    ds.targets=transform(ds.raw_targets,target['scaler'])
    data=extract(backbone,ds,ds.validation,torch.device('cuda:0'))
    truth,p,met=evaluate(head,data,range(len(ds)),target['scaler'])
    meta=dict(smiles=np.asarray(ds.smiles))
    if ITEM=='27':
        meta.update(surface_available=data['mask'].cpu().numpy())
    save_predictions(folder/'predictions.npz',ds,truth,p,**meta)
    write(folder/'metrics.json',met)
    state['test_rows']=len(truth)


def run(phase,arm,task,fold,folder):
    folder.mkdir(parents=True,exist_ok=False)
    state=dict(phase=phase,started=time.time(),attempted=0,completed=0,epochs=0,train_rows=0,validation_rows=0,test_rows=0)
    write(folder/'consumption.json',state)
    ds=None
    try:
        device=device_init()
        write(folder/'runtime.json',dict(policy=device,versions=versions()))
        seed_all()
        frozen=read(OUT/'frozen.json') if phase=='test' else None
        target=frozen['units'][f'{arm}/{task}/{fold}'] if frozen is not None else None
        fit_gpu=attempt_gpu(target['config']) if target is not None else PHYSICAL
        cfg=config(arm,task,fold,physical_gpu=fit_gpu)
        write(folder/'config.json',cfg)
        unit=parent_unit(task,fold)
        ds=dataset(task,fold,phase=='test')
        backbone=load_backbone(unit).to('cuda:0')
        residual=Residual(arm).to('cuda:0')
        if phase=='fit':
            fit(folder,cfg,state,unit,ds,backbone,residual)
        else:
            test(folder,cfg,state,unit,ds,backbone,residual,frozen,target)
        state['complete']=True
    finally:
        if ds is not None:
            ds.close()
        state['ended']=time.time()
        write(folder/'consumption.json',state)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=('fit','test'))
    p.add_argument('arm',choices=ARMS)
    p.add_argument('task',choices=TASKS)
    p.add_argument('fold',type=int,choices=range(5))
    p.add_argument('folder',type=Path)
    a=p.parse_args()
    run(a.phase,a.arm,a.task,a.fold,a.folder)
