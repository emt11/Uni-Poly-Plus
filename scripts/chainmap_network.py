"""Train the fresh, single-device ADD256 parent and the ordered-chain encoder.

An invocation receives exactly one UUID.  The legacy four-device CLI is never
called. Pair the same P and O for every downstream feature intervention.
"""
import argparse
import hashlib
import multiprocessing as mp
import os
from pathlib import Path
import random
import struct
import time
import traceback

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from scripts.chainmap_common import (CACHE, DOWN, FT, GPU, OUT, PLAN, PT, ROOT, SEEDS,
    SPLIT, TASKS, TUNES, append, iso, protected, read_json, require, sha256, write)
from scripts.opt_pt_replicas import ReplicatedPT
from src.modules import add_response_pt as a
from src.modules import ua3d_base_scratch3_r1 as base
from src.training.ua2d_p10k_nofp_align import pt_learning_rate

PT_ROOT=OUT/'pretrain'
PACK=struct.Struct('<168q').pack


def device():
    protected()
    uuid=os.environ['CUDA_VISIBLE_DEVICES']
    require(uuid in GPU.values() and not torch.cuda.is_initialized(), 'unregistered visibility')
    root=ROOT/'results/.gpu-slots'/uuid.lower()
    card,slot=[Path(os.readlink('/proc/self/fd/'+fd)) for fd in os.environ['CHAINMAP_FDS'].split(',')]
    category='pt' if os.environ['CHAINMAP_STAGE']=='pt' else 'downstream'
    require(card==root/'card' and slot.parent==root and slot.name.startswith(category+'-'),'physical lease missing')
    require(not os.environ.get('UNI_POLY_SEED_POLICY') and os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8',
            'unexpected numerical policy')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    require(torch.cuda.device_count()==1,'expected one visible device')
    props=torch.cuda.get_device_properties(0)
    require('GPU-'+str(props.uuid).removeprefix('GPU-')==uuid,'physical GPU identity')
    policy=dict(uuid=uuid,physical_gpu=next(k for k,v in GPU.items() if v==uuid),device=props.name,
                pytorch=str(torch.__version__),cuda=torch.version.cuda,
                deterministic=torch.are_deterministic_algorithms_enabled(),threads=torch.get_num_threads(),
                pyhash=os.environ.get('PYTHONHASHSEED'),host_pid_namespace=os.readlink('/proc/self/ns/pid'))
    torch.cuda.synchronize()
    write(OUT/'contexts'/(os.environ['CHAINMAP_JOB']+'.json'),dict(utc=iso(),pid=os.getpid(),
          policy=policy,slot=slot.name))
    return policy


def checked(path, value):
    require(path.is_file() and not path.is_symlink() and sha256(path)==value, f'changed input {path}')
    return path


def save_pack(path, data):
    temp=path.with_name(path.name+'.partial')
    with temp.open('xb') as fh:
        torch.save(data,fh)
    check=torch.load(temp,weights_only=True,map_location='cpu',mmap=True)
    require(check.keys()==data.keys() and not path.exists(),'saved package identity')
    temp.rename(path)
    return sha256(path)


def bind_input(method):
    prep=read_json(OUT/'prepare.json')
    if method=='P':
        manifest=read_json(checked(PT/'chainmap.json',prep['pt']))
        for name,h in manifest['sha256'].items():
            if name!='templates.lmdb/data.mdb':
                checked(PT/name,h)
        stamp=(PT/'templates.lmdb/data.mdb').stat()
        require(stamp.st_mtime_ns < (PT/'chainmap.json').stat().st_mtime_ns,'PT cache changed since sealing')
        return prep['pt']
    checked(CACHE/'rows.json',prep['rows'])
    checked(OUT/'inputs.json',prep['inputs'])
    checked(FT/'metadata.json',prep['down'])
    return prep['down']


def train_add(folder,seed,policy,state):
    from scripts.opt_io_guard import PretrainingIO
    from src.dataset import ua3d_base_scratch3_r1 as data
    seeds=a.seed_fields(seed)
    cache=bind_input('P')
    model,fusion=a.fresh_model(seed)
    loader_workers=int(os.environ['CHAINMAP_CPUS'])-1
    require(1<=loader_workers<=8,'PT data parallelism')
    initial={k:a.tensor_digest(v) for k,v in model.state_dict().items()}
    write(folder/'config.json',dict(plan=PLAN,seed=seed,fields=seeds,schema=a.SCHEMA,arm=a.ARM,policy=policy,
        initialization=initial,cache=cache,precision='BF16/FP32',replicas=4,serial=True,workers=loader_workers,
        prefetch=1,steps=a.UPDATES,accumulate=6,micro=168,pt=base.PT,order='global ascending micros'))
    replicas=ReplicatedPT(model,serial=True)
    require(all(d.index==0 for d in replicas.devices),'nonlocal replica')
    prepared=mp.get_context('spawn').Value('q',0)
    random.seed(seeds['runtime'])
    np.random.seed(seeds['runtime'])
    torch.manual_seed(seeds['runtime'])
    opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=0.,betas=(.9,.999),eps=1e-8)
    dataset=a.SeededADD256Stream(PT,prepared,seed)
    loader=torch.utils.data.DataLoader(dataset,batch_size=None,num_workers=loader_workers,prefetch_factor=1,
        multiprocessing_context='spawn',worker_init_fn=data.pt_initializer,collate_fn=data.pt_collate,
        pin_memory=True,generator=torch.Generator().manual_seed(seeds['loader']))
    it=iter(loader)
    io=PretrainingIO(folder)
    order=hashlib.sha256()
    try:
        for update in range(a.UPDATES):
            step=update+1
            state['attempted']=step
            write(folder/'consumption.json',state,replace=True)
            model.completed_updates=update
            weights=model.weights()
            totals={k:torch.zeros(()) for k in weights}
            micros=[]
            for j in range(a.ACCUMULATION):
                idx=a.ACCUMULATION*update+j
                io.wait_for_read(idx,prepared)
                packet=next(it)
                trace=packet.trace
                require(trace['micro_index']==idx and trace['start_position']==idx*168 and
                        len(trace['logical_slots'])==len(trace['source_rows'])==168,'PT stream order')
                order.update(PACK(*trace['logical_slots']))
                order.update(PACK(*trace['source_rows']))
                state['rows']+=168
                counts=model.target_counts(data.raw.pt_batch(packet.data,packet.labels),packet.labels)
                require(set(counts)==set(totals),'PT target keys')
                for k,v in counts.items():
                    totals[k]+=v
                micros.append((packet.data,packet.labels))
            totals={k:v.to('cuda:0',non_blocking=True) for k,v in totals.items()}
            lr=pt_learning_rate(update)
            for group in opt.param_groups:
                group['lr']=lr
            opt.zero_grad(set_to_none=True)
            losses,_,_=replicas.backward(micros,update,weights,totals)
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            model.completed_updates=step
            state.update(completed=step,prepared=prepared.value,time=time.time(),
                         gpu_peak=torch.cuda.max_memory_allocated(),stream=model.stream_state())
            append(folder/'history.jsonl',dict(step=step,loss=sum(losses),lr=lr,grad=float(norm),
                                               order_sha256=order.hexdigest(),time=state['time']))
            if step==1 or step%100==0:
                print(iso(),step,round(sum(losses),6),state['gpu_peak'],flush=True)
            write(folder/'consumption.json',state,replace=True)
        require(state['rows']==prepared.value==10_080_000 and model.counters==[60_000]*3,'PT terminal work')
    finally:
        del it
        replicas.close()
    pack=dict(plan=PLAN,schema=a.SCHEMA,arm=a.ARM,seed=seed,step=a.UPDATES,seed_fields=seeds,
              state_dict=base.clone_tree(model.state_dict()),ft_fusion_state=base.clone_tree(fusion),
              stream=model.stream_state(),input_sha256=cache,order_sha256=order.hexdigest())
    a.validate_ft_state(pack)
    sha=save_pack(folder/'step10000.pt',pack)
    return dict(sha256=sha,cache=cache,order=order.hexdigest(),steps=10000,seed=seed)


def order_pt(folder,seed,policy,state):
    from scripts.response_gp import encoder
    import torch.nn.functional as F
    source=read_json(CACHE/'order/manifest.json')
    path=checked(CACHE/'order/pt.npz',source['sha256'])
    with np.load(path,allow_pickle=False) as data:
        x=torch.as_tensor(np.concatenate((data['x'],data['O']),1),device='cuda')*32
        y,valid=[torch.as_tensor(data[k],device='cuda') for k in ('y','valid')]
    require(x.shape==(32768,3072) and y.shape==valid.shape==(32768,112) and
            x.dtype==y.dtype==torch.float32 and valid.dtype==torch.bool,'O PT schema')
    torch.manual_seed(seed)
    net=encoder().cuda()
    rec,geo=torch.nn.Linear(256,3072).cuda(),torch.nn.Linear(256,112).cuda()
    modules=torch.nn.ModuleList([net,rec,geo])
    opt=torch.optim.AdamW(modules.parameters(),lr=.001,weight_decay=.01,foreach=False)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=3071,eta_min=1.e-5)
    rng=torch.Generator(device='cuda').manual_seed(seed)
    write(folder/'config.json',dict(plan=PLAN,seed=seed,arm='O',input=source['sha256'],epochs=24,
          batch=256,mask=.15,auxiliary=.25,policy=policy))
    for epoch in range(24):
        losses=[]
        for batch in torch.randperm(len(x),device='cuda',generator=rng).split(256):
            state['attempted']+=1
            state['rows']+=len(batch)
            write(folder/'consumption.json',state,replace=True)
            opt.zero_grad(set_to_none=True)
            original=x[batch]
            z=net(original*(torch.rand(original.shape,device='cuda',generator=rng)>=.15))
            mask=valid[batch]
            loss=F.mse_loss(rec(z),original)+.25*((geo(z)-y[batch]).square()*mask).sum()/mask.sum()
            require(torch.isfinite(loss),'nonfinite O loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(modules.parameters(),float('inf'),error_if_nonfinite=True)
            opt.step()
            state['completed']+=1
            if state['completed']<3072:
                sched.step()
            losses.append(loss.detach())
        state.update(epochs=epoch+1,time=time.time(),gpu_peak=torch.cuda.max_memory_allocated())
        append(folder/'history.jsonl',dict(epoch=epoch+1,loss=torch.stack(losses).mean().item(),time=time.time()))
        write(folder/'consumption.json',state,replace=True)
    require(state['completed']==3072 and state['rows']==786432,'O terminal work')
    sha=save_pack(folder/'deploy.pt',dict(plan=PLAN,arm='O',seed=seed,input=source['sha256'],
                    step=3072,state=base.clone_tree(net.state_dict())))
    return dict(sha256=sha,steps=3072,seed=seed,cache=source['sha256'])


def parent_config(seed,ft,task,fold):
    from scripts.add_response_common import FT as recipe
    require(task in TASKS and fold in range(5) and ft in TUNES and seed in SEEDS,'parent ID')
    return dict(plan=PLAN,arm='A50',source=f'P{seed}',pt_seed=seed,seed=ft,head_seed=20261025+
                100*TASKS.index(task)+fold,task=task,fold=fold,ft=dict(recipe),balanced=False,
                features=False,head_epochs=10,epochs=70,batch=24,workers=0,selection='strict minimum validation RMSE')


def scaler_from(ds):
    scale=StandardScaler().fit(ds.raw_targets[ds.train].reshape(-1,1))
    return dict(mean=scale.mean_.tolist(),scale=scale.scale_.tolist(),fit='train',transform='standard')


def fit_parent(folder,seed,ft,task,fold,policy):
    from scripts.add_response_fold import training
    from src.dataset.ua3d_base_scratch3_r1 import Data
    from src.modules.add_response import AddResponse
    source=PT_ROOT/'P'/str(seed)
    endpoint=read_json(source/'sealed.json')
    path=checked(source/'step10000.pt',endpoint['sha256'])
    pt=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    require(pt['plan']==PLAN and pt['input_sha256']==bind_input('P') and pt['seed']==seed and
            pt['stream']['counters']==[60000]*3,'unverified ADD256 endpoint')
    down=bind_input('down')
    cfg=parent_config(seed,ft,task,fold)
    data=Data(task,fold,False,DOWN,SPLIT,FT)
    try:
        split=read_json(OUT/'inputs.json')['splits'][f'{task}/{fold}']
        require(set(data.indices[i] for i in data.train)==set(split['train']) and
                set(data.indices[i] for i in data.validation)==set(split['validation']) and
                not set(data.indices).intersection(split['test']),'P fold separation')
        scaler=folder/'scaler.json'
        write(scaler,scaler_from(data))
        cfg.update(scaler=str(scaler),pt_sha=endpoint['sha256'],cache=down,device=policy)
        write(folder/'config.json',cfg)
        model=AddResponse(cfg,pt,base.new_head(task,fold)).cuda()
        state=dict(plan=PLAN,seed=seed,ft=ft,task=task,fold=fold,started=time.time(),pid=os.getpid(),
                   epochs=0,attempted=0,completed=0,train_rows=0,validation_rows=0,test_rows=0)
        write(folder/'consumption.json',state)
        try:
            training(folder,model,data,cfg,state)
            require(state['epochs']==70 and state['test_rows']==0,'P terminal work')
            state['status']='COMPLETE'
        except BaseException:
            state.update(status='FAILED',error=traceback.format_exc())
            raise
        finally:
            state.update(ended=time.time(),peak=torch.cuda.max_memory_allocated())
            write(folder/'consumption.json',state,replace=True)
    finally:
        data.close()
    best=read_json(folder/'best.json')
    require(best['estimator']=='BEST' and best['config']==cfg,'P selected checkpoint')
    return dict(config=cfg,sha256=sha256(folder/'best.pt'),epoch=best['epoch'],scaler=best['scaler'],
                validation=best['validation'],train=split['train'],test=split['test'])


def run(kind,seed,ft=None,task=None,fold=None):
    policy=device()
    require(seed in SEEDS,'PT seed')
    folder=PT_ROOT/kind/str(seed) if kind!='fit' else OUT/'parent'/f'{seed}-{ft}-{task}-{fold}'
    folder.mkdir(exist_ok=False,parents=True)
    write(folder/'start.json',dict(utc=iso(),plan=PLAN,kind=kind,seed=seed,ft=ft,task=task,fold=fold,
        pid=os.getpid(),policy=policy,code=sha256(ROOT/'scripts/chainmap_network.py')))
    if kind=='fit':
        receipt=fit_parent(folder,seed,ft,task,fold,policy)
    else:
        state=dict(plan=PLAN,seed=seed,started=time.time(),pid=os.getpid(),attempted=0,completed=0,rows=0,status='RUNNING')
        try:
            worker={'P':train_add,'O':order_pt}[kind]
            receipt=worker(folder,seed,policy,state)
            state['status']='COMPLETE'
        except BaseException:
            state.update(status='FAILED',error=traceback.format_exc())
            raise
        finally:
            state['ended']=time.time()
            write(folder/'consumption.json',state,replace=True)
    write(folder/'sealed.json',dict(plan=PLAN,kind=kind,device=policy,completed_at=time.time(),
          work_sha=sha256(folder/'consumption.json'),**receipt))
    print('SEALED',folder,receipt['sha256'],iso(),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('kind',choices=['P','O','fit'])
    parser.add_argument('seed',type=int)
    parser.add_argument('ft',type=int,nargs='?')
    parser.add_argument('task',nargs='?')
    parser.add_argument('fold',type=int,nargs='?')
    run(**vars(parser.parse_args()))
