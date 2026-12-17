"""Fit or formally evaluate one preregistered PolyConFM-protocol split."""
import argparse
import json
import math
import multiprocessing
import os
from pathlib import Path
import time

import lmdb
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

from scripts.polyconfm_splits import DIRECT, OUT, PARENTS, ROOT, digest, rows, save
from scripts.path_degree_fold import CACHE
from scripts.periodic_cell_fold import torch_write
from src.dataset import ua3m_paperfuse as native
from src.dataset import ua3d_pcgr_recovery_r1 as builder
from src.modules import ua3d_base_opt_r6 as r6
from src.modules.compact_attention import CompactFT
from src.modules.ua3d_stability import configure
from src.training.ua3m_paperfuse import seed_all

EAT = OUT/'eat_inputs'


def build_eat():
    if (EAT/'rows.json').exists():
        return
    EAT.mkdir(exist_ok=False)
    counts=multiprocessing.Array('q',2)
    builder.build_initializer(DIRECT,counts)
    entries=[dict(task='eat',row=r['original_row'],key=r['sample_key'],smiles=r['normalized_smiles'],
                  available=r['geometry_status']=='PASS',cache_key=f"eat:{r['original_row']}") for r in rows('eat')]
    with lmdb.open(str(EAT/'graphs.lmdb'),map_size=2**30,max_readers=128) as env:
        for i in range(0,len(entries),16):
            chunk=builder.build_chunk(entries[i:i+16],'downstream')
            with env.begin(write=True) as tx:
                for entry,payload,_ in chunk:
                    if not tx.put(entry['cache_key'].encode(),payload,overwrite=False):
                        raise ValueError('duplicate Eat cache row')
        if env.stat()['entries']!=len(entries):
            raise ValueError('Eat cache row count')
    save(EAT/'rows.json',entries)


class EatCache(native.InputCache):
    def __init__(self):
        self.mapping={'eat':{r['row']:r for r in json.loads((EAT/'rows.json').read_text())}}
        self.memory={}
        self.env=lmdb.open(str(EAT/'graphs.lmdb'),readonly=True,lock=False)
        if self.env.stat()['entries']!=390 or len(self.mapping['eat'])!=390:
            raise ValueError('Eat cache incomplete')


class Dataset(native.Data):
    def __init__(self, task, ids):
        self.task=task
        self.indices=list(ids)
        records=rows(task)
        self.smiles=[records[i]['normalized_smiles'] for i in ids]
        self.keys=[records[i]['sample_key'] for i in ids]
        self.raw_targets=np.array([records[i]['label'] for i in ids],dtype=np.float64)
        self.targets=self.raw_targets.copy()
        self.cache=EatCache() if task=='eat' else builder.InputCache(CACHE)


def regressor(arm,seed,parent):
    seed_all(seed)
    if arm=='BASE':
        model=r6.BaseOptFuse(False,ft=r6.DEFAULT_FT)
    else:
        model=CompactFT('ADD256')
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        model.head=r6.native.property_head(model.ft['phead'])
    if parent:
        path,expected=PARENTS[arm]
        if digest(ROOT/path)!=expected:
            raise ValueError('PT digest')
        pack=torch.load(ROOT/path,map_location='cpu',weights_only=False,mmap=True)
        if arm=='BASE':
            if (pack.get('arm'),pack.get('pt_seed'),pack.get('step'))!=('A',42,10000):
                raise ValueError('BASE endpoint')
            r6.ft_state(pack,model)
        else:
            if (pack['plan'],pack['arm'],pack['step'],pack['seed'])!=('UA3D-OPT-26-20261124','ADD256',10000,42):
                raise ValueError('ADD256 endpoint')
            state={k:v for k,v in pack['state_dict'].items() if not k.startswith(('atom_head.','line_head.'))}
            state.update({'fusion.'+k:v for k,v in pack['ft_fusion_state'].items()})
            state.update({'head.'+k:v for k,v in model.head.state_dict().items()})
            r6.strict_module_state(model,state)
    return model


def evaluate(model,stream,truth,mean,scale):
    model.eval()
    with torch.no_grad():
        values=np.concatenate([model.predict(b.to('cuda:0'))[0].reshape(-1).cpu().numpy() for b in stream])
    predictions=values.astype(np.float64)*scale+mean
    if not np.isfinite(predictions).all() or len(truth)!=len(predictions) or np.var(truth)==0:
        raise ValueError('invalid prediction, membership or constant labels')
    return predictions,dict(rmse=math.sqrt(mean_squared_error(truth,predictions)),
                            r2=float(r2_score(truth,predictions)))


def fit(unit,parts,folder,identity):
    seed=unit['ft_seed']
    train_n=len(parts['train'])
    ds=Dataset(unit['task'],parts['train']+parts['valid'])
    try:
        scaler=StandardScaler().fit(ds.raw_targets[:train_n,None])
        mean,scale=float(scaler.mean_[0]),float(scaler.scale_[0])
        ds.targets=(ds.raw_targets-mean)/scale
        model=regressor(unit['model'],seed,True).cuda()
        train=native.loader(ds,range(train_n),shuffle=True,seed=seed)
        valid=native.loader(ds,range(train_n,len(ds)))
        seed_all(seed)
        best=math.inf
        epoch=updates=0
        with (folder/'history.jsonl').open('x',buffering=1) as history:
            for stage,count in [('head',10),('joint',60)]:
                opt,_=r6.optimizer_ft(model,stage)
                scheduler=(torch.optim.lr_scheduler.CosineAnnealingLR(opt,10,eta_min=3e-5) if stage=='head'
                           else torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt,10,eta_min=1e-6))
                for _ in range(count):
                    epoch+=1
                    model.train()
                    for batch in train:
                        opt.zero_grad(set_to_none=True)
                        loss,_=model.training_loss(batch.to('cuda:0'))
                        if not bool(torch.isfinite(loss)):
                            raise FloatingPointError('nonfinite training loss')
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
                        opt.step();updates+=1
                    scheduler.step()
                    _,score=evaluate(model,valid,ds.raw_targets[train_n:],mean,scale)
                    if score['rmse']<best:
                        best=score['rmse']
                        torch_write(folder/'best.pt',dict(identity=identity,epoch=epoch,mean=mean,scale=scale,
                                                          state_dict=model.state_dict()))
                    history.write(json.dumps(dict(epoch=epoch,updates=updates,validation=score))+'\n')
        if updates!=70*len(train):
            raise ValueError('incomplete training')
        save(folder/'frozen.json',dict(identity=identity,sha256=digest(folder/'best.pt'),
                                       time=time.time(),epochs=epoch,updates=updates))
    finally:
        ds.close()


def test(unit,parts,folder,identity):
    start=time.time()
    frozen=json.loads((folder/'frozen.json').read_text())
    if frozen['time']>=start or frozen['identity']!=identity or digest(folder/'best.pt')!=frozen['sha256']:
        raise ValueError('freeze integrity')
    pack=torch.load(folder/'best.pt',map_location='cpu',mmap=True,weights_only=True)
    if pack['identity']!=identity:
        raise ValueError('checkpoint identity')
    model=regressor(unit['model'],unit['ft_seed'],False)
    r6.strict_module_state(model,pack['state_dict'])
    model.stage='joint';model.cuda()
    ds=Dataset(unit['task'],parts['test'])
    try:
        pred,score=evaluate(model,native.loader(ds,range(len(ds))),ds.raw_targets,pack['mean'],pack['scale'])
        np.savez_compressed(folder/'predictions.npz',row=ds.indices,smiles=ds.smiles,keys=ds.keys,
                            truth=ds.raw_targets,prediction=pred)
        save(folder/'metrics.json',dict(**score,rows=len(ds),epoch=pack['epoch'],sha256=frozen['sha256'],
                                        started=start,ended=time.time()))
    finally:
        ds.close()


def main():
    import sys
    if sys.argv[1]=='eat':
        build_eat();return
    phase,index,folder=sys.argv[1],int(sys.argv[2]),Path(sys.argv[3])
    configure('DET')
    if torch.cuda.device_count()!=1 or 'GPU-'+str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')!=os.environ['CUDA_VISIBLE_DEVICES']:
        raise ValueError('GPU physical identity')
    reg=json.loads((OUT/'registration.json').read_text())
    unit=reg['units'][index]
    path=OUT/'splits'/f"{unit['task']}.json"
    if digest(path)!=reg['split_sha256'][unit['task']] or digest(DIRECT/f"{unit['task']}.jsonl")!=reg['cohorts'][unit['task']]['carrier_sha256']:
        raise ValueError('split or data identity')
    identity=dict(**unit,split_sha=digest(path),parent_sha=PARENTS[unit['model']][1])
    parts=json.loads(path.read_text())[unit['split']]
    if phase=='fit':
        fit(unit,parts,folder,identity)
    elif phase=='test':
        test(unit,parts,folder,identity)
    else:
        raise ValueError(phase)


if __name__=='__main__':
    main()
