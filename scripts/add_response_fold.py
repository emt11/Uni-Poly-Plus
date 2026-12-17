"""Run one registered neural fold, with separate fit and sealed TEST processes."""
import argparse
import json
import math
import os
import random
import time
from pathlib import Path
import numpy as np
import torch

from scripts.add_response_common import (ROOT, OUT, CACHE, SOURCE, SPLITS, SCHEMA, read_json,
    sha256, require, digest, configuration, unit, update, write)
from scripts.add_response_features import load_features
from scripts.add_response_manifest import inputs, code, test_rows, verified_code
from scripts.add_response_writeback import snapshot, publish_best
from src.modules.glt_dual import strict_module_state
from scripts.response_common import dump, read_y
from src.dataset.ua3d_base_scratch3_r1 import Data, loader
from src.dataset.balanced_finetune import balanced_train_loader
from src.modules.add_response import AddResponse
from src.modules.ua3d_base_opt_r6 import optimizer_ft
from src.modules.ua3d_stability import configure
from src.training.ua3d_base_scratch3_r1 import evaluate
from src.training.ua2d_a020_fp_fusion import transform, scaler_validate
from src.training.ua2d_p10k_nofp_align import metrics


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load(path, checksum):
    path = Path(path)
    require(sha256(path) == checksum, f'checksum mismatch {path}')
    return torch.load(path, map_location='cpu', weights_only=False, mmap=True)


def bind(model, ds, cfg, entry):
    if cfg['features']:
        folder = OUT/'features'
        require(sha256(folder/'manifest.json') == entry['features_sha'], 'descriptor manifest changed')
        values, available = load_features(folder,cfg['task'],cfg['fold'],cfg['arm'],'cuda:0')
        with np.load(folder/(cfg['task']+'.npz'), allow_pickle=False) as data:
            require(np.array_equal(data['keys'][ds.indices], ds.keys), 'descriptor row binding')
        model.bind_features(values, available, ds)


def training(folder, model, ds, cfg, state):
    scaler = scaler_validate(ds.raw_targets, ds.train, read_json(Path(cfg['scaler'])))
    ds.targets = transform(ds.raw_targets, scaler)
    train = (balanced_train_loader(ds,cfg['seed']) if cfg['balanced']
             else loader(ds,ds.train,True,cfg['seed']))
    valid = loader(ds,ds.validation)
    seed_all(cfg['seed'])
    best = math.inf
    params = summary = None
    record = folder/'consumption.json'
    with (folder/'history.jsonl').open('x', buffering=1) as log:
        for stage, epochs in [('head',10), ('joint',60)]:
            opt, groups = optimizer_ft(model,stage)
            scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(opt,10,eta_min=3e-5)
                         if stage == 'head' else torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt,10,eta_min=1e-6))
            for _ in range(epochs):
                model.train()
                boundary = []
                for step,batch in enumerate(train,1):
                    size = len(batch.identity)
                    state['attempted'] += 1
                    state['train_rows'] += size
                    update(record,state)
                    opt.zero_grad(set_to_none=True)
                    loss, parts = model.training_loss(batch.to('cuda:0'))
                    if not torch.isfinite(loss):
                        raise FloatingPointError('nonfinite FT loss')
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                    if step == 1 or step >= len(train)-1:
                        boundary.append(dict(step=step, size=size, grad=float(norm),
                                             **{k:float(v) for k,v in parts.items()}))
                    opt.step()
                    state['completed'] += 1
                scheduler.step()
                _,_,met = evaluate(model,ds,valid,scaler,state,'validation')
                state['epochs'] += 1
                epoch = state['epochs']
                if not all(math.isfinite(v) for v in met.values()):
                    raise FloatingPointError('nonfinite validation metric')
                if met['rmse'] < best:
                    best = met['rmse']
                    summary = dict(schema=SCHEMA, config=cfg, epoch=epoch, stage=stage, estimator='BEST',
                                   scaler=scaler, validation=met)
                    params = snapshot(model)
                    update(folder/'best.json',summary)
                diagnostics = {}
                if cfg['arm'] == 'Q30':
                    diagnostics['gamma'] = [b.attention.gamma.detach().cpu().tolist() for b in
                                            (*model.o8.layers, *model.encoder3d.layers)]
                log.write(json.dumps(dict(epoch=epoch, stage=stage, metrics=met, groups=groups,
                                          boundary=boundary, **diagnostics),allow_nan=False)+'\n')
                update(record,state)
    require(state['completed'] == state['attempted'] == 70*len(train) and state['test_rows'] == 0 and
            state['train_rows'] == len(ds.train)*70 and state['validation_rows'] == len(ds.validation)*70,
            'invalid FT budget')
    publish_best(folder,summary,params)


def authorize_test(stage, key, entry):
    cfg = entry['config']
    seal = read_json(OUT/f'seal_{stage}.json')
    require(len(seal['units']) == (1680 if stage=='p123' else 1190)
            and seal['units'][key]==digest(entry) and seal['code']==code()
            and seal['time']==entry['frozen_at'] and sha256(OUT/f'frozen_{stage}.json')==seal['sha256'],
            'unsealed or modified cohort')
    indices = test_rows(cfg['task'], cfg['fold'])
    rows = read_json(CACHE/'rows.json')[cfg['task']]
    require(indices==entry['indices'] and digest([rows[i] for i in indices])==entry['identity']
            and [rows[i]['key'] for i in indices]==entry['keys'], 'unregistered TEST input')
    require('freeze_'+stage in read_json(OUT/'status.json')['finished'], 'freeze not completed')


def run(phase, entry, key, folder):
    cfg = entry['config']
    task, fold, seed = cfg['task'], cfg['fold'], cfg['seed']
    require(configuration(cfg['arm'],cfg['source'],seed,task,fold) == cfg and
            unit(cfg['arm'],cfg['source'],seed,task,fold) == key, 'configuration mismatch')
    require(os.environ.get('TMUX') and Path.cwd() == ROOT and
            os.environ.get('CUDA_VISIBLE_DEVICES') == cfg['uuid'] and
            not os.environ.get('UNI_POLY_SEED_POLICY'), 'unregistered runtime')
    stage = 'p123' if cfg['source'] in ('F','R') else 'p5'
    require(folder==OUT/phase/key and entry['inputs']==inputs(task) and
            sha256(Path(cfg['scaler']))==entry['scaler_sha'], 'source contract')
    if phase == 'test':
        authorize_test(stage,key,entry)
    else:
        reg = read_json(OUT/f'register_{stage}.json')
        verified_code(stage,reg,key)
        require(reg['units'][key]==entry, 'FT registration')
    folder.mkdir(parents=True,exist_ok=False)
    state = dict(revision='r1b',phase=phase,started=time.time(),attempted=0,completed=0,train_rows=0,
                 validation_rows=0,test_rows=0,epochs=0,pid=os.getpid())
    update(folder/'consumption.json',state)
    write(folder/'config.json',cfg)
    ds = None
    try:
        policy = configure('DET')
        require(torch.cuda.device_count()==1 and 'GPU-'+str(
            torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-') == cfg['uuid'], 'GPU identity')
        write(folder/'runtime.json',dict(policy=policy,uuid=cfg['uuid'],torch=torch.__version__,cuda=torch.version.cuda))
        seed_all(seed)
        if phase == 'fit':
            pt = load(cfg['pt'],entry['pt_sha'])
            head = load(cfg['head'],entry['head_sha'])
            model = AddResponse(cfg,pt,head).to('cuda:0')
            del pt,head
            ds = Data(task,fold,False,ROOT/SOURCE,ROOT/SPLITS,CACHE)
            bind(model,ds,cfg,entry)
            training(folder,model,ds,cfg,state)
        else:
            require(entry['frozen_at'] < state['started'], 'TEST before freeze')
            pack = load(entry['best'],entry['sha256'])
            require((pack['schema'],pack['config'],pack['scaler'],pack['epoch'],pack['estimator']) ==
                    (SCHEMA,cfg,entry['scaler'],entry['epoch'],'BEST'), 'frozen BEST identity')
            model = AddResponse(cfg)
            strict_module_state(model,pack['state_dict'])
            model.stage = 'joint'
            model.to('cuda:0')
            ds = Data(task,fold,True,ROOT/SOURCE,ROOT/SPLITS,CACHE)
            require(ds.indices == entry['indices'] and ds.keys.tolist() == entry['keys'], 'TEST identity')
            bind(model,ds,cfg,entry)
            rows = ds.cache.rows[task]
            truth = read_y(task,fold,ds.indices,rows,'test')
            require(np.array_equal(ds.raw_targets,truth), 'unmatched labels')
            ds.targets = transform(truth,pack['scaler'])
            _, pred, _ = evaluate(model,ds,loader(ds,ds.validation),pack['scaler'],state,'test')
            require(state['test_rows'] == len(truth), 'TEST coverage')
            dump(folder/'predictions.csv',rows,ds.indices,truth,pred)
            write(folder/'metrics.json',metrics(truth,pred))
        state.update(complete=True,peak_bytes=torch.cuda.max_memory_allocated())
    finally:
        if ds is not None:
            ds.close()
        state.update(ended=time.time())
        update(folder/'consumption.json',state)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('phase',choices=['fit','test'])
    p.add_argument('key')
    p.add_argument('entry',type=Path)
    p.add_argument('sha')
    p.add_argument('folder',type=Path)
    args = p.parse_args()
    entry = read_json(args.entry)
    require(digest(entry) == args.sha, 'registered unit mismatch')
    run(args.phase,entry,args.key,args.folder)
