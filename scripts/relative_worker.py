"""One registered PT, frozen BASE encoding or group of fold-specific GP jobs."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from scripts.relative_inputs import SPSN,MANIFEST
from src.dataset.spsn import read,write,DOWN,TASKS
from src.dataset.ua2d_a020_fp_fusion import source_rows
from src.modules.relative import RelativeEncoder,to_device,pool_views
from src.training import relative_gp as gp
from src.training.spsn import deterministic,device,sha
from src.training.ua2d_p10k_nofp_align import metrics


def checked(path,h):
    if sha(path)!=h:
        raise ValueError('digest mismatch '+str(path))
    return path


def check_stop(root):
    if (root/'QUOTA_STOP').exists():
        raise InterruptedError('quota reset')


def batches(root,reg,kind,dev):
    manifest = root/'contacts_r2'/(kind+'.json')
    for spec in read(checked(manifest,reg['inputs'][kind])):
        with np.load(checked(root/spec['file'],spec['sha'])) as arrays:
            batch = to_device(arrays,dev)
        yield batch,spec['names']


def save_receipt(job,ledger):
    write(Path(job['out'])/'consumption.json',dict(ledger,timestamp=time.time()))


def initial_probe(dev):
    # A fixed read-only probe does not consume any optimizer update or training example.
    a = dict(z=np.array([0,1,2]),d=np.array([1.5,1.5,2.8],np.float32),
             center=np.array([0,1,0],bool),edge=np.array([[0,1],[1,2],[0,2]]),
             group=np.zeros(3,int),tri=np.array([[0,1,2]]),hop=np.array([1,1,2]),
             present=np.zeros((3,9),bool),live=np.zeros((3,9),bool))
    a['present'][2,2:] = True
    with torch.random.fork_rng(devices=[0] if dev.type=='cuda' else []), torch.no_grad():
        torch.manual_seed(17)
        return RelativeEncoder('H').eval().to(dev)(to_device(a,dev)).cpu().flatten().tolist()


def pretrain(job,reg,ledger,dev):
    root,out = Path(job['root']),Path(job['out'])
    seed,arm = job['seed'],job['arm']
    write(out/'probe.json',initial_probe(dev))
    deterministic(seed)
    model = RelativeEncoder(arm).to(dev)
    init = torch.cat([v.detach().reshape(-1).cpu() for v in model.parameters()])
    import hashlib
    ledger.update(init_sha256=hashlib.sha256(init.numpy().tobytes()).hexdigest(),parameters=init.numel())
    opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=3072,eta_min=.00001)
    data = [b for b,names in batches(root,reg,'pt',dev)]
    if len(data)!=256 or any(b['size']!=32 for b in data):
        raise ValueError('PT input batch contract')
    rng = np.random.default_rng(seed)
    with (out/'epochs.jsonl').open('x') as f:
        for epoch in range(12):
            losses,norms = [],[]
            model.train()
            for i in rng.permutation(len(data)):
                check_stop(root)
                batch = data[i]
                n = len(batch['z'])
                mask = torch.randperm(n,device=dev)[:round(.20*n)]
                opt.zero_grad(set_to_none=True)
                ledger['attempted']+=1
                loss = model(batch,mask)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
                if not torch.isfinite(loss):
                    raise FloatingPointError('PT loss')
                opt.step()
                schedule.step()
                losses.append(float(loss.detach()))
                norms.append(float(norm))
                ledger['steps']+=1
                ledger['rows']+=32
                if ledger['steps']%64==0:
                    save_receipt(job,ledger)
            print(json.dumps(dict(epoch=epoch+1,loss=np.mean(losses),max_grad=max(norms)),
                             allow_nan=False),file=f,flush=True)
    model.eval()
    torch.save(dict(model=model.state_dict(),seed=seed,arm=arm,steps=ledger['steps'],
                    registration=job['registration']),out/'deploy.pt')
    names,values = [],[]
    with torch.no_grad():
        for b,rows in batches(root,reg,'views',dev):
            check_stop(root)
            feature = model(b)
            if not feature.isfinite().all():
                raise FloatingPointError('PT embeddings')
            values.append(feature.cpu().numpy())
            names.extend(rows)
    keys,counts = np.unique(np.asarray([r[0] for r in names]),return_counts=True)
    if (len(keys),len(names))!=(3646,10936) or sorted(names)!=names or len(set(map(tuple,names)))!=len(names):
        raise ValueError('view identity')
    feats = pool_views(np.concatenate(values).astype(np.float64),counts)
    with (out/'embedding.npz').open('xb') as f:
        np.savez(f,keys=keys,x=feats,counts=counts)
    ledger.update(deploy=sha(out/'deploy.pt'),embedding=sha(out/'embedding.npz'),views=len(names))


@torch.inference_mode()
def base_features(job,reg,ledger,dev):
    from src.dataset.ua3d_pcgr_recovery_r1 import InputCache
    from src.dataset.ua3m_paperfuse import collate
    from src.modules import ua3d_base_opt_r6 as base
    root,out = Path(job['root']),Path(job['out'])
    project = root.parents[2]
    seed = job['seed']
    ref = reg['base'][str(seed)]
    path = checked(project/ref['file'],ref['sha'])
    pack = torch.load(path,map_location='cpu',weights_only=False,mmap=True)
    if (pack['pt_seed'],pack['recipe'],pack['step'],pack['arm'])!=(seed,'F_PD_N1_F0',10000,'A') or pack['config']!=base.CONFIG:
        raise ValueError('parent identity')
    net = base.BaseOptFuse(False)
    base.ft_state(pack,net)
    net.requires_grad_(False).eval().to(dev)
    cache = InputCache(project/'results/ua3d_path_degree_20261124/r1/inputs')
    cohort = read(checked(project/SPSN/'manifest.json',MANIFEST))['tasks']
    ledger['embeddings'] = {}
    try:
        for task in TASKS:
            zs,masks = [],[]
            rows = cohort[task]
            for start in range(0,len(rows),24):
                check_stop(root)
                samples = []
                for i,(k,s,valid) in enumerate(rows[start:start+24],start):
                    sample = cache.get(task,i,k,s)
                    if sample['available']!=valid:
                        raise ValueError(k)
                    samples.append(dict(sample,y=torch.zeros(())))
                batch = collate(samples)
                batch.y = None
                if batch.identity!=[r[1] for r in rows[start:start+24]]:
                    raise ValueError('row order')
                masks.append(batch.availability.cpu().numpy())
                z,_,_ = net.encode_modalities(batch.to(dev))
                zs.append(torch.stack(z,dim=1).cpu().numpy())
            emb = np.concatenate(zs)
            avail = np.concatenate(masks).astype(bool)
            if (not np.isfinite(emb).all() or not np.all(avail[:,(0,2)]) or
                    np.count_nonzero(emb[~avail]) or not np.array_equal(avail[:,1],[r[2] for r in rows])):
                raise ValueError('missing or nonfinite modalities')
            path = out/(task+'.npz')
            with path.open('xb') as f:
                np.savez(f,base=emb,available=avail,keys=np.asarray([r[0] for r in rows]))
            ledger['rows']+=len(rows)
            ledger['embeddings'][task] = sha(path)
            save_receipt(job,ledger)
    finally:
        cache.close()


def data_for(root,inputs,task,arm,seed,rows,dev):
    def load(key):
        entry = inputs[key]
        return checked(root/entry['file'],entry['sha'])
    keys = [r[0] for r in rows]
    data = {}
    for name in ('chem/'+task,f'base/{seed}/{task}'):
        with np.load(load(name)) as f:
            if f['keys'].astype(str).tolist()!=keys:
                raise ValueError('row identity '+task)
            data.update({k:f[k] for k in f if k!='keys'})
    if arm!='B':
        s = 'H' if arm=='H0' else arm
        with np.load(load(f'pt/{s}/{seed}')) as f:
            pts = dict(zip(f['keys'].tolist(),f['x'],strict=True))
            if [k in pts for k in keys]!=[r[2] for r in rows]:
                raise ValueError('contact geometry mask')
            zero = np.zeros_like(f['x'][0])
            data['contact'] = np.stack([pts.get(k,zero) for k in keys])
    if arm!='H0':
        physics = read(load('quantum'))
        if [k in physics for k in keys]!=[r[2] for r in rows]:
            raise ValueError('physics geometry mask')
        q = [physics[k]['values'] if k in physics else None for k in keys]
        data['q'] = np.array([v if v is not None else [0.]*12 for v in q])
        data['qvalid'] = np.array([v is not None for v in q])
    return {k:torch.as_tensor(v,device=dev,dtype=torch.bool if v.dtype==bool else torch.float64)
            for k,v in data.items()}


def label_block(project,rows,task,indices):
    ordered = sorted(indices)
    keys,y,s = source_rows(task,ordered,project/DOWN,project/'data/splits/mips_paper5_outer')
    if list(zip(keys,s))!=[(rows[i][0],rows[i][1]) for i in ordered] or not np.isfinite(y).all():
        raise ValueError('ordered original identities '+task)
    return np.asarray(y,dtype=np.float64)[np.searchsorted(ordered,indices)]


def downstream(job,reg,ledger,dev):
    root,out = Path(job['root']),Path(job['out'])
    project = root.parents[2]
    seed,arm = job['seed'],job['arm']
    inputs = read(checked(root/'input_lock.json',job['inputs']))
    test = job['stage']=='test'
    freeze = read(checked(root/'freeze.json',job['freeze'])) if test else None
    if test and (freeze['time']>ledger['started'] or freeze['inputs']!=job['inputs']):
        raise ValueError('freeze')
    cohort = read(checked(project/SPSN/'manifest.json',MANIFEST))['tasks']
    for task in TASKS:
        rows = cohort[task]
        data = data_for(root,inputs,task,arm,seed,rows,dev)
        split = read(checked(project/f'data/splits/mips_paper5_outer/{task}.json',reg['splits'][task]))
        for fold,parts in enumerate(split['folds']):
            check_stop(root)
            key = f'{arm}/{seed}/{task}/{fold}'
            folder = out/task/str(fold)
            folder.mkdir(parents=True)
            train = parts['train_indices']
            valid = parts['validation_indices']
            hold = parts['test_indices']
            indices = hold if test else train
            if (parts['fold']!=fold or sorted(train+valid+hold)!=list(range(len(rows))) or
                    len(indices)!=reg['counts'][task][fold]['test' if test else 'train']):
                raise ValueError('split contract')
            start = time.time()
            t,q = [torch.tensor(ids,device=dev,dtype=torch.long) for ids in (train,indices)]
            names,k,initial = gp.kernels(data,t,q,arm)
            receipt = dict(key=key,stage=job['stage'],started=start,seed=seed,fold=fold,
                           names=names,rows=len(indices),registration=job['registration'],inputs=job['inputs'])
            if test:
                item = freeze['models'][key]
                state = torch.load(checked(root/item['file'],item['sha']),map_location=dev,weights_only=True)
                if (state['key'],state['names'],state['train'],state['inputs'])!=(key,names,train,job['inputs']):
                    raise ValueError('fold checkpoint identity')
                estimate,contrib = gp.predict(k,state)
                pred = estimate.cpu().numpy()
                truth = label_block(project,rows,task,hold)
                with (folder/'predictions.npz').open('xb') as f:
                    np.savez(f,idx=hold,keys=np.array([rows[i][0] for i in hold]),y=truth,p=pred,
                             available=[rows[i][2] for i in hold],components=contrib.cpu().numpy())
                receipt.update(scores=metrics(truth,pred),frozen=item['sha'],steps=0,
                               predictions=sha(folder/'predictions.npz'))
            else:
                y = label_block(project,rows,task,train)
                ledger['attempted']+=gp.STEPS
                state = gp.fit(k,torch.as_tensor(y,dtype=torch.float64,device=dev),initial)
                torch.save(dict(state,key=key,train=train,names=names,inputs=job['inputs']),
                           folder/'best.pt')
                ledger['steps']+=gp.STEPS
                history = state['history']
                receipt.update(steps=gp.STEPS,loss=float(state['loss']),initial_loss=float(history[0,0]),
                               max_gradient=float(history[:,1].max()),max_residual=float(state['residual']),
                               weights=state['theta'].exp().tolist(),sha=sha(folder/'best.pt'),
                               mean=float(state['mean']),sd=float(state['sd']))
            receipt['end'] = time.time()
            write(folder/'receipt.json',receipt)
            del k
            ledger['units']+=1
            ledger['rows']+=len(indices)
            save_receipt(job,ledger)
        del data


def main(path):
    job = read(path)
    root = Path(job['root'])
    reg = read(checked(root/'registration.json',job['registration']))
    check_stop(root)
    deterministic(job['seed'])
    dev = device(job)
    ledger = dict(status='RUNNING',started=time.time(),gpu_uuid=job['gpu_uuid'],gpu=job['gpu'],
                  steps=0,attempted=0,rows=0,units=0,job=job['key'],registration=job['registration'])
    save_receipt(job,ledger)
    try:
        dict(pt=pretrain,base=base_features,ft=downstream,test=downstream)[job['stage']](job,reg,ledger,dev)
        torch.cuda.synchronize()
        ledger['status'] = 'COMPLETE'
    except BaseException:
        ledger['status'] = 'FAILED'
        raise
    finally:
        save_receipt(job,dict(ledger,peak=torch.cuda.max_memory_allocated(),end=time.time()))


if __name__=='__main__':
    main(Path(sys.argv[1]))
