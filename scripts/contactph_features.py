"""Label-free CPU pass over the immutable, keyed CHAINMAP inputs."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import hashlib
import multiprocessing as mp
import os
import time

import numpy as np
import torch

from scripts import contactph_surface as surface, contactph_topology as topology
from scripts.chainmap_features import pack, load
from scripts.contactph_common import (CACHE, OUT, PRIOR, POOL, TASKS, checked, headroom, iso,
    job, live, read_json, require, sha256, write, worker_guard)
from scripts.order_response_kernel import sorted_vectors

LENGTHS = ('3','5','7')
SHAPES = {**{k:(3,2,d) for k,d in surface.DIMS.items()},
          **{k:(2,d) for k,d in topology.DIMS.items()}}


def table():
    reg = read_json(checked(OUT/'registration.json',read_json(OUT/'registered.json')['sha256']))
    rows = read_json(checked(PRIOR/'rows.json',reg['rows_sha']))
    return rows,reg


def aligned_views(key, chain_sha, geo_sha):
    chain = load(PRIOR/'chains'/(key+'.npz'),chain_sha,key)
    i = chain['heavy']
    require(np.array_equal(i,np.flatnonzero(chain['z'] > 1)), 'heavy identity')
    views = [chain['xyz'][i]]
    root = PRIOR/'geometry'/key
    meta = read_json(checked(root/'done.json',geo_sha))
    require(meta['key']==key, 'geometry key')
    for slot in (1,2):
        name = f'slot{slot}.json'
        receipt = read_json(checked(root/name,meta['sources'][name]))
        require((receipt['slot'],receipt['key'])==(slot,key), 'wrong conformer')
        pos = load(root/f'slot{slot}.npz',receipt['sha256'],key)['pos']
        require(bool(len(pos))==(receipt['record']['outcome']=='valid'), 'conformer mask')
        if len(pos):
            require(pos.shape==views[0].shape, 'unmatched geometry')
            views.append(pos.astype('d'))
    require(len(views)==meta['H']['views'] and 2 <= len(views) <= 3, 'view count')
    return np.stack(views),chain['bonds'][:,:2].astype('i8'),chain['offset'][i],chain['z'][i]


def one(record):
    live()
    key,smiles,chain_sha,geo_sha = record
    directory = CACHE/'keys'/key
    directory.mkdir(exist_ok=False)
    claim = dict(utc=iso(),time=time.time(),pid=os.getpid(),key=key,chain=chain_sha,geometry=geo_sha)
    write(directory/'claim.json',claim)
    ph,hd = topology.typed(*aligned_views(key,chain_sha,geo_sha))
    live()
    write(directory/'embed.json',dict(time=time.time(),key=key))
    sf,sd = surface.generate(smiles,key)
    raw = sf.pop('raw')
    data = {**sf,**ph}
    require({k:v.shape for k,v in data.items()}==SHAPES and raw.shape==(3,96,len(surface.RAW_NAMES)),
            'feature shape')
    require(sd['pose_count']==288*int(sd['available']) and (sd['available'] or not sd['charged']),
            'surface mask')
    if sd['available']:
        # A ray touching a shorter nested crop must still hit the longer one.
        require(np.all(np.diff(raw[:,:,0],axis=0)>=0) and np.min(np.diff(raw[:,:,5],axis=0))>=-1.e-7,
                'non-monotone nested first contact')
    else:
        require(not raw.any() and not any(x.any() for x in sf.values()), 'failed descriptor retained')
    checksum = pack(directory/'features.npz', key=key, raw=raw, **data)
    write(directory/'done.json',dict(key=key,pid=os.getpid(),start=claim['time'],time=time.time(),
          claim=sha256(directory/'claim.json'),embed=sha256(directory/'embed.json'),sha256=checksum,S=sd,H=hd))
    return key,sha256(directory/'done.json'),sd['status'],sd['pose_count']


def init_worker():
    require(os.environ['CUDA_VISIBLE_DEVICES']=='', 'CPU pool')
    torch.set_num_threads(1)


def calculate():
    job('register')
    rows,reg = table()
    chains,geo = [read_json(checked(PRIOR/k/'manifest.json',reg['manifests'][k]))['entries']
                  for k in ('chains','geometry')]
    values = {}
    for group in rows.values():
        for row in group:
            key = row['key']
            require(hashlib.sha256(row['smiles'].encode()).hexdigest()==key and
                    row['available']==chains[key]['available']==(key in geo), 'structure mapping')
            values[key] = row['smiles']
    require(values.keys()==chains.keys() and len(values)==3654 and len(geo)==3646, 'cohort')
    order = sorted(geo,key=lambda k:(-chains[k]['nat'],k))
    tasks = iter((k,values[k],chains[k]['sha256'],geo[k]['receipt']) for k in order)
    (CACHE/'keys').mkdir()
    active,done,counts,poses = {},{},Counter(),0
    last = 0
    # Bound the number of outstanding requests so pressure can stop replenishment.
    with ProcessPoolExecutor(max_workers=POOL,mp_context=mp.get_context('spawn'),
                             initializer=init_worker) as pool:
        while len(done)<len(order):
            live()
            while len(active)<POOL and headroom():
                item = next(tasks,None)
                if item is None:
                    break
                active[pool.submit(one,item)] = item[0]
            if not active:
                time.sleep(3)
            else:
                finished,_ = wait(active,timeout=3,return_when=FIRST_COMPLETED)
                for task in finished:
                    k,identity,outcome,n = task.result()
                    require(k==active.pop(task) and k not in done,'repeated key')
                    done[k] = identity
                    counts[outcome] += 1
                    poses += n
            if time.time()-last>20 or len(done)==len(order):
                progress = dict(utc=iso(),keys=len(order),claimed=len(done)+len(active),
                                active=list(active.values()),completed=len(done),status=counts,poses=poses)
                write(OUT/'feature_progress.json',progress,replace=True)
                print(iso(),len(done),len(active),dict(counts),poses,flush=True)
                last = time.time()
    write(CACHE/'index.json',dict(keys=done,utc=iso(),poses=poses,status=counts))
    write(OUT/'calculated.json',dict(utc=iso(),index=sha256(CACHE/'index.json'),attempts=len(done)))


def length_stats(diagnostics):
    by_length = {}
    for length in LENGTHS:
        records = [d['lengths'][length] for d in diagnostics]
        total = {k:sum(r[k] for r in records) for k in
                 ('first_hit','central_first','endpoint_first','endpoint_only','effective','no_contact')}
        require(total['first_hit']+total['no_contact']==96*len(records) and
                total['first_hit']==total['central_first']+total['endpoint_first'], 'pose accounting')
        total['endpoint_dominant'] = sum(2*r['endpoint_first']>r['first_hit'] for r in records)
        total['central_surface_missing'] = sum(not r['central_surface_available'] for r in records)
        for field in ('earlier_hits_vs_shorter','new_hits_vs_shorter'):
            if length!='3':
                total[field] = sum(r[field] for r in records)
        for k in ('area_mean','normal_mean','charge_mean'):
            valid = [r[k] for r,d in zip(records,diagnostics) if k!='charge_mean' or d['charged']]
            total[k] = float(np.mean(valid))
        by_length[length] = total
    changes = {}
    for lo,hi in zip(LENGTHS,LENGTHS[1:]):
        fields = {}
        for k in ('area_mean','normal_mean','charge_mean','effective'):
            delta = np.array([d['lengths'][hi][k]-d['lengths'][lo][k] for d in diagnostics
                              if k!='charge_mean' or d['charged']])
            fields[k] = dict(n=len(delta),mean=float(delta.mean()),mean_abs=float(abs(delta).mean()),
                             p90_abs=float(np.quantile(abs(delta),.9)),unchanged=int((abs(delta)<1.e-12).sum()))
        changes[lo+'-'+hi] = fields
    return by_length,changes


def assemble():
    job('features')
    rows,reg = table()
    receipt = read_json(OUT/'calculated.json')
    index = read_json(checked(CACHE/'index.json',receipt['index']))
    samples,valid,dims,mmff = {},[],Counter(),Counter()
    ph = {k:Counter() for k in topology.DIMS}
    full = {k:Counter() for k in topology.DIMS}
    for n,(key,token) in enumerate(index['keys'].items()):
        if n%100==0:
            live()
        folder = CACHE/'keys'/key
        meta = read_json(checked(folder/'done.json',token))
        require(meta['key']==key==read_json(checked(folder/'claim.json',meta['claim']))['key']
                ==read_json(checked(folder/'embed.json',meta['embed']))['key'], 'wrong charge identity')
        data = load(folder/'features.npz',meta['sha256'],key)
        data.pop('raw')
        s,h = meta['S'],meta['H']
        if s['available']:
            valid.append(s)
        mmff[str(s['mmff'])] += 1
        for block in topology.DIMS:
            ph[block].update({k:v for k,v in h[block].items() if isinstance(v,int)})
            full[block].update(h[block]['full'])
        for k,v in data.items():
            dims[k] += int(np.max(np.abs(np.diff(v,axis=-2)))>1.e-12)
        samples[key] = dict(**data,has_surface=s['available'],has_charge=s['charged'],has_ph=True)
    require(len(samples)==receipt['attempts']==3646 and sum(s['charged'] for s in valid)>1 and
            index['poses']==len(valid)*288<=1050048 and min(dims.values())>0, 'no usable intervention')
    empty = {k:np.zeros(s) for k,s in SHAPES.items()}
    empty.update(has_surface=False,has_charge=False,has_ph=False)
    matrices,coverage = {},{}
    for task,table_rows in rows.items():
        keys = [r['key'] for r in table_rows]
        require(all((r['key'] in samples)==r['available'] for r in table_rows), 'row masks')
        arrays = {k:np.stack([samples.get(key,empty)[k] for key in keys]) for k in empty}
        for fold in range(5):
            train = reg['units'][f'42-42-{task}-{fold}']['train']
            require(all(arrays[k][train].sum()>=2 for k in ('has_ph','has_charge','has_surface')),
                    f'insufficient valid training rows {task} fold {fold}')
        with np.load(checked(PRIOR/'features'/f'{task}.npz',reg['units'][f'42-42-{task}-0']['matrix']),
                     allow_pickle=False) as prior:
            require(keys==prior['keys'].tolist() and np.array_equal(arrays['has_ph'],prior['hasC0']),
                    'task matrix or row mismatch')
            arrays['sorted'] = sorted_vectors(table_rows,torch.from_numpy(prior['O'])).numpy()
        coverage[task] = dict(rows=len(keys),**{k:int(v.sum()) for k,v in arrays.items() if k.startswith('has_')})
        matrices[task] = pack(CACHE/(task+'.npz'),keys=np.array(keys),**arrays)
    require(set(matrices)==set(TASKS) and sum(x['rows'] for x in coverage.values())==5875
            and sum(x['has_ph'] for x in coverage.values())==5860,'mask or task accounting')
    lengths,changes = length_stats(valid)
    counts = dict(keys=len({r['key'] for group in rows.values() for r in group}),eligible=len(samples),
                  attempts=len(samples),poses=index['poses'],available=len(valid),ph=len(samples),
                  charged=sum(int(d['charged']) for d in valid))
    write(OUT/'features.json',dict(utc=iso(),counts=counts,coverage=coverage,index=receipt['index'],
          matrix=matrices,status=index['status'],mmff=mmff,distinguishable=dims,ph=ph,full=full,
          lengths=lengths,changes=changes,raw_names=surface.RAW_NAMES,shapes=SHAPES))
    write(OUT/'feature_seal.json',dict(sha256=sha256(OUT/'features.json'),time=time.time()))
    print(iso(),counts,coverage,dict(dims),flush=True)


if __name__=='__main__':
    import sys
    worker_guard()
    init_worker()
    {'features':calculate,'assemble':assemble}[sys.argv[1]]()
