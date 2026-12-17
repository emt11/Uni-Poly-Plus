"""Rebuild the exact training-only ordered-chain tensor from PI1M templates."""
import hashlib
import json
import multiprocessing as mp
import os
import time
import lmdb
import numpy as np

from scripts.chainmap_common import (CACHE, OUT, PLAN, PI, PT, ROOT, headroom, iso,
        protected, read_json, require, sha256, write)

ENV=None
# The archived RESPONSE registration names this tensor, not an old model.
HISTORICAL_INPUT='9addfea9e178e65597738fa337473079fe7bd0b74f021b28c7fa330c12b79477'


def geometry(x, z, bonds):
    """Geometry member of geometry_targets only, skipping both PH groups."""
    from src.dataset import ph_stability_targets as gt
    x, z, e = gt._inputs(x,z,bonds)
    x = x-x[0]
    d = gt.cdist(x,x,metric='sqeuclidean')
    require(np.isfinite(d).all(),'PT distance')
    frame = gt._oriented(x,d,z)
    groups = (np.ones(len(x),bool), z==6, z!=6, np.isin(z,(6,8)))
    blocks = [gt._group_geometry(d[np.ix_(g,g)],frame[g]) for g in groups]
    blocks.append(gt._path_geometry(d,e))
    target,valid = (np.concatenate(a) for a in zip(*blocks))
    require(target.shape==valid.shape==(112,) and np.isfinite(target[valid]).all() and valid.any(),'geometry shape')
    return np.where(valid,target,0).astype('f'),valid


def initialize():
    import torch
    global ENV
    torch.set_num_threads(1)
    ENV=lmdb.open(str(PT/'templates.lmdb'),readonly=True,create=False,lock=False,readahead=False)


def make(row):
    from src.dataset.ua2d_fast_pretrain import decode_template
    from src.dataset.ph_stability_cache import template_geometry
    from scripts.add_response_gp_prepare import encode_row
    source,key,smi=row
    with ENV.begin() as tx:
        item=decode_template(tx.get(key))
    require(item['sample_key']==key and item['source_row']==source,'O PT wrong template')
    return (*encode_row(smi),*geometry(*template_geometry(item)))


def prepare():
    from src.dataset.ph_stability_cache import selected_slots, normalized_targets
    require(sha256(PT/'chainmap.json')==read_json(OUT/'prepare.json')['pt'],'O source changed')
    source=read_json(PT/'chainmap.json')['sha256']
    for name in ('keys.npy','source_rows.npy'):
        require(sha256(PT/name)==source[name],name)
    all_keys=np.load(PT/'keys.npy',allow_pickle=False)
    n=32768
    slots=selected_slots(all_keys,n)
    keys=all_keys[slots]
    rows=np.load(PT/'source_rows.npy',allow_pickle=False)[slots].tolist()
    by_row={r:i for i,r in enumerate(rows)}
    down={r['key'] for t in read_json(CACHE/'rows.json').values() for r in t}
    require(len(by_row)==n and not down.intersection(k.tobytes().hex() for k in keys),'PT overlap')
    smi=[None]*n
    records=PI/'records.jsonl'
    inputs=read_json(OUT/'inputs.json')['files']
    require(sha256(records)==inputs[str(records.relative_to(ROOT))],'PI1M changed')
    with records.open() as stream:
        for line in stream:
            row=json.loads(line)
            pos=by_row.get(row['source_index'])
            if pos is None:
                continue
            name=row['normalized_smiles']
            require(smi[pos] is None and row['pretrain_role']=='train' and row['sample_key']==
                    keys[pos].tobytes().hex()==hashlib.sha256(name.encode()).hexdigest(),'O source identity')
            smi[pos]=name
    require(all(smi),'missing O source')
    x,a,o,raw=[np.empty((n,width),'f') for width in (2048,1024,1024,112)]
    valid=np.empty_like(raw,bool)
    workers=int(os.environ['CHAINMAP_CPUS'])-1
    require(1<=workers<=8,'O CPU worker count')
    current=0
    with mp.get_context('spawn').Pool(workers,initializer=initialize) as pool:
        while current<n:
            if not headroom():
                time.sleep(3)
                continue
            end=min(current+32*workers,n)
            items=[(rows[i],keys[i].tobytes(),smi[i]) for i in range(current,end)]
            for i,record in enumerate(pool.imap(make,items,chunksize=8),current):
                x[i],a[i],o[i],raw[i],valid[i]=record
            current=end
            if end%(32*workers*8)==0 or end==n:
                print(iso(),end,n,flush=True)
                write(OUT/'order_progress.json',dict(utc=iso(),completed=end,rows=n,workers=workers),replace=True)
    # The original geometry cache was standardized once, and the downstream
    # PT pack standardized its selected rows again. Keep both float32 rounds.
    y=normalized_targets(normalized_targets(raw,valid)[0],valid)[0]
    require(all(np.isfinite(b).all() for b in (x,a,o,y)),'bad O input')
    folder=CACHE/'order.pending'
    folder.mkdir()
    path=folder/'pt.npz'
    with path.open('xb') as buf:
        np.savez(buf,x=x,A=a,O=o,y=y,valid=valid,keys=keys)
    fingerprint=sha256(path)
    write(folder/'manifest.json',dict(plan=PLAN,utc=iso(),rows=n,sha256=fingerprint,
          archived_sha=HISTORICAL_INPUT,bytewise_match=fingerprint==HISTORICAL_INPUT,
          slots_sha256=hashlib.sha256(slots.tobytes()).hexdigest(),overlap=0,
          pt=sha256(PT/'chainmap.json'),pi=sha256(records),workers=workers))
    require(not (CACHE/'order').exists(),'occupied O cache')
    folder.rename(CACHE/'order')
    print(read_json(CACHE/'order/manifest.json'))


if __name__=='__main__':
    protected()
    require(os.environ['CUDA_VISIBLE_DEVICES']=='','O inputs are CPU only')
    prepare()
