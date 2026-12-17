"""Restore the two ADD256 structural caches from the original read-only stores."""
import hashlib
import os
import sqlite3
import time
from pathlib import Path

from scripts.chainmap_common import (CACHE, ROOT, DOWN, FT, OUT, PI, PT, PLAN, read_json,
    TASKS, FOLDS, write, require, sha256, headroom, protected, iso)


def inventory():
    from scripts.ph_stability_eval import load_cohort
    cohort, inputs = load_cohort(ROOT)
    rows, splits, unique = {}, {}, {}
    for task in TASKS:
        group = cohort[task]
        rows[task] = []
        for i, r in enumerate(group['rows']):
            key = r['sample_key']
            smi = r['normalized_smiles']
            avail = r['geometry_status']=='PASS'
            require(hashlib.sha256(smi.encode()).hexdigest()==key,'invalid normalized identity')
            require(unique.setdefault(key,(smi,avail))==(smi,avail),'multitask structure mismatch')
            rows[task].append(dict(task=task,row=i,smiles=smi,key=key,cache_key=f'{task}:{i}',available=avail))
        for fold in FOLDS:
            split = group['folds'][fold]
            splits[f'{task}/{fold}']=split
            train = {rows[task][j]['key'] for j in split['train']+split['validation']}
            require(not train.intersection(rows[task][j]['key'] for j in split['test']),'same-key leakage')
    require(len(unique)==3654 and sum(v[1] for v in unique.values())==3646,'structure inventory')
    require(sum((len(s['train'])+23)//24 for s in splits.values())==800,'FT update count')
    for path in [PI/'direct_source.json', PI/'records.jsonl', DOWN/'data.lmdb/data.mdb']:
        inputs[str(path.relative_to(ROOT))]=sha256(path)
    for path in (PI,DOWN):
        require(read_json(path/'direct_source.json')['conclusion']=='PASS' and (path/'.frozen').is_file(),
                'unfrozen structure data')
    meta=dict(plan=PLAN, checked=iso(),files=inputs,splits=splits,
              unique=len(unique),n_train=sum(len(s['train']) for s in splits.values()),
              n_validation=sum(len(s['validation']) for s in splits.values()),n_test=5875,
              missing_3d=15, geometry_keys=3646)
    if not (CACHE/'rows.json').exists():
        write(CACHE/'rows.json',rows)
    require(read_json(CACHE/'rows.json')==rows,'changed downstream cohort')
    if not (OUT/'inputs.json').exists():
        write(OUT/'inputs.json',meta)
    else:
        before = read_json(OUT/'inputs.json')
        require(before['files']==inputs and before['splits']==splits,'changed inputs')
    print('inventory', {k:v for k,v in meta.items() if k not in ('splits','files')},flush=True)
    return rows


def registry():
    """Use immutable SQLite semantics to avoid touching source shm and wal."""
    import json
    path = ROOT/'data/processed/mcl_ph_next_20260929/pi1m_geometry_full.staging/rows.sqlite'
    wal=Path(str(path)+'-wal')
    require(not wal.exists() or wal.stat().st_size==0,'unsealed SQLite source')
    with sqlite3.connect(path.as_uri()+'?mode=ro&immutable=1',uri=True) as db:
        statuses=dict(db.execute('SELECT sample_key, final_status FROM rows'))
    down={r['key'] for group in read_json(CACHE/'rows.json').values() for r in group}
    pool, excluded, last, overlap = [], [], -1, []
    with (PI/'records.jsonl').open() as f:
        for line in f:
            d=json.loads(line)
            if d['pretrain_role']!='train':
                continue
            i,k,smi=d['source_index'],d['sample_key'],d['normalized_smiles']
            require(i>last and k==hashlib.sha256(smi.encode()).hexdigest(),'PT source row/key mismatch')
            last=i
            if statuses[k]=='PASS':
                pool.append(dict(source_index=i,key=k,smiles=smi,available=True))
                if k in down:
                    overlap.append(k)
            else:
                excluded.append(dict(source_index=i,key=k,status=statuses[k]))
    require((len(pool),len(excluded),len({item['key'] for item in pool}))==(910756,635,910756),'PT pool')
    if not (OUT/'pt_overlap.json').exists():
        write(OUT/'pt_overlap.json',dict(keys=overlap,raw_train=911391,eligible=len(pool),rows_excluded=len(excluded)))
    print('PI1M qualified',len(pool),'downstream key overlap',len(overlap),flush=True)
    return pool,excluded


def prepare_pt():
    from scripts import opt_prepare_pt as builder
    builder.RUN = CACHE
    builder.registry = registry
    builder.headroom = headroom
    builder.WORKERS = int(os.environ['CHAINMAP_CPUS'])
    builder.run()
    meta=read_json(PT/'metadata.json')
    require(meta['records']==910756 and meta['status']=='COMPLETE','invalid PT cache')
    write(PT/'chainmap.json',dict(plan=PLAN,time=iso(),materializer=sha256(Path(builder.__file__)),
          compatibility_schema=meta['plan'],sha256={s:sha256(PT/s) for s in
          ('keys.npy','source_rows.npy','metadata.json','templates.lmdb/data.mdb')}))


def prepare_down(rows):
    import lmdb
    import multiprocessing as mp
    from src.dataset import ua3d_pcgr_recovery_r1 as builder
    temp=CACHE/'inputs.pending'
    temp.mkdir(exist_ok=True)
    entries=[r for t in TASKS for r in rows[t]]
    with lmdb.open(str(temp/'graphs.lmdb'),map_size=8*2**30,max_readers=128) as env:
        with env.begin() as tx:
            pending=[e for e in entries if tx.get(e['cache_key'].encode()) is None]
        counts=mp.get_context('spawn').Array('q',2)
        builder.build_initializer(str(DOWN),counts)
        for start in range(0,len(pending),32):
            while not headroom():
                time.sleep(5)
            with env.begin(write=True) as tx:
                for e,payload,_ in builder.build_chunk(pending[start:start+32],'down'):
                    require(tx.put(e['cache_key'].encode(),payload,overwrite=False),'duplicate downstream row')
        require(env.stat()['entries']==5875,'downstream row count')
        env.sync()
    write(temp/'rows.json',rows,replace=True)
    write(temp/'metadata.json',dict(schema=builder.raw.CACHE_SCHEMA,plan=builder.PLAN,producer=PLAN,
        status='COMPLETE',records=5875,geometry_available=5860,geometry_missing=15,labels_cached=False,
        sha256=sha256(temp/'graphs.lmdb/data.mdb')),replace=True)
    check=builder.InputCache(temp)
    try:
        for e in entries:
            item=check.get(e['task'],e['row'],e['key'],e['smiles'])
            require(item['available']==e['available'],'C0 flag mismatch')
            check.memory.clear()
    finally:
        check.close()
    temp.rename(FT)


if __name__=='__main__':
    protected()
    require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
    rows=inventory()
    if not (PT/'chainmap.json').exists():
        prepare_pt()
    if not FT.exists():
        prepare_down(rows)
    write(OUT/'prepare.json',dict(plan=PLAN,tm=iso(),pt=sha256(PT/'chainmap.json'),down=sha256(FT/'metadata.json'),
          rows=sha256(CACHE/'rows.json'),inputs=sha256(OUT/'inputs.json')))
