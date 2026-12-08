#!/usr/bin/env python3
"""M1 production admission and full fixed query cache; no model forward."""
import concurrent.futures as cf
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import traceback
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.bootstrap_ua3d_pcgr_r1 import OUT,CONFIG,read,write,clock,Stop

def main():
    import numpy as np
    import torch
    from sklearn.preprocessing import StandardScaler
    from src.dataset import ua3d_pcgr_r1 as d
    from src.dataset.ua3m_paperfuse import Data
    from src.modules import ua3d_base_ptstable_r8 as m
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    cfg=read(CONFIG);tasks=cfg['tasks'];cache=ROOT/cfg['input_cache'];surf=ROOT/cfg['surface']
    rows=read(cache/'rows.json');mapping=read(surf/'mapping.json');queue=read(surf/'queue.json')
    if len(mapping)!=5860 or len(queue)!=3646:raise Stop('STOPPED_IDENTITY','source surface inventory')
    byrow={(x['task'],x['row']):x for x in mapping}
    if len(byrow)!=len(mapping):raise Stop('STOPPED_IDENTITY','duplicate surface row')
    complete=read(surf/'complete.json')
    if complete['status']!='COMPLETE' or complete['structures']!=3646:raise Stop('STOPPED_SOURCE','surface incomplete')
    # Normal source admission reads checkpoints but never constructs/forwards a model.
    pt=torch.load(ROOT/cfg['pt'],map_location='cpu',weights_only=False);m.validate_pt(pt,10000,142)
    source=dict(pt=dict(path=cfg['pt'],schema=pt['schema'],seed=pt['seed'],step=pt['step']),heads=[],
                pt_downstream_overlap='重叠状态未核实',overlap_note='No identity-overlap registry located in registered endpoint/cache metadata; no PT deduplication or pool change.',
                labels_read='only current-fold train/validation property rows for scaler',strict_pt_schema=True)
    del pt
    totals=dict(train=0,validation=0,test=0);updates=0;missing=[];cohort={};unique={}
    for task in tasks:
        if len(rows[task])!=d.COUNTS[task]:raise Stop('STOPPED_IDENTITY','full task row count')
        for row in rows[task]:
            key=(task,row['row'])
            if row['available']:
                join=byrow.get(key)
                if not join or join['key']!=row['key'] or join['smiles']!=row['smiles']:raise Stop('STOPPED_IDENTITY','SURF row/key/SMILES join')
                sid=join['structure_id']
                if sid in unique and (unique[sid]['key'],unique[sid]['smiles'])!=(join['key'],join['smiles']):raise Stop('STOPPED_IDENTITY','structure identity collision')
                unique[sid]=join
            else:
                if row['row'] not in d.MISSING[task] or key in byrow:raise Stop('STOPPED_IDENTITY','missing3D changed')
                missing.append(dict(task=task,**row))
        folds=read(ROOT/cfg['split']/f'{task}.json')['folds'];cohort[task]=dict(rows=len(rows[task]),folds={})
        for fold in cfg['folds']:
            entry=folds[fold];roles={k:entry[k+'_indices'] for k in totals}
            all_rows=[r for role in roles.values() for r in role]
            if len(all_rows)!=len(set(all_rows)) or set(all_rows)!=set(range(d.COUNTS[task])):raise Stop('STOPPED_SPLIT','roles do not partition full task')
            for role in totals:totals[role]+=len(roles[role])
            updates+=(len(roles['train'])+23)//24
            ds=Data(task,fold,False,ROOT/cfg['structure'],ROOT/cfg['split'],cache)
            try:
                fitted=StandardScaler().fit(ds.raw_targets[ds.train].reshape(-1,1))
                scaler=dict(mean=fitted.mean_.tolist(),scale=fitted.scale_.tolist(),fit='train',transform='standard')
                write(OUT/f'inputs/scalers/{task}/fold{fold}.json',scaler)
                cohort[task]['folds'][str(fold)]=dict(roles=roles,scaler=scaler,train_indices_local=ds.train,validation_indices_local=ds.validation)
            finally:ds.close()
            hp=ROOT/cfg['heads']/task/f'fold{fold}.pt';h=torch.load(hp,map_location='cpu',weights_only=False)
            if (h.get('plan'),h.get('schema'),h.get('task'),h.get('fold'),h.get('seed'))!=('UA3D-BASE-STABILIZE-20261105-01','ua3d-base-stabilize-head-r1',task,fold,20261025+100*tasks.index(task)+fold):
                raise Stop('STOPPED_SOURCE','registered HEAD schema')
            if any(v.dtype!=torch.float32 or not torch.isfinite(v).all() for v in h['state_dict'].values()):raise Stop('STOPPED_SOURCE','HEAD dtype/finite')
            source['heads'].append(dict(path=str(hp),task=task,fold=fold,schema=h['schema'],seed=h['seed']))
            print('admitted',task,fold,flush=True)
    if totals!=dict(train=18786,validation=4714,test=5875) or updates!=800 or len(missing)!=15:
        raise Stop('STOPPED_COHORT','expected full cohort/update inventory')
    if len(unique)!=3646 or [x['id'] for x in queue]!=list(unique):
        # Mapping traversal freezes the same first-occurrence source order.
        if set(x['id'] for x in queue)!=set(unique):raise Stop('STOPPED_IDENTITY','structure registry inventory')
    write(OUT/'source_registry.json',source);write(OUT/'inputs/cohort.json',dict(records=5875,missing_3d=15,missing=missing,roles=totals,updates_per_epoch_35=updates,tasks=cohort))
    write(OUT/'geometry/mapping.json',mapping)
    registry=[dict(**x,smiles=unique[x['id']]['smiles'],source_geometry=str(surf/'structures'/x['id']/'geometry.npz'),rng_child=i) for i,x in enumerate(queue)]
    write(OUT/'geometry/query_manifest.json',dict(schema=d.SCHEMA,registry=registry,seed=20261111,queries=dict(read=256,train=1536,geometry_validation=512),
        query_selection='epoch cyclic six balanced train blocks; validation fixed first balanced half',labels_read=False,source_surface=str(surf)))
    radii=read(surf/'radii.json')['radii'];attempts=completed=0;failure=None;started=time.time();active={};iterator=iter(enumerate(registry))
    write(OUT/'geometry/consumption.json',dict(attempts=0,complete=0))
    context=mp.get_context('spawn');pool=cf.ProcessPoolExecutor(max_workers=8,mp_context=context)
    processes=[]
    try:
        while True:
            while len(active)<8 and failure is None:
                if (OUT/'STOP.json').exists():failure=Stop('STOPPED_REQUEST','outer stop');break
                if time.time()>=clock()['prepare_deadline_unix']:failure=Stop('STOPPED_CLOCK','prepare deadline');break
                item=next(iterator,None)
                if item is None:break
                i,entry=item;attempts+=1
                if attempts>3662:raise Stop('STOPPED_BUDGET','geometry attempts')
                active[pool.submit(d.prepare_structure,entry,str(OUT/'geometry/structures'),str(surf),str(ROOT/cfg['structure']),radii,i,clock()['prepare_deadline_unix'])]=entry['id']
                write(OUT/'geometry/consumption.json',dict(attempts=attempts,complete=completed))
            if not active:break
            done,_=cf.wait(active,timeout=1,return_when=cf.FIRST_COMPLETED)
            for future in done:
                sid=active.pop(future)
                try:
                    value=future.result();completed+=1
                    print('query',sid,completed,'/3646',round(value['seconds'],3),'seconds',flush=True)
                except BaseException as exc:
                    if failure is None:
                        failure=exc;write(OUT/'geometry/first_failure.json',dict(structure_id=sid,error=repr(exc),traceback=traceback.format_exc(),time_unix=time.time()))
            write(OUT/'geometry/consumption.json',dict(attempts=attempts,complete=completed))
            write(OUT/'geometry/progress.json',dict(complete=completed,total=3646,active=list(active.values()),seconds=time.time()-started,stopped_admission=failure is not None))
        processes=list(pool._processes.values())
    finally:
        if not processes and pool._processes:processes=list(pool._processes.values())
        pool.shutdown(wait=True,cancel_futures=False)
        write(OUT/'exits/geometry_pool.json',dict(processes=[dict(pid=p.pid,exit=p.exitcode) for p in processes],receipt='ProcessPool shutdown(wait=True), multiprocessing Process.exitcode'))
    if failure:raise failure
    if completed!=3646:raise Stop('STOPPED_CACHE_INCOMPLETE','query inventory')
    total_bytes=sum((OUT/'geometry/structures'/e['id']/'query.npz').stat().st_size for e in registry)
    if total_bytes>cfg['limits']['cache_bytes']:raise Stop('STOPPED_BUDGET','cache16GiB')
    write(OUT/'geometry/complete.json',dict(status='COMPLETE',structures=completed,attempts=attempts,records=5875,available=5860,missing_3d=15,seconds=time.time()-started,bytes=total_bytes,labels_read=False))

if __name__=='__main__':
    try:main()
    except BaseException:
        write(OUT/'prepare_failure.json',dict(traceback=traceback.format_exc(),time_unix=time.time()))
        raise
