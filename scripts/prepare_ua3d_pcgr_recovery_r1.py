#!/usr/bin/env python3
"""Normal R0 production: frozen-source materialization, mesh/query and new init."""
import concurrent.futures as cf
import importlib.metadata
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import sqlite3
import sys
import time
import traceback
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.bootstrap_ua3d_pcgr_recovery_r1 import ASSET,OUT,CONFIG,PLAN,read,write,check_clock,clock,Stop

def main():
    import lmdb
    import numpy as np
    import torch
    from rdkit import Chem
    from src.dataset import ua3d_pcgr_recovery_r1 as d
    torch.set_num_threads(1);torch.set_num_interop_threads(1);cfg=read(CONFIG)
    versions={k:platform.python_version() if k=='python' else importlib.metadata.version(k) for k in cfg['versions']}
    if versions!=cfg['versions']:raise Stop('STOPPED_ENVIRONMENT',str(versions))
    write(ASSET/'environment.json',dict(versions=versions,argv=sys.argv,global_packages_unchanged=True))
    check_clock('R0');ptroot=ASSET/'pt_templates';ptroot.mkdir(exist_ok=True);inputs=ASSET/'inputs';inputs.mkdir(exist_ok=True)
    poolrows=[];excluded=[];raw_train=0
    db=sqlite3.connect((ROOT/cfg['geometry_registry']).resolve().as_uri()+'?mode=ro',uri=True)
    statuses=dict(db.execute('SELECT sample_key,final_status FROM rows'));db.close()
    for line in (ROOT/cfg['pi1m']/'records.jsonl').open():
        r=json.loads(line)
        if r['pretrain_role']!='train':continue
        raw_train+=1;status=statuses.get(r['sample_key'])
        if status is None:raise Stop('STOPPED_IDENTITY','PT geometry registry missing key')
        entry=dict(source_index=r['source_index'],key=r['sample_key'],smiles=r['normalized_smiles'],available=status=='PASS')
        if entry['available']:poolrows.append(entry)
        else:excluded.append(dict(**entry,reason=status))
    del statuses
    if raw_train!=911391 or len(poolrows)!=910756 or len(excluded)!=635 or len({r['key'] for r in poolrows})!=910756:raise Stop('STOPPED_IDENTITY','PT role/pool inventory')
    np.save(ptroot/'keys.npy',np.array([bytes.fromhex(e['key']) for e in poolrows],dtype='V32'),allow_pickle=False)
    np.save(ptroot/'source_rows.npy',np.array([e['source_index'] for e in poolrows],np.int64),allow_pickle=False)
    np.save(ptroot/'eligible_logical.npy',np.arange(910756,dtype=np.int64),allow_pickle=False)
    write(ptroot/'registry.json',dict(plan=PLAN,raw_train=raw_train,eligible=910756,excluded=excluded,order='source_index ascending then existing PASS filter',new_source=True,old_binary_equivalence_verified=False))
    rows={};down=[];unique={};mapping=[]
    for task in cfg['tasks']:
        entries=[]
        for line in (ROOT/cfg['structure']/f'{task}.jsonl').open():
            # Explicit metadata projection; property values are never accessed or retained.
            raw=json.loads(line);e=dict(task=task,row=int(raw['original_row']),key=raw['sample_key'],smiles=raw['normalized_smiles'],available=raw['geometry_status']=='PASS')
            if e['available']!=(e['row'] not in d.MISSING[task]):raise Stop('STOPPED_IDENTITY','missing3D inventory')
            entries.append(dict(e,cache_key=f'{task}:{e["row"]}'));down.append(e)
            if e['available']:
                if e['key'] not in unique:unique[e['key']]=dict(id=f's{len(unique):05d}',key=e['key'],smiles=e['smiles'])
                elif unique[e['key']]['smiles']!=e['smiles']:raise Stop('STOPPED_IDENTITY','same key different normalized identity')
                mapping.append(dict(task=task,row=e['row'],key=e['key'],smiles=e['smiles'],structure_id=unique[e['key']]['id']))
        if len(entries)!=d.COUNTS[task] or [e['row'] for e in entries]!=list(range(d.COUNTS[task])):raise Stop('STOPPED_IDENTITY','full task row inventory')
        rows[task]=entries
    if len(down)!=5875 or sum(not r['available'] for r in down)!=15 or len(unique)!=3646:raise Stop('STOPPED_IDENTITY','downstream/structure inventory')
    write(inputs/'rows.json',rows);write(ASSET/'geometry/mapping.json',mapping)
    registry=list(unique.values());write(ASSET/'surface/registry.json',registry)
    ptkeys={e['key'] for e in poolrows};overlap=[dict(key=e['key'],smiles=e['smiles']) for e in unique.values() if e['key'] in ptkeys]
    shared_smiles=sorted({e['smiles'] for e in poolrows}&{e['smiles'] for e in down})
    write(ASSET/'source_registry.json',dict(plan=PLAN,pt_pool=910756,downstream_rows=5875,missing_3d=15,structures=3646,pt_downstream_overlap=dict(effective_3d_structures=len(overlap),identities=overlap,
        normalized_smiles_overlap=len(shared_smiles),normalized_smiles_identities=shared_smiles,normalized_smiles_checked_before_FT=True,normalized_smiles_report_delayed_after_R0=False),
        overlap_policy='reported, not removed; no independent inductive claim',source=str(ROOT/cfg['structure']),pi1m=str(ROOT/cfg['pi1m']),no_new_coordinates=True))
    del ptkeys
    context=mp.get_context('spawn');counters=context.Array('q',2);base=read(ASSET/'production/consumption.json') if (ASSET/'production/consumption.json').exists() else dict(fp_attempts=0,template_attempts=0)
    def record_production():
        with counters.get_lock():a,b=counters[:]
        value=dict(fp_attempts=base['fp_attempts']+a,template_attempts=base['template_attempts']+b)
        write(ASSET/'production/consumption.json',value)
        if max(value.values())>920000:raise Stop('STOPPED_BUDGET','FP/template attempts')
    fp_root=ASSET/'fp';fp_root.mkdir(exist_ok=True);fpdb=lmdb.open(str(fp_root/'bits.lmdb'),map_size=2*1024**3,max_readers=128)
    try:
        for kind,entries,output,db_name,source in [('pt',poolrows,ptroot,'templates.lmdb',cfg['pi1m']),('down',down,inputs,'graphs.lmdb',cfg['structure'])]:
            meta=output/'metadata.json'
            if meta.exists() and read(meta).get('status')=='COMPLETE':continue
            env=lmdb.open(str(output/db_name),map_size=(128 if kind=='pt' else 16)*1024**3,max_readers=128)
            try:
                with env.begin() as txn:
                    pending=[e for e in entries if txn.get(bytes.fromhex(e['key']) if kind=='pt' else f'{e["task"]}:{e["row"]}'.encode()) is None]
                iterator=iter([pending[i:i+64] for i in range(0,len(pending),64)]);active={};failure=None;complete=len(entries)-len(pending)
                # Owner, prepare and resource_tracker occupy three of the total eight processes.
                pool=cf.ProcessPoolExecutor(max_workers=cfg['cache_workers'],mp_context=context,initializer=d.build_initializer,initargs=(str(ROOT/source),counters))
                processes=[]
                try:
                    while True:
                        check_clock('R0')
                        while len(active)<16 and failure is None:
                            chunk=next(iterator,None)
                            if chunk is None:break
                            active[pool.submit(d.build_chunk,chunk,kind)]=chunk[0].get('source_index',chunk[0].get('row'))
                        if not active:break
                        done,_=cf.wait(active,timeout=1,return_when=cf.FIRST_COMPLETED)
                        for future in done:
                            first=active.pop(future)
                            try:
                                batch=future.result()
                                with env.begin(write=True) as txn,fpdb.begin(write=True) as fptxn:
                                    for e,payload,bits in batch:
                                        key=bytes.fromhex(e['key']) if kind=='pt' else f'{e["task"]}:{e["row"]}'.encode()
                                        if not txn.put(key,payload,overwrite=False):raise Stop('STOPPED_WRITER','materialized key already occupied')
                                        previous=fptxn.get(e['key'].encode())
                                        if previous is not None and previous!=bits:raise Stop('STOPPED_IDENTITY','same structure FP differs')
                                        if previous is None:fptxn.put(e['key'].encode(),bits)
                                complete+=len(batch)
                                if complete%4096==0 or complete==len(entries):print('materialized',kind,complete,'/',len(entries),flush=True)
                            except BaseException as exc:
                                if failure is None:
                                    failure=exc;write(ASSET/f'production/{kind}_failure_{time.time_ns()}.json',dict(first_row=first,traceback=traceback.format_exc()))
                        record_production();write(ASSET/'production/progress.json',dict(kind=kind,complete=complete,total=len(entries),active=len(active),stopped_admission=failure is not None,time_unix=time.time()))
                    processes=list(pool._processes.values())
                finally:
                    if not processes and pool._processes:processes=list(pool._processes.values())
                    pool.shutdown(wait=True);record_production()
                    write(OUT/f'exits/materialize_{kind}_{time.time_ns()}.json',dict(processes=[dict(pid=p.pid,exit=p.exitcode) for p in processes],receipt='ProcessPool.shutdown wait; Process.exitcode'))
                if failure:raise failure
                if complete!=len(entries) or env.stat()['entries']!=len(entries):raise Stop('STOPPED_INCOMPLETE','materialized coverage')
                env.sync()
                write(meta,dict(plan=PLAN,schema='ua3d-pcgr-recovery-pt-input-r1' if kind=='pt' else d.raw.CACHE_SCHEMA,status='COMPLETE',records=len(entries),geometry_available=5860 if kind=='down' else 910756,geometry_missing=15 if kind=='down' else 0,labels_cached=False))
            finally:env.close()
    finally:fpdb.sync();fpdb.close();record_production()
    # Complete immutable 3D registry is generated only from frozen coordinates.
    if not (ASSET/'geometry/complete.json').exists():
        radii={str(z):float(Chem.GetPeriodicTable().GetRvdw(z)) for z in range(1,119)}
        write(ASSET/'surface/radii.json',dict(radii=radii,probe=0))
        shared=context.Array('q',2);old=read(ASSET/'surface/consumption.json') if (ASSET/'surface/consumption.json').exists() else dict(mesh_attempts=0,geometry_attempts=0,geometry_current_complete=0)
        previous=read(ASSET/'geometry/canonical.json')['paths'] if (ASSET/'geometry/canonical.json').exists() else {}
        paths={}
        for entry in registry:
            target=Path(previous.get(entry['id'],str(ASSET/'geometry/structures'/entry['id']/'query.npz')))
            if target.parent.exists() and not target.exists():
                revision=os.environ.get('PCGR_CACHE_REVISION')
                if not revision:raise Stop('STOPPED_ENGINEERING','explicit isolated query repair revision required')
                target=ASSET/'geometry/repairs'/revision/'structures'/entry['id']/'query.npz'
                if target.parent.exists():raise Stop('STOPPED_WRITER','query repair destination already occupied')
            paths[entry['id']]=str(target);entry['query_root']=str(target.parent.parent)
        write(ASSET/'geometry/canonical.json',dict(paths=paths,source_identity='new frozen structure registry',no_fallback=True))
        completed=sum(Path(p).exists() for p in paths.values());iterator=iter(enumerate(registry));active={};failure=None
        pool=cf.ProcessPoolExecutor(max_workers=cfg['cache_workers'],mp_context=context,initializer=d.mesh_initializer,initargs=(shared,));processes=[]
        try:
            while True:
                check_clock('R0')
                while len(active)<8 and failure is None:
                    item=next(iterator,None)
                    if item is None:break
                    i,entry=item
                    if Path(paths[entry['id']]).exists():continue
                    active[pool.submit(d.mesh_query_worker,entry,str(ASSET),str(ROOT/cfg['structure']),radii,i,clock()['prepare_deadline_unix'])]=entry['id']
                if not active:break
                done,_=cf.wait(active,timeout=1,return_when=cf.FIRST_COMPLETED)
                for future in done:
                    sid=active.pop(future)
                    try:r=future.result();completed+=1;print('mesh/query',sid,completed,'/3646',r['seconds'],flush=True)
                    except BaseException as exc:
                        if failure is None:failure=exc;write(ASSET/f'surface/failure_{time.time_ns()}.json',dict(structure_id=sid,traceback=traceback.format_exc()))
                with shared.get_lock():a,b=shared[:]
                v=dict(mesh_attempts=old['mesh_attempts']+a,geometry_attempts=old['geometry_attempts']+b,geometry_current_complete=completed)
                write(ASSET/'surface/consumption.json',v)
                if v['mesh_attempts']>3662 or v['geometry_attempts']+3646>7308:raise Stop('STOPPED_BUDGET','mesh/query attempts')
            processes=list(pool._processes.values())
        finally:
            if not processes and pool._processes:processes=list(pool._processes.values())
            pool.shutdown(wait=True)
            with shared.get_lock():a,b=shared[:]
            write(ASSET/'surface/consumption.json',dict(mesh_attempts=old['mesh_attempts']+a,geometry_attempts=old['geometry_attempts']+b,geometry_current_complete=completed))
            write(OUT/f'exits/mesh_pool_{time.time_ns()}.json',dict(processes=[dict(pid=p.pid,exit=p.exitcode) for p in processes],receipt='ProcessPool shutdown wait; Process.exitcode'))
        if failure:raise failure
        if completed!=3646:raise Stop('STOPPED_INCOMPLETE','mesh/query coverage')
        write(ASSET/'geometry/complete.json',dict(status='COMPLETE',structures=3646,queries_per_structure=2304))
        write(ASSET/'geometry/query_manifest.json',dict(schema=d.SCHEMA,registry=registry,seed=20261111,queries=dict(read=256,train=1536,geometry_validation=512),source_surface=str(ASSET/'surface'),labels_read=False))
    # Source/scaler admission has no model forward and reads current-fold train/val only.
    from sklearn.preprocessing import StandardScaler
    totals=dict(train=0,validation=0,test=0);units={};updates=0
    for task in cfg['tasks']:
        folds=read(ROOT/cfg['split']/f'{task}.json')['folds']
        for fold,entry in enumerate(folds):
            check_clock('R0');roles={k:entry[k+'_indices'] for k in totals}
            if sum(map(len,roles.values()))!=len(set().union(*map(set,roles.values()))) or sum(map(len,roles.values()))!=d.COUNTS[task]:raise Stop('STOPPED_SPLIT','partition')
            for k in totals:totals[k]+=len(roles[k])
            updates+=(len(roles['train'])+23)//24
            ds=d.Data(task,fold,ROOT/cfg['structure'],ROOT/cfg['split'],inputs,ASSET/'geometry/structures',mapping,'B0_MATCH')
            try:
                s=StandardScaler().fit(ds.raw_targets[ds.train].reshape(-1,1));scaler=dict(mean=s.mean_.tolist(),scale=s.scale_.tolist(),fit='train',transform='standard')
                write(ASSET/f'inputs/scalers/{task}/fold{fold}.json',scaler)
                units[f'{task}/{fold}']=dict(roles=roles,scaler=scaler)
            finally:ds.close()
    if totals!=dict(train=18786,validation=4714,test=5875) or updates!=800:raise Stop('STOPPED_SPLIT','nominal update/role budget')
    write(ASSET/'inputs/cohort.json',dict(records=5875,missing_3d=15,roles=totals,units=units,updates_per_epoch_35=updates))
    from src.modules import ua3d_base_ptstable_r1 as source
    if not (ASSET/'initialization/step0_142.pt').exists():
        value,fusion,rng=source.fresh_factory(142)
        p=ASSET/'initialization/step0_142.pt';p.parent.mkdir(exist_ok=True)
        torch.save(dict(plan=PLAN,schema='ua3d-pcgr-recovery-initial-r1',step=0,seed=142,config=source.CONFIG,state_dict=value,ft_fusion_state=fusion,factory_rng=rng,seed_fields=source.seed_fields(142)),p)
    for index,task in enumerate(cfg['tasks']):
        for fold in range(5):
            p=ASSET/f'initialization/heads/{task}/fold{fold}.pt'
            if p.exists():continue
            seed=20261025+100*index+fold
            with torch.random.fork_rng(devices=[]):torch.default_generator.manual_seed(seed);head=source.native.property_head(.1)
            p.parent.mkdir(parents=True,exist_ok=True);torch.save(dict(plan=PLAN,schema='ua3d-pcgr-recovery-head-r1',task=task,fold=fold,seed=seed,state_dict=source.clone_tree(head.state_dict())),p)
    write(ASSET/'complete.json',dict(plan=PLAN,status='COMPLETE',PT_pool=910756,downstream=5875,missing_3d=15,structures=3646,heads=35,new_conformers=0,model_forwards=0,time_unix=time.time()))

if __name__=='__main__':
    try:main()
    except BaseException:
        write(OUT/f'failures/prepare-{time.time_ns()}.json',dict(traceback=traceback.format_exc()));raise
