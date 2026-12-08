"""Materialize HMR r2 descriptors from verified frozen geometries before any residual fitting."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import fcntl
from multiprocessing import get_context
from pathlib import Path
import time

import numpy as np
import torch
from rdkit import Chem
from scripts.opt_prepare_pt import ROOT,headroom
from scripts.path_degree_fold import CACHE
from scripts.prepare_path_degree import SOURCE
from scripts.run_ua3d_base_ptmid_r1 import read,write
from src.dataset import ua3d_hmr_r2 as hmr
from src.dataset.mcl_ph_view import build_trimer_view,centre_mapping
from src.dataset.ua3d_pcgr_recovery_r1 import UnlabelledReader

OUT=ROOT/'results/ua3d_optimization_20261124/27/r1'
RADII={str(z):float(Chem.GetPeriodicTable().GetRvdw(z)) for z in range(1,119)}


def inputs():
    table=read(CACHE/'rows.json')
    source=UnlabelledReader(SOURCE)
    geoms=[]
    mapping={}
    lookup={}
    try:
        for task,records in table.items():
            mapping[task]=[]
            for r in records:
                if r['row']!=len(mapping[task]):
                    raise ValueError('task row mapping order')
                actual=source.get(r['key'])
                if (actual.normalized_smiles,actual.final_geometry_status=='PASS')!=(r['smiles'],r['available']):
                    raise ValueError('Trimer identity/geometry availability')
                index=None
                if r['available']:
                    view=build_trimer_view(actual.trimer)
                    c,_,missing=centre_mapping(actual.topology,actual.trimer,view)
                    z,pos,base,offset,center=[v.numpy() for v in (view.z,view.positions,view.base_id,view.offset,c)]
                    hmr.validate_center(center,z,offset,missing,actual.topology.z.numpy(),base,
                                        actual.topology.canonical_to_trimer_base_atom_id.numpy())
                    hmr.finite(pos)
                    identity=(r['smiles'],pos.tobytes(),z.tobytes(),base.tobytes(),offset.tobytes(),center.tobytes())
                    index=lookup.get(identity)
                    if index is None:
                        index=len(geoms)
                        geoms.append((index,pos.copy(),z.copy(),center.copy()))
                        lookup[identity]=index
                mapping[task].append(dict(**r,surface_index=index))
    finally:
        source.close()
    if sum(len(v) for v in mapping.values())!=5875 or sum(r['surface_index'] is not None for v in mapping.values() for r in v)!=5860:
        raise ValueError('surface source coverage')
    return geoms,mapping


def descriptor(item):
    index,pos,z,center=item
    try:
        surface=hmr.surface(pos,z,center,RADII)
        stat=surface['stat']
        spec=hmr.fixed_descriptor(surface)
        reason='PASS'
    except hmr.Unavailable as e:
        reason=str(e)
        if reason not in hmr.REASONS:
            raise
        stat,spec=np.zeros(16),np.zeros(128)
    if stat.shape!=(16,) or spec.shape!=(128,):
        raise ValueError('HMR descriptor dimensions')
    hmr.finite(stat,spec)
    return index,stat.astype(np.float32),spec.astype(np.float32),reason


def main():
    torch.set_num_threads(1)
    with (OUT/'surface_writer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        dest=OUT/'surface'
        if dest.exists():
            raise FileExistsError(dest)
        # Retain per-structure receipts for verified reuse across engineering retries.
        parts=OUT/'surface_parts'
        parts.mkdir(exist_ok=True)
        geoms,mapping=inputs()
        mapping_path=parts/'source_rows.json'
        if mapping_path.exists():
            if read(mapping_path)!=mapping:
                raise ValueError('source mapping changed on retry')
        else:
            write(mapping_path,mapping)
        reasons=Counter()
        stat=np.empty((len(geoms),16),dtype=np.float32)
        spec=np.empty((len(geoms),128),dtype=np.float32)
        labels=['']*len(geoms)
        pending={}
        todo=[]
        def collect(i,s,v,reason):
            if labels[i] or (reason!='PASS' and reason not in hmr.REASONS):
                raise ValueError('stored surface receipt')
            stat[i],spec[i],labels[i]=s,v,reason
            reasons[reason]+=1
        for item in geoms:
            i=item[0]
            file=parts/f'{i}.npz'
            if file.is_file():
                with np.load(file,allow_pickle=False) as p:
                    collect(i,p['stat'],p['spec'],str(p['reason']))
            else:
                todo.append(item)
        cursor=iter(todo)
        exhausted=False
        with ProcessPoolExecutor(2,mp_context=get_context('spawn')) as pool:
            while pending or not exhausted:
                if headroom():
                    while len(pending)<2 and not exhausted:
                        item=next(cursor,None)
                        if item is None:
                            exhausted=True
                        else:
                            pending[pool.submit(descriptor,item)]=item[0]
                if not pending and not exhausted:
                    time.sleep(5)
                done,_=wait(pending,timeout=5,return_when=FIRST_COMPLETED)
                for future in done:
                    i,s,v,reason=future.result()
                    if pending.pop(future)!=i:
                        raise ValueError('surface worker row identity')
                    tmp=parts/f'{i}.pending.npz'
                    np.savez(tmp,stat=s,spec=v,reason=reason)
                    tmp.rename(parts/f'{i}.npz')
                    collect(i,s,v,reason)
                if done:
                    write(OUT/'surface_progress.json',dict(time=time.time(),completed=sum(reasons.values()),total=len(geoms),reasons=reasons))
        if not all(labels):
            raise ValueError('incomplete geometry inventory')
        result=OUT/f'surface_{time.time_ns()}.pending'
        result.mkdir()
        np.savez(result/'features.npz',stat=stat,spec=spec,reason=np.array(labels))
        write(result/'rows.json',mapping)
        write(result/'metadata.json',dict(status='COMPLETE',rows=5875,geometry=5860,structures=len(geoms),reasons=reasons))
        result.rename(dest)


if __name__=='__main__':
    main()
