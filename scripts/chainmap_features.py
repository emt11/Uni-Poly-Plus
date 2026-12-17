"""Label-free cache jobs for the fixed CHAINMAP experiment.

Each expensive calculation has an exclusive claim. A partial raw record must
be inspected before any continuation. No model loading, labels or fold scores.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import hashlib
import multiprocessing as mp
import os
from pathlib import Path
import time
import numpy as np

from scripts.chainmap_common import (CACHE, DOWN, OUT, PLAN, ROOT, TASKS, headroom, iso,
        protected, read_json, require, sha256, write)
from scripts.chainmap_topology import WIND_DIMS, REL_DIMS, SINGLE_DIMS, relative, winding
from scripts.chainmap_surface import SURF_DIMS, surface
from scripts import chainmap_physics as physics

PATHS={x:CACHE/x for x in ('chains','field','geometry','features')}


def pack(path,**data):
    for k,value in data.items():
        a=np.asarray(value)
        require(a.dtype.kind in 'biufU' and (a.dtype.kind=='U' or np.isfinite(a).all()),'bad packed value '+k)
    with path.open('xb') as stream:
        np.savez(stream,**data)
    return sha256(path)


def load(path,sha,key):
    require(not path.is_symlink() and sha256(path)==sha,'cache integrity '+str(path))
    with np.load(path,allow_pickle=False) as data:
        values={k:data[k] for k in data.files}
    require(values.pop('key').item()==key,'structure identity')
    return values


def initialize(stage,historical):
    if stage=='field':
        physics.prepare_backend()
    else:
        import torch
        torch.set_num_threads(1)
        if stage=='chains':
            from scripts.chainwindow_trimer_audit_downstream import initialize_worker
            initialize_worker(historical)


def chains(key,smi,available):
    from scripts import chainwindow_trimer_audit_downstream as w
    common,ctrl,real,info=winding(smi)
    require(common.shape==(WIND_DIMS[0],) and ctrl.shape==real.shape==(WIND_DIMS[1],),'W shape')
    data=dict(W=common,W0=ctrl,W1=real)
    n=0
    if available:
        _,_,top,mapped=w.mapped_trimer(smi)
        positions=w.frozen_positions(key,smi,mapped,top)
        trimer=w.BASE_READER.get(key).trimer
        numbers,offsets,formal,isotope=[trimer['trimer_'+k].numpy().astype('i8') for k in
            ('atomic_number','ru_offset','formal_charge','isotope')]
        n=len(numbers)
        require(positions.shape==(n,3) and numbers.shape==offsets.shape==formal.shape==isotope.shape==(n,)
                and (int(numbers.sum())-int(formal.sum()))%2==0 and np.isin(offsets,(-1,0,1)).all(),'C0 schema')
        require(np.array_equal(np.flatnonzero(numbers>1),mapped['trimer_atom_index']),'C0 heavy index')
        data.update(xyz=positions.astype('d'),z=numbers,offset=offsets,formal=formal,isotope=isotope,
                    heavy=mapped['trimer_atom_index'],canonical=mapped['canonical_atom_id'],
                    bonds=mapped['physical_bonds'])
    path=PATHS['chains']/(key+'.npz')
    return dict(key=key,available=available,nat=n,W=info,sha256=pack(path,key=key,**data))


def geometric(key,smi,arrays,anchor):
    from scripts.chainwindow_trimer_audit_geometry import CANDIDATE_SEED,P,mapped_trimer,one_start
    from scripts.chain_geometry import radial
    from rdkit import rdBase
    _,_,top,mapped=mapped_trimer(smi)
    idx=arrays['heavy']
    z,offsets,c0=arrays['z'],arrays['offset'],arrays['xyz']
    for arr,k in ((idx,'trimer_atom_index'),(arrays['canonical'],'canonical_atom_id'),(arrays['bonds'],'physical_bonds'),
                  (z[idx],'atomic_number'),(offsets[idx],'ru_offset'),(arrays['isotope'][idx],'isotope')):
        require(np.array_equal(arr,mapped[k]),'heavy atom or periodic identity '+k)
    folder=PATHS['geometry']/key
    folder.mkdir(exist_ok=True)
    views=[c0[idx]]
    counts=[]
    seeds={anchor['seed']}
    for slot in (1,2):
        expect=[[CANDIDATE_SEED(smi,slot*P['max_rounds']+r,k) for k in range(P['num_candidates_per_round'])]
                for r in range(P['max_rounds'])]
        planned={s for group in expect for s in group}
        require(len(planned)==P['max_total_candidates']<=8 and not seeds.intersection(planned),
                'repeat of a historical or extra geometry seed')
        seeds.update(planned)
        path=folder/f'slot{slot}.npz'
        done=path.with_suffix('.json')
        if not done.exists():
            write(folder/f'claim{slot}.json',dict(utc=iso(),pid=os.getpid(),key=key,slot=slot,rdkit=rdBase.rdkitVersion))
            rec,xyz=one_start(smi,key,slot,top,mapped)
            if xyz is not None:
                require(xyz.shape==c0.shape and not np.array_equal(xyz,c0),'geometry shape or duplicate C0')
            pos=xyz[idx] if xyz is not None else np.empty((0,3),'f')
            write(done,dict(key=key,slot=slot,record=rec,sha256=pack(path,key=key,pos=pos),utc=iso()))
        unit=read_json(done)
        require((unit['key'],unit['slot'])==(key,slot),'geometry slot')
        pos=load(path,unit['sha256'],key)['pos']
        rec=unit['record']
        require(rec['candidate_seeds']==expect,'conformer seed schedule')
        candidates=[c for r in (rec.get('diagnostics') or {}).get('rounds',[]) for c in r['candidates']]
        counts.append(len(candidates))
        require(len(candidates)<=8 and bool(len(pos))==(rec['outcome']=='valid'),'geometry attempt')
        if len(pos):
            require(candidates and all(not c['final_valid'] for c in candidates[:-1]) and
                    candidates[-1]['accepted'] and candidates[-1]['seed']==rec['selected_seed'],'first valid identity')
            views.append(pos.astype('d'))
    views=np.stack(views)
    edges=arrays['bonds'][:,:2].astype('i8')
    offsets_heavy=offsets[idx]
    M=radial(z[idx],offsets_heavy,edges.T,views)[1]
    require(np.linalg.norm(M)>0,'missing radial')
    M=M/np.linalg.norm(M)
    h,h0,h1,dh=relative(views,edges,offsets_heavy)
    require(h.shape==(REL_DIMS[0],) and h0.shape==h1.shape==(REL_DIMS[1],),'H shape')
    sp=folder/'surface.npz'
    if not (folder/'surface.json').exists():
        write(folder/'surface_claim.json',dict(utc=iso(),pid=os.getpid(),key=key))
        s,s0,s1,ds=surface(c0,z,offsets,key)
        require(s.shape==(SURF_DIMS[0],) and s0.shape==s1.shape==(SURF_DIMS[1],),'S shape')
        write(folder/'surface.json',dict(sha256=pack(sp,key=key,S=s,S0=s0,S1=s1),diagnostics=ds))
    se=read_json(folder/'surface.json')
    block=load(sp,se['sha256'],key)
    ds=se['diagnostics']
    require(ds['key']==key,'surface key')
    sha=pack(folder/'features.npz',key=key,M=M,H=h,H0=h0,H1=h1,**block)
    write(folder/'done.json',dict(key=key,pid=os.getpid(),utc=iso(),sha256=sha,H=dh,S=ds,
         slots=2,candidates=counts,sources={f.name:sha256(f) for f in folder.glob('*.json')}))
    return 2


def worker(item):
    stage,key,smi,entry=item
    try:
        if stage=='chains':
            return chains(key,smi,entry)
        data=load(PATHS['chains']/(key+'.npz'),entry['sha256'],key)
        require(entry['available'] and entry['nat']==len(data['z']),'ineligible C0')
        folder=PATHS[stage]/key
        done=folder/'done.json'
        if done.exists():
            sealed=read_json(done)
            require(key==sealed['key'] and sealed['sha256']==sha256(folder/('raw.npz' if stage=='field' else
                    'features.npz')),'unverified resumed cache')
            used=sealed['attempted' if stage=='field' else 'slots']
        elif stage=='field':
            used=physics.calculate(folder,key,data['xyz'],data['z'],data['offset'],data['formal'])
        else:
            used=geometric(key,smi,data,entry['anchor'])
        return dict(key=key,used=used,receipt=sha256(done))
    except BaseException as exc:
        raise RuntimeError(f'{stage} {key} {smi}') from exc


def schedule(stage,records,historical):
    workers=int(os.environ['CHAINMAP_CPUS'])-1
    require(1<=workers<=12,'CPU pool size')
    iterator=iter(records)
    active={}
    manifest={}
    last=0
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'),
            initializer=initialize,initargs=(stage,historical)) as pool:
        while len(manifest)<len(records):
            while len(active)<workers and headroom():
                row=next(iterator,None)
                if row is None:
                    break
                active[pool.submit(worker,row)]=row[1]
            if active:
                ready,_=wait(active,timeout=3,return_when=FIRST_COMPLETED)
                for task in ready:
                    key=active.pop(task)
                    row=task.result()
                    require(row['key']==key and key not in manifest,'repeated calculation')
                    manifest[key]=row
            else:
                time.sleep(4)
            if time.time()-last>15 or len(manifest)==len(records):
                rec=dict(utc=iso(),completed=len(manifest),n=len(records),active=len(active),
                         charged=sum(v.get('used',0) for v in manifest.values()),workers=workers)
                write(OUT/(stage+'_progress.json'),rec,replace=True)
                print(stage,rec,flush=True)
                last=time.time()
    return manifest


def inventory():
    require(sha256(CACHE/'rows.json')==read_json(OUT/'prepare.json')['rows'],'input table changed')
    rows=read_json(CACHE/'rows.json')
    unique={}
    for task in TASKS:
        for row in rows[task]:
            k,s,a=row['key'],row['smiles'],row['available']
            require(hashlib.sha256(s.encode()).hexdigest()==k and unique.setdefault(k,(s,a))==(s,a),'structure key')
    require(len(unique)==3654 and sum(a for _,a in unique.values())==3646,'structure inventory')
    return rows,unique


def make(stage):
    _,unique=inventory()
    path=PATHS[stage]
    path.mkdir(exist_ok=stage!='chains')
    historical=Path(read_json(DOWN/'direct_source.json')['geometry_source'])
    require(historical.resolve().is_relative_to(ROOT/'data'),'C0 archive')
    if stage=='chains':
        from scripts.chainwindow_trimer_audit_downstream import history_anchors
        anchors=history_anchors(historical,{k:s for k,(s,a) in unique.items() if a})
        write(path/'anchors.json',anchors)
        records=[(stage,k,s,a) for k,(s,a) in unique.items()]
    else:
        chains_meta=read_json(PATHS['chains']/'manifest.json')
        require(chains_meta['plan']==PLAN and chains_meta['distinguishable']>0,'W audit required')
        entries=chains_meta['entries']
        records=[(stage,k,s,entries[k]) for k,(s,a) in unique.items() if a]
        records.sort(key=lambda x:(-x[3]['nat'],x[1]))
    entries=schedule(stage,records,historical)
    meta=dict(plan=PLAN,stage=stage,utc=iso(),entries=entries)
    if stage=='chains':
        for k,v in anchors.items():
            entries[k]['anchor']=v
        meta.update(distinguishable=sum(r['W']['distinguishable'] for r in entries.values()),
            bottlenecks=dict(Counter(r['W']['min_bottleneck'] for r in entries.values())),
            anchors=sha256(path/'anchors.json'))
        require(meta['distinguishable']>0,'W wholly degenerate')
    else:
        used=sum(r['used'] for r in entries.values())
        require(len(entries)==3646 and 0<used<=(25522 if stage=='field' else 7292),'physical budget')
        meta.update(used=used,chains=sha256(PATHS['chains']/'manifest.json'))
    write(path/'manifest.json',meta)
    print(stage,{k:v for k,v in meta.items() if k!='entries'},flush=True)


def geometry_features(key,available,data,manifests,volume):
    from scripts.chain_geometry import SIZE
    info={'W':manifests['chains'][key]['W']}
    if not available:
        features=dict(M=np.zeros(SIZE),H=np.zeros(REL_DIMS[0]),H0=np.zeros(REL_DIMS[1]),H1=np.zeros(REL_DIMS[1]),
                      S=np.zeros(SURF_DIMS[0]),S0=np.zeros(SURF_DIMS[1]),S1=np.zeros(SURF_DIMS[1]),
                      hasH=False,hasS=False)
        elec,field=physics.descriptors(None,volume)
        return dict(**features,**elec),dict(**info,field=field)
    geo,field=PATHS['geometry']/key,PATHS['field']/key
    for name,p in (('geometry',geo),('field',field)):
        require(sha256(p/'done.json')==manifests[name][key]['receipt'],'raw input receipt')
    rec=read_json(geo/'done.json')
    features=load(geo/'features.npz',rec['sha256'],key)
    features.update(hasH=rec['H']['views']>1,hasS=rec['S']['available'])
    info.update(H=rec['H'],S=rec['S'],candidates=rec['candidates'])
    job=read_json(field/'done.json')
    raw=load(field/'raw.npz',job['sha256'],key)
    require(all(np.array_equal(raw[k],data[k]) for k in ('z','xyz','offset','formal')) and
            np.array_equal(raw['fields'],physics.FIELDS),'field/C0 mismatch')
    elec,info['field']=physics.descriptors(raw,volume)
    return dict(**features,**elec),info


def combine():
    from scripts.chain_features import dense
    from scripts.periodic_readout import periodic_counts,_sparse_counts,_tanimoto
    from scripts.response_axis import sequences,chemical
    from src.training.xc_kernel import fingerprint,generator
    rows,unique=inventory()
    sources={k:sha256(PATHS[k]/'manifest.json') for k in ('chains','field','geometry')}
    manifests={}
    for k in sources:
        m=read_json(PATHS[k]/'manifest.json')
        require(m['plan']==PLAN and m['stage']==k and
                (k=='chains' or m['chains']==sources['chains']),'physical manifest mismatch')
        manifests[k]=m['entries']
    gen=generator()
    by_key={}
    diagnostics={}
    counts={}
    fp={}
    for i,(key,(smi,avail)) in enumerate(unique.items()):
        if i%32==0:
            while not headroom():
                time.sleep(3)
        data=load(PATHS['chains']/(key+'.npz'),manifests['chains'][key]['sha256'],key)
        props=chemical(smi)
        feats,diagnostics[key]=geometry_features(key,avail,data,manifests,props['volume'])
        counts[key]=periodic_counts(smi)
        fp[key]=np.asarray(list(fingerprint(smi,gen)[0]),dtype='f')
        by_key[key]=dict(**feats,**{k:data[k] for k in ('W','W0','W1')},
                         x=dense(counts[key]),O=sequences(smi)[1],
                         **{k:np.asarray(props[k]) for k in ('comp','density','backbone')})
        if i%500==0:
            print('joined',i,iso(),flush=True)
    folder=PATHS['features']
    folder.mkdir()
    matrix={}
    for task in TASKS:
        while not headroom():
            time.sleep(3)
        keys=[r['key'] for r in rows[task]]
        gram=0.
        for group in zip(*(counts[k] for k in keys)):
            vectors=_sparse_counts(group)
            gram=gram+.5*_tanimoto(vectors,vectors)
        bits=np.stack([fp[k] for k in keys]).astype('d')
        dot=bits@bits.T
        n=bits.sum(1)
        t=dot/(n[:,None]+n-dot)
        require(np.allclose(np.diag(t),1.) and np.allclose(np.diag(gram),1.),'invalid similarity')
        values={name:np.stack([by_key[k][name] for k in keys]) for name in by_key[keys[0]]}
        flags=np.array([r['available'] for r in rows[task]])
        require(np.array_equal(np.linalg.norm(values['M'],axis=1)>0,flags),'trimer coverage')
        for name in ('hasH','hasS','ground','valid'):
            require(values[name].dtype==bool and not values[name][~flags].any(),'availability mismatch')
        values['hasC0']=flags
        require(not values['H'][~flags].any() and not values['H'][~values['hasH'],SINGLE_DIMS:].any(),
                'H view mask')
        for name in ('H','S'):
            mask=values['has'+name]
            require(all(not values[name+j][~mask].any() for j in (('0','1') if name=='H' else ('','0','1'))),
                    'unmasked missing feature')
        matrix[task]=pack(folder/f'{task}.npz',keys=keys,gram=gram,fp=t,**values)
        print(task,len(keys),iso(),flush=True)
        del gram,bits,dot,t,values
    dh=[v['H'] for v in diagnostics.values() if 'H' in v]
    ds=[v['S'] for v in diagnostics.values() if 'S' in v]
    stats=dict(W=sum(r['W']['distinguishable'] for r in diagnostics.values()),
               H=sum(r['distinguishable'] for r in dh),
               S=sum(bool(r['real_shuffled_different']) for r in ds),
               H_totals={k:sum(r[k] for r in dh) for k in dh[0]},
               S_totals={k:sum(r.get(k,0) for r in ds) for k in ('pose_count','unique_relative_poses',
                  'effective_poses','positive_complementarity_poses','no_contact_poses','endpoint_first_poses',
                  'endpoint_only_poses','central_first_poses','endpoint_dominant','available')},
               views=dict(Counter(r['views'] for r in dh)),
               candidates=sum(sum(r.get('candidates',[])) for r in diagnostics.values()),
               electronic=dict(Counter(v['field']['reason'] or 'valid' for v in diagnostics.values())))
    require(all(stats[k]>0 for k in 'WHS') and stats['S_totals']['pose_count']<=350016,'degenerate or excess workload')
    write(folder/'diagnostics.json',diagnostics)
    write(folder/'manifest.json',dict(plan=PLAN,time=iso(),matrix=matrix,sources=sources,stats=stats,
          diagnostics=sha256(folder/'diagnostics.json'),rows=sha256(CACHE/'rows.json')))
    write(OUT/'features.json',dict(plan=PLAN,time=iso(),manifest=sha256(folder/'manifest.json'),stats=stats))
    print(stats,flush=True)


if __name__=='__main__':
    protected()
    require(os.environ['CUDA_VISIBLE_DEVICES']=='','physical CPU only')
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=PATHS)
    stage=p.parse_args().stage
    if stage=='features':
        combine()
    else:
        make(stage)
