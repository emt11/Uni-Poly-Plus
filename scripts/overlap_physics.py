"""One immutable claim per (key, setting, fragment), including failed calls."""
import os
import time
import json
import numpy as np
from scripts import chainmap_physics as ph
from scripts.overlap_common import C, DATA, checked, read, write, append, require, sha256, iso
from scripts.overlap_fragment import mapped, crop, axis_counts, Unsupported

SETTINGS={'main':(.0005,0.,'MLR'),'cap':(.0005,.03,'MLR'),'half':(.00025,0.,'MLRT')}


def projection(a,e):
    require(a.shape==(3,3) and e.shape==(3,) and np.linalg.norm(e)>=1e-8,'projection shape')
    e=e/np.linalg.norm(e)
    parallel=e@((a+a.T)/2)@e
    v=np.array([parallel,(np.trace(a)-parallel)/2])
    require(np.isfinite(v).all(),'nonfinite projection')
    return v


def descriptors(v,n,z):
    m,l,r,t=(np.asarray(v[k],dtype=float) for k in 'MLRT')
    l,r=sorted([l,r],key=tuple)
    require(n>0 and z>0,'empty center')
    return dict(D=((t-l-r+m)/n).tolist(),S=((t+l+r+m)/(8*n)).tolist(),
        Raw=(np.concatenate([t,m,l,r])/n).tolist(),T=(t/(3*n)).tolist(),N=np.log1p([n,z]).tolist())


def evaluate(raw,field,e):
    require(np.array_equal(raw['fields'],ph.FIELDS*(field/ph.FIELD)),'field ordering')
    for j in range(7):
        if f'{j}_energy' not in raw:
            raise Unsupported('field nonconvergence')
        ph.validate({k:raw[f'{j}_{k}'] for k in ('charges','energy','dipole')},len(raw['z']),raw['formal'].sum())
    energy=np.array([raw[f'{j}_energy'] for j in range(7)])
    dipoles=np.stack([raw[f'{j}_dipole'] for j in range(7)])
    # Rescale field differences only to use the same diagnostics at half field.
    ratio=ph.FIELD/field
    a,eig,diag=ph.response_tensor((energy-energy[0])*ratio**2,(dipoles-dipoles[0])*ratio)
    diag['conservation']=float(max(abs(raw[f'{j}_charges'].sum()-raw['formal'].sum()) for j in range(7)))
    valid=min(eig)>0 and diag['skew']<=.1 and diag['curvature']<=.1
    return dict(valid=bool(valid),diagnostics=diag,v=projection(a,e).tolist() if valid else None)


def coordinates(xyz):
    return np.ascontiguousarray((xyz-xyz.mean(0))/ph.BOHR,dtype=float)


def compute(folder,key,inputs,field,e):
    from tblite.exceptions import TBLiteRuntimeError
    z,xyz,formal,meta=inputs
    folder.mkdir()
    start=time.time()
    write(folder/'input.json',dict(**meta,key=key,field=field,pid=os.getpid(),start=start,
        backend='tblite 0.8.0 GFN2-xTB',accuracy=.05,max_iter=300,uhf=0,blas=ph.BLAS_SHA))
    raw=dict(key=key,z=z,xyz=xyz,formal=formal,fields=ph.FIELDS*(field/ph.FIELD))
    zero=None
    failed={}
    calls=folder/'calls.jsonl'
    for j,f in enumerate(raw['fields']):
        calc,ptr=ph.calculator(z,coordinates(xyz),meta['charge'],f)
        append(calls,dict(event='start',call=j,field=f.tolist(),utc=iso(),pid=os.getpid()))
        try:
            res=calc.singlepoint(res=zero,copy=True)
        except TBLiteRuntimeError as err:
            if 'converg' not in str(err).lower() or 'nan' in str(err).lower():
                raise
            failed[str(j)]=str(err)
            append(calls,dict(event='nonconvergence',call=j,utc=iso(),reason=str(err)))
            if j==0:
                break
            continue
        values={s:np.asarray(res.get(s),dtype=np.float64) for s in ('charges','dipole','energy')}
        if j==0:
            zero=res
            values.update(orb=res.get('orbital-energies'),occ=res.get('orbital-occupations'))
        ph.validate(values,len(z),meta['charge'])
        raw.update({f'{j}_{k}':v for k,v in values.items()})
        append(calls,dict(event='return',call=j,utc=iso()))
    with (folder/'raw.npz').open('xb') as stream:
        np.savez(stream,**raw)
    result=dict(valid=False,v=None) if failed else evaluate(raw,field,e)
    events=[json.loads(line) for line in calls.read_text().splitlines()]
    require([i['call'] for i in events[::2]]==list(range(j+1)) and len(events)==2*(j+1),'call journal')
    rec=dict(**result,reason='' if result['valid'] else ('nonconvergence' if failed else 'field consistency'),
        failures=failed,calls=j+1,seconds=time.time()-start,sha256=sha256(folder/'raw.npz'),
        inputs=sha256(folder/'input.json'),journal=sha256(calls),meta=meta)
    write(folder/'done.json',rec)
    return rec


def original(key,chain,receipt,e):
    folder=C/'field'/key
    done=read(checked(folder/'done.json',receipt))
    with np.load(checked(folder/'raw.npz',done['sha256'])) as raw:
        require(str(raw['key'])==key and all(np.array_equal(chain[k],raw[k])
                for k in ('xyz','z','formal','offset')),'historical trimer')
        out=evaluate(dict(raw),ph.FIELD,e)
        require(out['valid'],'invalid original T')
    return dict(**out,sha256=done['sha256'],calls=0)


def process(key,item,pilot,chain_sha,receipt):
    folder=DATA/key
    folder.mkdir()
    start=time.process_time()
    rec=dict(key=key,pid=os.getpid(),utc=iso(),chain=chain_sha,states={},calls=0)
    try:
        with np.load(checked(C/'chains'/(key+'.npz'),chain_sha)) as source:
            chain=dict(source)
        require(str(chain['key'])==key,'chain identity')
        graph=mapped(item['smiles'],chain)
        e,n,z=axis_counts(chain)
        require(n==item['n'],'central heavy count')
        rec.update(axis=e.tolist(),n=n,z=z)
        trimer=original(key,chain,receipt,e)
        for setting,(field,shift,names) in SETTINGS.items():
            if not pilot and setting!='main':
                continue
            inputs={k:crop(chain,graph,k,shift) for k in names}
            pieces={} if setting=='half' else {'T':trimer}
            for k in names:
                pieces[k]=compute(folder/(setting+k),key,inputs[k],field,e)
                rec['calls']+=pieces[k]['calls']
            valid=all(x['valid'] for x in pieces.values())
            feats=descriptors({k:v['v'] for k,v in pieces.items()},n,z) if valid else {}
            rec['states'][setting]=dict(valid=valid,pieces=pieces,features=feats)
    except Unsupported as err:
        rec['unsupported']=str(err)
    rec.update(end=iso(),cpu=time.process_time()-start)
    write(folder/'result.json',rec)
    return key,rec['calls'],sha256(folder/'result.json')
