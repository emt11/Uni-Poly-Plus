"""Paired zero/finite field calculations on the frozen, explicit-H C0 trimer.

The raw calculation is separate from descriptor construction. The exclusive
claim, per-call records and the sealed raw file prohibit double charging or
silently rerunning a single point after interruption.
"""
import ctypes
import os
from pathlib import Path
import sys
import time
import numpy as np

from scripts.chainmap_common import (CACHE, OUT, PLAN, append, iso, read_json, require, sha256, write)

BOHR=0.529177210903
HARTREE=27.211386245988
FIELD=.0005
BLAS=Path('/opt/conda/lib/libopenblasp-r0.3.29.so')
BLAS_SHA='f6e069abe19310f51816c0abe454b9eb1451e1bc8aa61708132742285fabe321'
VENDOR=CACHE/'vendor'
DIMS=dict(homo=1,lumo=1,gap=1,frontier=7,charge=31,response=1,tensor=10)
FIELDS=np.vstack((np.zeros((1,3)),np.eye(3)*FIELD,-np.eye(3)*FIELD))


def prepare_backend():
    reg=read_json(OUT/'dependencies.json')
    require(str(VENDOR)==reg['root'] and sha256(BLAS)==BLAS_SHA,'changed private numerical environment')
    require({str(p.relative_to(VENDOR)):sha256(p) for p in VENDOR.rglob('*') if p.is_file()}==reg['files'],
            'private library change')
    require(os.environ['OPENBLAS_NUM_THREADS']==os.environ['OMP_NUM_THREADS']=='1','thread count')
    lib=ctypes.CDLL(str(BLAS),mode=ctypes.RTLD_GLOBAL)
    require(lib.openblas_get_num_threads()==1,'multi-thread BLAS')
    sys.path.insert(0,str(VENDOR))
    import tblite.library as tl
    import tblite.interface as ti
    require(Path(ti.__file__).resolve().parent==VENDOR/'tblite','wrong tblite')
    require(ctypes.cast(ctypes.CDLL(None).dgemm_,ctypes.c_void_p).value==
            ctypes.cast(lib.dgemm_,ctypes.c_void_p).value,'incorrect BLAS precedence')
    return tl,ti


def calculator(numbers,coords,q,field):
    from tblite.interface import Calculator
    from tblite.library import ffi
    calc=Calculator('GFN2-xTB',numbers,coords,charge=float(q),uhf=0)
    calc.set('accuracy',.05)
    calc.set('max-iter',300)
    calc.set('verbosity',0)
    ptr=None
    if np.any(field):
        ptr=ffi.new('double[3]',np.asarray(field,dtype=float).tolist())
        calc.add('electric-field',ptr)
    return calc,ptr


def validate(raw,n,q):
    for k,v in raw.items():
        require(np.isfinite(v).all(),'nonfinite xTB '+k)
    require(raw['charges'].shape==(n,) and raw['dipole'].shape==(3,) and
            raw['energy'].shape==() and abs(raw['charges'].sum()-q)<=1e-5,'invalid electronic result')
    if 'orb' in raw:
        occ=raw['occ']
        require(raw['orb'].shape==occ.shape and occ.ndim==1 and
                abs(occ.sum()-2*round(float(occ.sum()/2)))<1e-5 and
                np.all(np.diff(raw['orb'])>=-1e-8),'invalid closed-shell orbitals')


def run_fields(folder,numbers,xyz,formal):
    from tblite.exceptions import TBLiteRuntimeError
    q=int(formal.sum())
    coords=np.ascontiguousarray((xyz-xyz.mean(0))/BOHR,dtype=float)
    n=len(numbers)
    require(coords.shape==(n,3) and np.isfinite(coords).all() and (int(numbers.sum())-q)%2==0,
            'invalid field geometry or electron count')
    zero=None
    raw={}
    attempted=0
    failures={}
    calls=folder/'calls.jsonl'
    for j,field in enumerate(FIELDS):
        calc,ptr=calculator(numbers,coords,q,field)
        append(calls,dict(event='start',call=j,utc=iso(),field=field.tolist(),pid=os.getpid()))
        attempted+=1
        try:
            res=calc.singlepoint(res=zero,copy=True)
        except TBLiteRuntimeError as exc:
            # A backend crash, schema error or nonfinite result is not missing data.
            if 'converg' not in str(exc).lower() or 'nan' in str(exc).lower():
                raise
            failures[str(j)]=str(exc)
            append(calls,dict(event='nonconvergence',call=j,utc=iso(),message=str(exc)))
            if j==0:
                break
            continue
        values={s:np.asarray(res.get(s),dtype=np.float64) for s in ('charges','dipole','energy')}
        if j==0:
            zero=res
            values.update(orb=res.get('orbital-energies'),occ=res.get('orbital-occupations'))
        validate(values,n,q)
        for k,v in values.items():
            raw[f'{j}_{k}']=v
        append(calls,dict(event='return',utc=iso(),call=j))
    return raw,dict(attempted=attempted,failures=failures,net_charge=q)


def calculate(folder,key,xyz,numbers,offsets,formal):
    require(not folder.exists(),'occupied field claim')
    folder.mkdir()
    write(folder/'start.json',dict(plan=PLAN,key=key,pid=os.getpid(),time=time.time(),nat=len(numbers),blas=BLAS_SHA))
    raw,rec=run_fields(folder,numbers,xyz,formal)
    path=folder/'raw.npz'
    with path.open('xb') as buf:
        np.savez(buf,key=key,xyz=xyz,z=numbers,offset=offsets,formal=formal,fields=FIELDS,**raw)
    write(folder/'done.json',dict(key=key,time=time.time(),sha256=sha256(path),**rec))
    return rec['attempted']


def response_tensor(energies,dipoles):
    """Axis j is the perturbation direction. alpha_ij = d mu_i / d F_j."""
    require(energies.shape==(7,) and dipoles.shape==(7,3),'finite field shape')
    a=(dipoles[1:4]-dipoles[4:]).T/(2*FIELD)
    symmetric=(a+a.T)*.5
    curvature=-(energies[1:4]+energies[4:]-2*energies[0])/FIELD**2
    values=np.linalg.eigvalsh(symmetric)
    sigma=max(float(np.linalg.norm(symmetric)),1.e-12)
    skew=float(np.linalg.norm(a-a.T)/sigma)
    error=float(np.linalg.norm(curvature-np.diag(a))/max(np.linalg.norm(np.diag(a)),1.e-12))
    nonlinear=float(np.linalg.norm(dipoles[1:4]+dipoles[4:]-2*dipoles[0])/(2*FIELD*sigma))
    require(np.isfinite([skew,error,nonlinear,*values]).all(),'field response')
    return symmetric,values,dict(skew=skew,curvature=error,nonlinear=nonlinear,minimum=float(values[0]))


def charge_features(z,offsets,q,dipole):
    def stats(x):
        if not len(x):
            return [0.]*5
        return [x.mean(),x.std(),np.mean(np.abs(x)),x.min(),x.max()]
    masks=(np.ones(len(z),bool), offsets==0, z==1, z==6, np.isin(z,[7,8,15,16]), ~np.isin(z,[1,6,7,8,15,16]))
    return np.array([v for m in masks for v in stats(q[m])]+[np.linalg.norm(dipole)/len(z)])


def descriptors(raw,volume):
    result={k:np.zeros(n) for k,n in DIMS.items()}
    result.update(ground=False,valid=False)
    if not raw or '0_energy' not in raw:
        return result,dict(reason='no C0' if not raw else 'ground nonconvergence')
    z,offsets=raw['z'],raw['offset']
    orb=raw['0_orb']*HARTREE
    n=int(round(float(raw['0_occ'].sum()*.5)))
    require(n>=3 and len(orb)>=n+3,'insufficient frontier orbitals')
    h,l=orb[n-1:n+1]
    q=raw['0_charges']
    moment=raw['0_dipole']
    result.update(ground=True,homo=np.array([h]),lumo=np.array([l]),gap=np.array([l-h]),
                  frontier=np.array([*orb[n-3:n+3],(h+l)*.5]),charge=charge_features(z,offsets,q,moment))
    if any(f'{i}_energy' not in raw for i in range(1,7)):
        return result,dict(reason='field nonconvergence')
    energies=np.array([raw[f'{i}_energy'] for i in range(7)])
    dipoles=np.stack([raw[f'{i}_dipole'] for i in range(7)])
    a,eig,diag=response_tensor(energies,dipoles)
    diag.update(conservation=float(max(abs(raw[f'{i}_charges'].sum()-raw['formal'].sum()) for i in range(7))))
    if min(eig)<=0 or diag['skew']>.1 or diag['curvature']>.1:
        return result,dict(reason='field consistency mask',**diag)
    xyz=raw['xyz']
    left,right=[xyz[(offsets==i)&(z>1)].mean(0) for i in (-1,1)]
    v=right-left
    if np.linalg.norm(v)<1e-8:
        return result,dict(reason='degenerate trimer axis',**diag)
    axis=v/np.linalg.norm(v)
    proj=float(axis@a@axis)
    iso_=eig.mean()
    density=BOHR**3/(3*volume)
    result.update(valid=True,response=np.array([iso_*density]),
                  tensor=np.array([*(eig*density),*(eig/iso_),proj*density,proj/iso_,
                                   (eig[-1]-eig[0])/iso_,iso_/len(z)]))
    require(all(result[k].shape==(d,) and np.isfinite(result[k]).all() for k,d in DIMS.items()),'electronic feature')
    return result,dict(reason='',**diag)
