"""Label-free, finite open-trimer geometry. Atom numbers here are heavy indices."""
import csv
import hashlib
from collections import Counter
from itertools import permutations
import numpy as np

from scripts.repeat_pose_common import (C, CFG, DATA, FT, OUT, TASKS, checked, read,
    require, sha256, write, digest)

EPS=1.e-6
MODES=('J','I','A')


def bounded(q):
    require(np.isfinite(q).all() and (q>=-1e-8).all() and (q<=1+1e-8).all(),'pose range')
    return q.clip(0,1)


def moments(a,b):
    return bounded(np.stack([a,b,a*a,b*b],-1))


def statistics(coords):
    """[triplet, view, unit, center/j/k, xyz] -> paired and marginal moments."""
    xyz=np.asarray(coords,dtype=np.float64)
    require(np.isfinite(xyz).all() and xyz.shape[2:]==(3,3,3),'coordinates')
    p,j,k=xyz.transpose(3,0,1,2,4)
    a,b=j-p,k-p
    v=np.cross(a,b)
    na,nb,nv=[np.linalg.norm(x,axis=-1) for x in (a,b,v)]
    sine=nv/np.maximum(na*nb,1.e-100)
    step=p[:,:,[0,2]]-p[:,:,1:2]
    short=(np.minimum(na,nb)<EPS).any(2)|(np.linalg.norm(step,axis=-1)<EPS).any(2)
    linear=(sine<.2).any(2)
    good=~(short|linear)
    e1=a/np.maximum(na[...,None],1.e-100)
    e3=v/np.maximum(nv[...,None],1.e-100)
    F=np.stack((e1,np.cross(e3,e1),e3),-1)
    inv=F[:,:,1:2].swapaxes(-1,-2)
    R=inv@F[:,:,[0,2]]
    t=(inv@step[...,None])[...,0]
    R[~good]=np.eye(3)
    t[~good]=[1,0,0]
    length=np.linalg.norm(t,axis=-1)
    trace=lambda x: np.trace(x,axis1=-2,axis2=-1)
    n=good.sum(1)
    w=good/np.maximum(n[:,None],1)
    marginal=moments(length/(1+length),(3-trace(R))/4)
    one=(marginal.mean(2)*w[...,None]).sum(1)
    L,U=R[:,:,None,0],R[:,None,:,1]
    x,y=t[:,:,None,0],t[:,None,:,1]
    norm2=lambda z: (z*z).sum(-1)
    d2=norm2(x)+norm2(y)
    q=moments((3-trace(L@U))/4,
        (norm2(x+(L@y[...,None])[...,0])+norm2(y+(U@x[...,None])[...,0]))/(4*d2))
    ordinary=moments((3-trace(L.swapaxes(-1,-2)@U))/4,
                     (1+(x*y).sum(-1)/np.sqrt(norm2(x)*norm2(y)))/2)
    diag=lambda m: np.einsum('bi,biid->bd',w,m)
    joint=[diag(q),np.einsum('bi,bj,bijd->bd',w,w,q),diag(ordinary)]
    psi=np.stack([np.concatenate((one,z),1) for z in joint],1)
    psi[n<2]=0
    return psi,n,dict(short=int(short.sum()),linear=int((linear&~short).sum()),
        min_sin=float(sine[good].min()) if good.any() else None)


def geometry(ids,backbone,views,canonical,offset,bonds,elements,isotopes):
    ids=list(map(int,ids))
    lookup={(int(i),int(s)):r for r,(i,s) in enumerate(zip(canonical,offset,strict=True))}
    require(len(set(ids))==len(ids)==len(backbone) and len(lookup)==len(canonical)==3*len(ids)
            and set(lookup)=={(i,s) for i in ids for s in (-1,0,1)},'RU bijection')
    require(views.shape[1:]==(len(canonical),3) and np.isfinite(views).all(),'bad view')
    adj={k:{} for k in lookup}
    for l,r,kind in bonds:
        require(0<=l<len(canonical) and 0<=r<len(canonical) and l!=r,'bond index')
        if offset[l]==offset[r]:
            for a,b in ((l,r),(r,l)):
                d=adj[canonical[a],offset[a]]
                require(canonical[b] not in d,'duplicate bond')
                d[canonical[b]]=kind
    for i in ids:
        ii=[lookup[i,s] for s in (-1,0,1)]
        require(len(set(zip(elements[ii],isotopes[ii])))==1 and adj[i,-1]==adj[i,0]==adj[i,1],f'atom {i}')
    triples=[(r,i,j,k) for r,i in enumerate(ids) if backbone[r] for j,k in permutations(sorted(adj[i,0]),2)]
    result=dict(canonical_id=np.array(ids),pose_valid=np.zeros(len(ids),bool),valid_frame_count=np.zeros(len(ids),int))
    val=np.zeros((len(ids),3,8))
    diag=dict(neighbors=[len(adj[i,0]) for i,m in zip(ids,backbone) if m],triplets=len(triples),
              short=0,linear=0,min_sin=None,frames=[],reason='short_or_no_pair')
    if triples and len(views):
        ix=np.array([[[lookup[a,s] for a in tri[1:]] for s in (-1,0,1)] for tri in triples])
        psi,n,counts=statistics(views[:,ix].swapaxes(0,1))
        diag.update(counts,frames=n.tolist(),owners=[t[0] for t in triples],reason='degenerate_or_few_views')
        for r in set(diag['owners']):
            mask=(np.array(diag['owners'])==r)&(n>=2)
            if mask.any():
                val[r]=psi[mask].mean(0)
                result['pose_valid'][r]=True
                result['valid_frame_count'][r]=n[mask].min()
                diag['reason']='ok'
    if len(views)<2:
        diag['reason']='insufficient_views'
    result.update({'psi_'+k:val[:,i] for i,k in enumerate(MODES)})
    return result,diag


def build(row,cache,chain,geo):
    from scripts.chainwindow_trimer_audit_geometry import mapped_trimer
    from scripts.contactph_features import aligned_views
    key=row['key']
    _,_,top,m=mapped_trimer(row['smiles'])
    graph=cache.get(row['task'],row['row'],key,row['smiles'])['two_d']
    mask=top.mips_backbone_mask.numpy().reshape(-1)
    require(np.array_equal(top.mips_x.numpy(),graph.mips_x.numpy()) and
            np.array_equal(mask,graph.mips_backbone_mask.numpy().reshape(-1)),key+' canonical 2D')
    ids=np.arange(len(mask))
    heavy=ids[top.atomic_numbers.numpy().reshape(-1)>1]
    require(chain['available']==row['available'] and len(heavy)*3==len(m['canonical_atom_id']),key+' atom count')
    source=dict(chain=chain['sha256'])
    p=checked(C/'chains'/f'{key}.npz',chain['sha256'])
    if row['available']:
        source['geometry']=geo['receipt']
        views,_,off,z=aligned_views(key,chain['sha256'],geo['receipt'])
        with np.load(p) as c:
            iso=c['isotope'][c['heavy']]
            can,bonds=c['canonical'],c['bonds']
            for a,k in [(c['heavy'],'trimer_atom_index'),(iso,'isotope'),(can,'canonical_atom_id'),
                        (bonds,'physical_bonds'),(off,'ru_offset'),(z,'atomic_number')]:
                require(np.array_equal(a,m[k]),key+' '+k)
        result,diag=geometry(heavy,mask[heavy],views,can,off,bonds,z,iso)
    else:
        views=[]
        result,diag=geometry(heavy,mask[heavy],np.empty((0,len(m['canonical_atom_id']),3)),
            *[m[k] for k in ('canonical_atom_id','ru_offset','physical_bonds','atomic_number','isotope')])
        diag['reason']='missing_C0'
    # Explicit deuterium stays in the 2D graph, outside the heavy-atom frames.
    if len(ids)!=len(heavy):
        for name,x in result.items():
            full=np.zeros((len(ids),*x.shape[1:]),dtype=x.dtype)
            full[heavy]=x
            result[name]=ids if name=='canonical_id' else full
    valid=result['pose_valid']
    diff={k:float(abs(result['psi_J'][valid,4:]-result['psi_'+k][valid,4:]).max()) if valid.any() else None for k in 'IA'}
    diag.update(key=key,source=source,views=len(views),atoms=len(ids),backbone=int(mask.sum()),
        converged=chain['anchor']['mmff_converged'] if row['available'] else None,
        sites=int(valid.sum()),delta=diff,atom_sha=hashlib.sha256(top.mips_x.numpy().tobytes()).hexdigest())
    return result,diag


def prepare():
    from src.dataset.ua3d_pcgr_recovery_r1 import InputCache
    rows=read(C/'rows.json')
    samples={r['key']:r for rs in rows.values() for r in rs}
    order=sorted(samples,key=lambda k:hashlib.sha256(('pose-r1/'+k).encode()).digest())
    paths=DATA/'pose'
    paths.mkdir(exist_ok=True)
    manifests=read(C/'features/manifest.json')['sources']
    chains,geo=[read(checked(C/d/'manifest.json',manifests[d]))['entries'] for d in ('chains','geometry')]
    cache=InputCache(FT)
    records={}
    try:
        for i,key in enumerate(order,1):
            f=paths/(key+'.npz')
            info=f.with_suffix('.json')
            if info.exists():
                d=read(info)
                checked(f,d['sha'])
                require(d['key']==key and d['source']['chain']==chains[key]['sha256'],key)
            else:
                try:
                    result,d=build(samples[key],cache,chains[key],geo.get(key))
                except Exception as exc:
                    raise ValueError(key) from exc
                with f.open('xb') as h:
                    np.savez(h,key=key,**result)
                d['sha']=sha256(f)
                write(info,d)
            records[key]=d
            if i==128 and not (OUT/'sample128.json').exists():
                write(OUT/'sample128.json',records)
            if i%250==0 or i==128:
                print(i,key,flush=True)
    finally:
        cache.close()
    def coverage(name,keys):
        ds=[records[k] for k in keys]
        count=sum(x['views']>0 for x in ds)
        ok=sum(x['sites']>0 for x in ds)
        return dict(task=name,total=len(ds),available=count,pose=ok,ratio=ok/count,all_ratio=ok/len(ds),
            **{'views'+str(i):sum(x['views']==i for x in ds) for i in (0,2,3)})
    cov=[coverage('unique',order)]+[coverage(t,[r['key'] for r in rows[t]]) for t in TASKS]
    with (OUT/'coverage.csv').open('x') as h:
        w=csv.DictWriter(h,fieldnames=cov[0])
        w.writeheader()
        w.writerows(cov)
    double=[(r['task'],r['row'],r['key']) for rs in rows.values() for r in rs if records[r['key']]['views']==2]
    require(double==[('egc',1420,'fc4d1e7f389082507d1f06b2c2f97f18331dce9e0a62f0c4470e3b5d2952c2e0')],'two-view identity')
    require([sum(c[f'views{i}'] for c in cov[1:]) for i in (0,2,3)]==[15,1,5859] and
            [cov[0][f'views{i}'] for i in (0,2,3)]==[8,1,3645],'views')
    gate=CFG['gate']
    stats={}
    for k in 'IA':
        dif=np.array([x['delta'][k] for x in records.values() if x['sites']])
        stats[k]=dict(q=np.quantile(dif,[.25,.5,.75]).tolist(),fraction=float(np.mean(dif>gate['epsilon'])))
    passed=(cov[0]['ratio']>=gate['global_min'] and min(x['ratio'] for x in cov[1:])>=gate['task_min']
            and stats['I']['fraction']>=gate['distinct_min'])
    counts={k:Counter(str(x[k]) for x in records.values()) for k in ['views','atoms','backbone','converged','reason']}
    counts['neighbors']=Counter(str(n) for d in records.values() for n in d['neighbors'])
    write(DATA/'pose_manifest.json',records)
    write(OUT/'geometry_audit.json',dict(coverage=cov,double=double,counts=counts,gate=gate,passed=passed,
        distinct=stats,manifest=sha256(DATA/'pose_manifest.json'),mapping_errors=0,
        cutting='fixed original cut only; recutting excluded per section 10'))
    print(cov,stats,passed,flush=True)
