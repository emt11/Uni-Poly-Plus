"""Label-free, single-claim construction from immutable C0 charges and geometry."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor,wait
import hashlib
import multiprocessing as mp
import os
import sys
import time

import numpy as np

from scripts import tdrph_branches as branch, tdrph_h0 as forest, tdrph_mesh as mesh
from scripts.chainmap_features import pack,load
from scripts.tdrph_common import (CACHE,CONTACT,CONTACT_DATA,CONTACT_SHA,N_AUDIT,OUT,POOL,PRIOR,TASKS,
    checked,headroom,iso,job,live,read_json,require,sha256,worker_guard,write)

NEGATIVE = ('swapped','shifted')
SHAPES = {**branch.BRANCH_SHAPES,**forest.SHAPES,
    **{f'{key}_{name}':forest.SHAPES[name] if name!='route' else forest.SHAPES[name][1:]
       for key in NEGATIVE for name in ('ordinary','barcode','route')}}
# Proper rotation built from two nontrivial plane rotations.
ROTATE = np.array([[.6,-.8,0],[.8,.6,0],[0,0,1.]]) @ np.array([[1.,0,0],[0,.8,-.6],[0,.6,.8]])


def table():
    reg = read_json(checked(OUT/'registration.json',read_json(OUT/'registered.json')['sha256']))
    rows = read_json(checked(PRIOR/'rows.json',reg['rows_sha']))
    return rows,reg


def charges(key,chain,token):
    root = PRIOR/'field'/key
    receipt = read_json(checked(root/'done.json',token))
    raw = load(checked(root/'raw.npz',receipt['sha256']),receipt['sha256'],key)
    require(receipt['key']==key and all(np.array_equal(chain[k],raw[k]) for k in ('z','offset','xyz','formal'))
            and np.array_equal(raw['fields'][0],np.zeros(3)),'charge geometry identity')
    q = raw['0_charges']
    require(q.shape==chain['z'].shape and np.isfinite(q).all() and
            abs(q.sum()-chain['formal'].sum())<=1.e-5,'invalid zero-field charge')
    return q


def compare(ref,alt):
    delta = ref['rank'].reshape(-1,2)
    second = alt['rank'].reshape(-1,2)
    return dict(split_ref=bool(delta[:,0].any()),split=bool(second[:,0].any()),
                split_changed=bool(bool(delta[:,0].any())!=bool(second[:,0].any())),
                different_cells=int(np.any(delta!=second,axis=1).sum()),
                delta_l1=float(np.abs(delta-second).sum()),
                route_max=float(np.abs(ref['route'][1]-alt['route'][1]).max()))


def surfaces(chain,q,directory,audit):
    grid = mesh.build(chain,q)
    blocks,description = forest.encode(grid)
    extra = {}
    for name in NEGATIVE:
        trial,diag = forest.encode(grid,name)
        for field in ('ordinary','barcode','route'):
            blocks[name+'_'+field] = trial[field] if field!='route' else trial[field][1]
        extra[name] = compare(blocks,trial)
    extra['seam'] = compare(blocks,forest.encode(grid,retain_seam=True)[0])
    sensitivity = {}
    if audit:
        fields = ('xyz','area','faces','edges','keep','visible','z','owner','field','swapped','shifted')
        extra['mesh_sha'] = pack(directory/'audit_mesh.npz',key=directory.name,**{k:grid[k] for k in fields})
        for name,args in [('refine',dict(step=.35)),('rotate',{}),('probe',dict(probe=1.35))]:
            live()
            alt = dict(chain,xyz=chain['xyz']@ROTATE) if name=='rotate' else chain
            other = mesh.build(alt,q,**args)
            sensitivity[name] = compare(blocks,forest.encode(other)[0])
    return blocks,description,grid['diagnostics'],extra,sensitivity


def one(item):
    key,smiles,chain_sha,field_sha,audit = item
    live()
    directory = CACHE/'keys'/key
    directory.mkdir()
    claim = dict(utc=iso(),time=time.time(),pid=os.getpid(),key=key,chain=chain_sha,field=field_sha,audit=audit)
    write(directory/'claim.json',claim)
    chain = load(PRIOR/'chains'/(key+'.npz'),chain_sha,key)
    blocks,w = branch.winding(smiles,chain)
    available = field_sha is not None
    status = 'ok' if available else 'no_C0'
    t=grid=None
    extra,sensitivity = {},{}
    if available:
        q = charges(key,chain,field_sha)
        blocks['curve'] = branch.curvature(mesh.geometric(chain))
        fields,t,grid,extra,sensitivity = surfaces(chain,q,directory,audit)
        blocks.update(fields)
    else:
        require(not audit and 'xyz' not in chain,'C0 mask drift')
        blocks.update({k:np.zeros(shape) for k,shape in SHAPES.items() if k not in blocks})
    require({k:v.shape for k,v in blocks.items()}==SHAPES and
            all(x.dtype==np.float64 for x in blocks.values()), 'feature schema')
    token = pack(directory/'features.npz',key=key,**blocks)
    write(directory/'done.json',dict(key=key,pid=os.getpid(),start=claim['time'],time=time.time(),
          claim=sha256(directory/'claim.json'),sha256=token,status=status,W=w,T=t,mesh=grid,
          check=extra,sensitivity=sensitivity))
    return key,sha256(directory/'done.json'),status


def calculate():
    job('register')
    rows,reg = table()
    chains,fields = [read_json(checked(PRIOR/k/'manifest.json',reg['manifests'][k]))['entries']
                     for k in ('chains','field')]
    values = {}
    for group in rows.values():
        for r in group:
            k = r['key']
            require(hashlib.sha256(r['smiles'].encode()).hexdigest()==k
                    and r['available']==chains[k]['available']==(k in fields),'structure mapping')
            values[k] = r['smiles']
    require(values.keys()==chains.keys() and len(values)==3654 and len(fields)==3646, 'four-factor cohort')
    audit = set(sorted(fields)[:N_AUDIT])
    order = sorted(chains,key=lambda k:(k not in audit,-chains[k]['nat'],k))
    queue = iter((k,values[k],chains[k]['sha256'],fields[k]['receipt'] if k in fields else None,k in audit)
                 for k in order)
    (CACHE/'keys').mkdir()
    active,done,counts = {},{},Counter()
    last = 0
    with ProcessPoolExecutor(max_workers=POOL,mp_context=mp.get_context('spawn')) as pool:
        while len(done)<len(order):
            live()
            while len(active)<POOL and headroom():
                item = next(queue,None)
                if item is None:
                    break
                active[pool.submit(one,item)] = item[0]
            if not active:
                time.sleep(3)
                continue
            finished,_ = wait(active,timeout=3,return_when=FIRST_COMPLETED)
            for task in finished:
                key,identity,outcome = task.result()
                require(key==active.pop(task) and key not in done,'repeated structure coverage')
                done[key] = identity
                counts[outcome] += 1
            if time.time()-last>=20 or len(done)==len(order):
                progress = dict(utc=iso(),keys=len(order),claimed=len(done)+len(active),
                                active=list(active.values()),completed=len(done),status=counts)
                write(OUT/'feature_progress.json',progress,replace=True)
                print(iso(),len(done),len(active),dict(counts),flush=True)
                last = time.time()
    require(counts=={'ok':3646,'no_C0':8},'C0 coverage drift')
    write(CACHE/'index.json',dict(keys=done,utc=iso(),status=counts))
    write(OUT/'calculated.json',dict(utc=iso(),index=sha256(CACHE/'index.json'),attempts=len(done)))


def reductions(items):
    counts = Counter()
    changes = {}
    controls = {}
    for name in ('refine','rotate','probe','seam','swapped','shifted'):
        source = 'sensitivity' if name in ('refine','rotate','probe') else 'check'
        data = [x[source][name] for x in items if name in x[source]]
        require(len(data)==(N_AUDIT if source=='sensitivity' else 3646),'diagnostic coverage')
        changes[name] = dict(n=len(data),split_changed=sum(v['split_changed'] for v in data),
            rank_changed=sum(v['different_cells']>0 for v in data),
            mean_changed_cells=float(np.mean([v['different_cells'] for v in data])),
            mean_l1=float(np.mean([v['delta_l1'] for v in data])),
            mean_route_max=float(np.mean([v['route_max'] for v in data])))
    for name in ('exchange','shift'):
        controls[name] = {k:float(np.mean([x['mesh'][name][k] for x in items if x['mesh']]))
                          for k in ('changed_area_fraction','edge_gradient_mean_delta','max_weighted_quantile_delta',
                                    'weighted_abs_difference','weighted_mean_delta')}
    for x in items:
        w,t = x['W'],x['T']
        counts['constant_tau'] += w['tau_constant']
        counts['branch_distinct'] += w['distinguishable']
        counts['constant_but_distinct'] += int(w['tau_constant'] and w['distinguishable'])
        if t is None:
            continue
        counts['reference'] += int(not t['empty_reference'])
        counts['visible'] += int(t['visible_area']>0)
        counts['routing'] += t['route_distinguishable']
        signs = (t['positive'],t['negative'])
        for name in ('diagonal_split','cross_split','cross_persistent'):
            counts[name] += int(any(v[name+'_cells']>0 for v in signs))
            counts[name+'_dimensions'] += sum(v[name+'_dimensions'] for v in signs)
        counts['hidden_patch'] += int(any(sum(v['hidden_reference_patches']) for v in signs))
    require(min(counts[k] for k in ('reference','routing','branch_distinct','cross_split'))>0,
            'unidentifiable four-factor comparison')
    return dict(structures=counts,changes=changes,controls=controls,
                invariance_max={k:max(v['W']['errors'][k] for v in items)
                                for k in ('recut','reverse','double','triple')})


def assemble():
    job('features')
    rows,reg = table()
    receipt = read_json(OUT/'calculated.json')
    index = read_json(checked(CACHE/'index.json',receipt['index']))
    samples,info = {},[]
    for n,(key,token) in enumerate(index['keys'].items()):
        if n%100==0:
            live()
        folder = CACHE/'keys'/key
        meta = read_json(checked(folder/'done.json',token))
        claim = read_json(checked(folder/'claim.json',meta['claim']))
        require(key==meta['key']==claim['key'] and claim['audit']==bool(meta['sensitivity']),'key identity')
        if claim['audit']:
            checked(folder/'audit_mesh.npz',meta['check']['mesh_sha'])
        data = load(folder/'features.npz',meta['sha256'],key)
        require({k:v.shape for k,v in data.items()}==SHAPES,'key feature schema')
        info.append(meta)
        samples[key] = dict(**data,has_T=bool(meta['T'] and not meta['T']['empty_reference']))
    require(len(samples)==receipt['attempts']==3654 and index['status']=={'ok':3646,'no_C0':8},'key coverage')
    recorded = reductions(info)
    contact = read_json(checked(CONTACT/'features.json',CONTACT_SHA))
    coverage,matrices = {},{}
    for task,table_rows in rows.items():
        keys = [r['key'] for r in table_rows]
        valid = [r['available'] for r in table_rows]
        feats = {k:np.stack([samples[key][k] for key in keys]) for k in [*SHAPES,'has_T']}
        with np.load(checked(CONTACT_DATA/(task+'.npz'),contact['matrix'][task]),allow_pickle=False) as old:
            require(keys==old['keys'].tolist() and valid==old['has_ph'].tolist() and
                    np.array_equal(old['has_charge'],old['has_surface']) and
                    not np.any(feats['has_T'] & ~old['has_ph']),'cross-run row identity')
            coverage[task] = dict(rows=len(keys),has_T=int(feats['has_T'].sum()),has_ph=sum(valid),
                                  has_surface=int(old['has_surface'].sum()))
            for f in range(5):
                train = reg['units'][f'42-42-{task}-{f}']['train']
                require(min(int(v[train].sum()) for v in (feats['has_T'],old['has_ph'],old['has_surface']))>=2,
                        'insufficient training rows for masking')
        matrices[task] = pack(CACHE/(task+'.npz'),keys=np.array(keys),**feats)
    require(set(matrices)==set(TASKS) and sum(v['rows'] for v in coverage.values())==5875
            and sum(v['has_ph'] for v in coverage.values())==5860,'task coverage')
    counts = dict(keys=len(samples),attempts=len(index['keys']),geometry=index['status']['ok'],
                  charged=sum(v['T'] is not None for v in info),sensitivity=sum(bool(v['sensitivity']) for v in info),
                  available=contact['counts']['available'])
    require((counts['charged'],counts['sensitivity'],counts['available'])==(3646,N_AUDIT,3523),'feature budget')
    write(OUT/'features.json',dict(utc=iso(),counts=counts,coverage=coverage,index=receipt['index'],shapes=SHAPES,
          matrix=matrices,status=index['status'],contact_sha=CONTACT_SHA,**recorded))
    write(OUT/'feature_seal.json',dict(sha256=sha256(OUT/'features.json'),time=time.time()))
    print(iso(),counts,coverage,recorded,flush=True)


if __name__=='__main__':
    worker_guard()
    require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU-only features')
    {'features':calculate,'assemble':assemble}[sys.argv[1]]()
