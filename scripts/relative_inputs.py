"""Prepare ordered batches of physical trimers without accessing task labels."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import lmdb
import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

from src.dataset.relative_contacts import RADII, contact_classes
from src.dataset.spsn import complex_at_maximum, read, write
from src.dataset.ua2d_fast_pretrain import decode_template
from src.dataset.ua3d_spatial import physical_topology
from scripts.relative_sp_batch import guard

PT = 'results/ua3d_optimization_20261124/shared_pt/r1/pt_templates'
SPSN = 'results/ua3d_spsn_20261211/r1/input_r2'
EXTRA = 'results/ua3d_chainwindow_20261211/trimer_only/downstream_geometry_r2'
MANIFEST = 'bc7645038f96d510445c61dc241f34ea504992e5ceee6accb712dc4fade6b15e'
# C,N,O,F,Si,P,S,Cl,Br,I and one other heavy element category.
ELEMENTS = (6,7,8,9,14,15,16,17,35,53)
VOCAB = {z:i for i,z in enumerate(ELEMENTS)}
N_CLASSES = len(ELEMENTS)+1


def digest(f):
    with Path(f).open('rb') as stream:
        return sha256(stream.read()).hexdigest()


def graph(z,center,bonds,position=None,base=None):
    n = len(z)
    center = np.asarray(center,dtype=bool)
    if not center.any() or center.shape!=(n,) or min(z)<=1:
        raise ValueError('heavy atom identity')
    adj = np.zeros((n,n),bool)
    adj[tuple(bonds.T)] = True
    adj |= adj.T.copy()
    dist = shortest_path(csr_matrix(adj),directed=False,unweighted=True)
    if not np.isfinite(dist).all() or np.diag(adj).any():
        raise ValueError('unconnected or self-bonded physical graph')
    if base is not None:
        e,d,tri = base
    else:
        matrix,e,tri = complex_at_maximum(position)
        d = matrix[tuple(e)]
    bonded = adj[tuple(e)]
    if bonded.sum()*2!=adj.sum():
        raise ValueError('truncated backbone')
    live, dims = contact_classes(d,bonded,tri)
    if np.any(dims<0) or not np.array_equal(live.any(0),dims>0):
        raise ValueError('relative boundary reduction')
    present = np.logical_and(~bonded[:,None],d[:,None]<=RADII)
    codes = [VOCAB.get(int(a),len(ELEMENTS)) for a in z]
    return dict(z=np.array(codes,np.int16), center=center, edge=e.T.astype(np.int32),
                tri=tri.astype(np.int32), d=np.asarray(d,np.float32),
                hop=np.minimum(dist[tuple(e)],6).astype(np.int16),
                live=live, present=present)


def merge(items):
    offsets = np.cumsum([(len(g['z']),len(g['d'])) for g in items],axis=0)
    start = np.vstack((np.zeros(2,np.int64),offsets[:-1]))
    batch = {k:np.concatenate([g[k] for g in items]) for k in items[0]}
    for col,key in enumerate(('edge','tri')):
        batch[key] += np.repeat(start[:,col], [len(g[key]) for g in items])[:,None]
    batch['group'] = np.repeat(np.arange(len(items),dtype=np.int16),[len(g['z']) for g in items])
    return batch


def pt_item(t,key,row):
    k = bytes.fromhex(key)
    r = decode_template(t.get(k))
    if r['sample_key']!=k or int(r['source_row'])!=row or not bool(r['clean'].geometry_valid):
        raise ValueError('PT identity '+key)
    a,b = r['endpoint_a'],r['endpoint_b']
    clean = r['clean']
    positions = r['positions']
    topo = physical_topology(torch.stack([a,b]),clean.bond_z_a,clean.bond_z_b,len(positions))
    ids = topo['ids']
    z = torch.zeros(len(positions),dtype=torch.long)
    z[a],z[b] = clean.bond_z_a.long(),clean.bond_z_b.long()
    return graph(z[ids].numpy(), r['physical_center'][ids].numpy(),
                 topo['bonds'].T.numpy(),positions[ids].numpy().astype(np.float64))


def views(project,key,checksum,meta):
    path = project/SPSN/'records'/(key+'.npz')
    extra = project/EXTRA/meta['path']
    if digest(path)!=checksum or digest(extra)!=meta['sha256']:
        raise ValueError('view SHA mismatch')
    with np.load(path) as a, np.load(extra) as b:
        for u,v in [('canonical','canonical_atom_id'),('offsets','ru_offset'),('z','atomic_numbers')]:
            if not np.array_equal(a[u],b[v]):
                raise ValueError('inconsistent carrier '+key)
        args = a['z'],a['offsets']==0,b['edge_index'].T
        yield 0, graph(*args,base=(a['edges'],a['lengths'],a['triangles']))
        for i in (1,2):
            if b[f'valid{i}']:
                yield i, graph(*args,position=b[f'pos{i}'].astype(np.float64))


def batch_job(args):
    root,kind,i,block = args
    guard(root,i%4)
    project = root.parents[2]
    records, names = [],[]
    if kind=='pt':
        with lmdb.open(str(project/PT/'templates.lmdb'),readonly=True,lock=False,
                       create=False,readahead=False,max_readers=256) as env, env.begin() as t:
            for key,row in block:
                records.append(pt_item(t,key,row))
                names.append([key,0])
    else:
        for key,checksum,meta in block:
            for v,g in views(project,key,checksum,meta):
                records.append(g)
                names.append([key,v])
    batch = merge(records)
    file = root/'contacts_r2'/kind/f'{i:04d}.npz'
    with file.open('xb') as f:
        np.savez(f,**batch)
    mid = batch['center'][batch['edge']].any(1)
    return dict(names=names,file=str(file.relative_to(root)),sha=digest(file),edges=len(mid),
                nodes=len(batch['z']),triangles=len(batch['tri']),
                active=int((batch['live'].any(1)&mid).sum()))


def select(project,down):
    src = project/PT
    slots = project/'results/ua3d_ph_stability_20261210/targets-r1/slots.npy'
    for f,h in [(slots,'bc395c224b0db3cbb5a7845efbd4fc00a0b97329030670431afd34263448dd1d'),
                (src/'keys.npy','566b0f48b215ecd1b81c603a3756b1e155be387e6c4d5b61c359d4d7ddfa92ca'),
                (src/'source_rows.npy','8731cb7eb2af95801a37dfd203891c209bdeb3bfb04bee4e0f73c66ceb3ab753')]:
        if digest(f)!=h:
            raise ValueError('source identity '+str(f))
    ids = np.load(slots)
    keys = np.load(src/'keys.npy')[ids]
    rows = np.load(src/'source_rows.npy')[ids]
    pool = {k.tobytes().hex():int(r) for k,r in zip(keys,rows,strict=True)}
    if len(pool)!=32768 or set(pool).intersection(down):
        raise ValueError('PT overlap')
    order = sorted(pool,key=lambda k:sha256(b'RELATIVE-PT-1/'+bytes.fromhex(k)).digest())
    return [(k,pool[k]) for k in order[:8192]]


def main(root):
    torch.set_num_threads(1)
    project = root.parents[2]
    path = project/SPSN/'manifest.json'
    if digest(path)!=MANIFEST:
        raise ValueError('downstream identity')
    down = read(path)['record_sha256']
    extra = read(project/EXTRA/'index.json')['records']
    if len(down)!=3654 or len(extra)!=3646 or not extra.keys()<=down.keys():
        raise ValueError('downstream coverage')
    start = time.time()
    groups = dict(pt=select(project,down),views=[(k,down[k],extra[k]) for k in sorted(extra)])
    dest = root/'contacts_r2'
    dest.mkdir()
    with ProcessPoolExecutor(max_workers=4) as pool:
        for kind,entries in groups.items():
            (dest/kind).mkdir()
            tasks = [(root,kind,i//32,entries[i:i+32]) for i in range(0,len(entries),32)]
            records = []
            for i,r in enumerate(pool.map(batch_job,tasks)):
                records.append(r)
                if i%32==0:
                    print(kind,i,len(tasks),time.time()-start,flush=True)
            write(dest/(kind+'.json'),records)
            totals = {k:sum(r[k] for r in records) for k in ('nodes','edges','triangles','active')}
            print(kind,totals,'items',sum(len(r['names']) for r in records),flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))
