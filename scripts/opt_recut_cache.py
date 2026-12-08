"""Prove equivalence of candidate periodic recuts before constructing the PT view."""
from collections import defaultdict,deque

import numpy as np
from rdkit import Chem
from scripts.opt_prepare_pt import ROOT,SOURCE
from scripts.opt_pt_sidecache import materialize
from scripts.periodic_opt_features import _topology
from scripts.periodic_opt_views import make_views
from src.dataset.canonical_periodic import RuBuildUnsupported, build_canonical_periodic_topology
from src.dataset.glt_dual import build_glt_2d_sample
from src.dataset.graph_data import build_periodic_multimer_mol
from src.dataset.ua2d_fast_pretrain import encode
from src.dataset.ua3d_pcgr_recovery_r1 import UnlabelledReader

OUT=ROOT/'results/ua3d_optimization_20261124/13/r1'
_reader=None
_reads=0


def lift(smi):
    mol,meta=build_periodic_multimer_mol(smi,3,close_periodic=False)
    return _topology(mol,meta['base_atom_count'])


def mapped_edges(adj,order):
    edges=defaultdict(list)
    for i,row in enumerate(adj):
        for j,shift,bond in row:
            edges[order[i],order[j],bond].append(shift)
    return edges


def matching_gauge(left,right,sign,n):
    constraints=defaultdict(list)
    for key,shifts in left.items():
        a,b,_=key
        x,y=sorted(shifts),sorted(sign*d for d in right[key])
        if len(x)!=len(y):
            return False
        offset=y[0]-x[0]
        if any(j-i!=offset for i,j in zip(x,y)):
            return False
        constraints[a].append((b,offset))
    potential={0:0}
    q=deque([0])
    while q:
        u=q.popleft()
        for v,d in constraints[u]:
            dest=potential[u]+d
            if v not in potential:
                potential[v]=dest
                q.append(v)
            elif potential[v]!=dest:
                return False
    return len(potential)==n


def qualify(smi,alt,order):
    orig,adj=lift(smi)
    other,alt_adj=lift(alt)
    if sorted(order)!=list(range(len(orig))) or [orig[i] for i in order]!=other:
        return False
    a=mapped_edges(adj,range(len(orig)))
    b=mapped_edges(alt_adj,order)
    return a.keys()==b.keys() and any(matching_gauge(a,b,sign,len(orig)) for sign in (1,-1))


def worker(chunk):
    global _reader,_reads
    output=[]
    for key,row in chunk:
        if _reads%128==0:
            if _reader is not None:
                _reader.close()
            _reader=UnlabelledReader(SOURCE)
        rec=_reader.get(key.hex())
        _reads+=1
        if rec.final_geometry_status!='PASS':
            raise ValueError('unqualified PT source')
        smi=rec.normalized_smiles
        if smi!=rec.topology.normalized_canonical_smiles:
            raise ValueError('PI1M canonical identity differs')
        payload=dict(key=key,row=row,smiles=smi,available=False)
        try:
            views=make_views(smi,recut_only=True)
        except Exception as exc:
            raise ValueError(f'recut generation failed at row {row}, key {key.hex()}') from exc
        reason='no_eligible_recut'
        if 'recut' in views:
            alt,order=views['recut']
            if qualify(smi,alt,order):
                try:
                    topo=build_canonical_periodic_topology(alt)
                except RuBuildUnsupported:
                    # The alternative cannot provide a validated atom correspondence.
                    # Keep the source row for the registered renumber-only second view.
                    reason='candidate_canonical_mapping_unsupported'
                else:
                    if not np.array_equal(topo.z.numpy(),rec.topology.z.numpy()[order]):
                        raise ValueError('verified recut element mapping changed in O8 input')
                    graph=build_glt_2d_sample(topo,alt)
                    payload.update(available=True,alternate=alt,order=np.asarray(order,dtype=np.int32),clean=graph)
                    reason='verified'
            else:
                reason='candidate_failed_periodic_equivalence'
        payload['reason']=reason
        output.append((key,encode(payload),reason))
    return output


if __name__=='__main__':
    materialize(OUT,'views',worker,__file__,96)
