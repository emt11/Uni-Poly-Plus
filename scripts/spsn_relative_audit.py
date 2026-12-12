"""Label-free relative homology audit on the previously registered structure keys."""
import json
import time
import sys
from pathlib import Path
from collections import Counter

import numpy as np
import gudhi
from src.dataset.spsn import complex_at_maximum
from src.dataset.relative_contacts import contact_classes, RADII


def independent_dimensions(n, edges, lengths, kinds, triangle):
    # This oracle directly collapses G on chains by inserting cone(G).
    tree=gudhi.SimplexTree()
    for i in range(n):
        tree.insert([i,n],filtration=0.)
    for (i,j),d,t in zip(edges.T,lengths,kinds):
        tree.insert([int(i),int(j)],filtration=float(d))
        if t:
            tree.insert([int(i),int(j),n],filtration=0.)
    for ids in triangle:
        tree.insert(np.unique(edges[:,ids]).tolist(),filtration=float(lengths[ids].max()))
    tree.persistence(homology_coeff_field=2)
    b,d=tree.persistence_intervals_in_dimension(1).T
    return np.array([np.sum((b<=r)&(d>r)) for r in RADII])


def from_xyz(pos, bonds):
    distance, edges, tri=complex_at_maximum(pos)
    kinds=np.array([bonds.get(tuple(e),0) for e in edges.T])
    assert np.count_nonzero(kinds)==len(bonds)
    return edges,distance[tuple(edges)],kinds,tri


def self_check():
    p=np.array([[0.,0,0],[2.,0,0],[2.,2,0],[0,2,0]])
    bonds={(0,1):1,(1,2):1,(2,3):1}
    e,d,k,t=from_xyz(p,bonds)
    a,b=contact_classes(d,k,t)
    assert np.array_equal(b,[1,1,0,0,0,0,0,0,0])
    assert np.array_equal(a.sum(axis=0),b)
    assert np.array_equal(independent_dimensions(4,e,d,k,t),b)
    order=np.arange(len(k))[::-1]
    perm,dim=contact_classes(d[order],k[order],np.argsort(order)[t[::-1,::-1]])
    assert np.array_equal(dim,b) and np.array_equal(perm,a[order])
    assert not contact_classes(d,(d<=2.5).astype(int),t)[0].any()
    assert not contact_classes(np.array([2.,2.,2.]),np.array([1,1,0]),np.array([[0,1,2]]))[0].any()


def main(project):
    start=time.time()
    self_check()
    r=project/'results/ua3d_spsn_20261211/r1'
    extra=project/'results/ua3d_chainwindow_20261211/trimer_only/downstream_geometry_r2/records'
    sample=json.loads((r/'audit/structure_audit.json').read_text())['summary']
    assert len(sample)==2048
    totals=Counter()
    for item in sample:
        if not item['valid']:
            continue
        name=item['key']+'.npz'
        with np.load(r/'input_r2/records'/name,allow_pickle=False) as data:
            base={k:data[k] for k in ('edges','kinds','lengths','triangles','offsets','canonical','z')}
        sets=[]
        with np.load(extra/name,allow_pickle=False) as rec:
            bonds={tuple(sorted(e)):t for e,t in zip(rec['edge_index'].T,rec['bond_type'])}
            assert np.array_equal(rec['canonical_atom_id'],base['canonical']) and np.array_equal(rec['ru_offset'],base['offsets'])
            views=[(base['edges'],base['lengths'],base['kinds'],base['triangles'])]
            views.extend(from_xyz(rec[f'pos{i}'],bonds) for i in (1,2) if rec[f'valid{i}'])
        off=base['offsets']
        for j,(edge,d,k,tri) in enumerate(views):
            active,b=contact_classes(d,k,tri)
            if totals['views']<96:
                assert np.array_equal(independent_dimensions(len(off),edge,d,k,tri),b)
                totals['gudhi_checked']+=1
            mask=(off[edge]==0).any(axis=0)&(k==0)
            live=active.any(1)&mask
            pair=set(map(tuple,edge.T[live].tolist()))
            sets.append(pair)
            totals['views']+=1
            totals['center_nonbond']+=int(mask.sum())
            totals['active_center_edges']+=len(pair)
            totals['active_views']+=int(bool(pair))
            totals['survive_2_steps_views']+=int(np.any(active[mask].sum(axis=1)>=2))
            totals['cross_seam_views']+=int(any(off[u]!=off[v] for u,v in pair))
            totals['censored_views']+=int(active[mask,-1].any())
            if j==0:
                totals['frozen_nonzero']+=int(bool(pair))
            for i in range(len(RADII)):
                totals[f'nonzero_at_{RADII[i]:.2f}']+=int(b[i]>0)
        totals['structures']+=1
        totals['any_view']+=int(bool(set.union(*sets)))
        totals['all_views_common_edge']+=int(bool(set.intersection(*sets)))
        totals['view_specific_edges']+=int(any(s!=sets[0] for s in sets[1:]))
    print(json.dumps(dict(status='PASS',gudhi=gudhi.__version__,totals=totals,seconds=time.time()-start),indent=2))


if __name__=='__main__':
    main(Path(sys.argv[1]))
