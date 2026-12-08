"""Mask chemistry on each concrete lifted shortest path, including tied paths."""
from collections import Counter, defaultdict

import numpy as np
from scripts.periodic_opt_features import _bucket, _layers, _topology, _undirected
from src.dataset.graph_data import build_periodic_multimer_mol


def build_record(smiles, topology):
    mol, meta = build_periodic_multimer_mol(smiles, 3, close_periodic=False)
    n = meta['base_atom_count']
    labels, adjacency = _topology(mol, n)
    if [label[0] for label in labels] != topology.z.tolist():
        raise ValueError('PI1M canonical atom identity mismatch')
    decorated = [(label, atom) for atom,label in enumerate(labels)]
    short = Counter()
    edges, groups, buckets, atoms, members, counts, denominators = [], [], [], [], [], [], []
    for dst in range(n):
        for hop, layer in enumerate(_layers(dst, decorated, adjacency), 1):
            for (src, image), paths in sorted(layer.items()):
                if hop <= 2:
                    short[src,dst,image,hop] += 1
                    continue
                edge_id = len(edges)
                edges.append((src,dst))
                denominators.append(sum(paths.values()))
                by_chemistry = defaultdict(Counter)
                for tokens, multiplicity in paths.items():
                    chemistry = tuple(x[0] if i%2==0 else x for i,x in enumerate(tokens))
                    visiting = tuple(x[1] for x in tokens[::2])
                    by_chemistry[chemistry][visiting] += multiplicity
                for chemistry, walks in sorted(by_chemistry.items()):
                    group = len(groups)
                    groups.append(edge_id)
                    buckets.append(_bucket(_undirected(chemistry),1024))
                    for visiting,multiplicity in sorted(walks.items()):
                        atoms.append(visiting + (visiting[-1],)*(5-len(visiting)))
                        members.append(group)
                        counts.append(multiplicity)
    native = Counter((int(src),int(dst),int(im),int(hop))
                     for (src,dst),im,hop in zip(topology.lga_edge_index.T.tolist(),
                                                 topology.lga_source_image_shift.tolist(),topology.lga_spd.tolist())
                     if hop in (1,2))
    if short != native:
        raise ValueError('PI1M native two-hop relation mismatch')
    dtype = np.int32
    return dict(smiles=smiles, n=n, edges=np.asarray(edges,dtype).reshape(-1,2).T.copy(),
                groups=np.asarray(groups,dtype), buckets=np.asarray(buckets,dtype), members=np.asarray(members,dtype),
                atoms=np.asarray(atoms,dtype).reshape(-1,5), counts=np.asarray(counts,dtype),
                denominators=np.asarray(denominators,dtype))


def visible_mass(record, selected):
    if selected.shape != (record['n'],) or selected.dtype != np.bool_:
        raise ValueError('path mask shape or type')
    visible = ~selected[record['atoms']].any(1)
    mass = np.bincount(record['members'][visible],weights=record['counts'][visible],minlength=len(record['buckets']))
    mass = (mass / record['denominators'][record['groups']]).astype(np.float32)
    return mass, int(record['counts'][visible].sum())
