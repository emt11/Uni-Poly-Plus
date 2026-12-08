"""Prepare physical 3/4-hop attention relations and diagnose conformer coverage."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import pickle
import sys

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from src.dataset.graph_data import build_periodic_multimer_mol
from src.dataset.canonical_periodic import build_canonical_periodic_topology
from scripts.periodic_opt_features import _bucket, _layers, _topology, _undirected

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/ua3d_native_path_20261123/r1'
OLD = ROOT / 'results/ua3d_periodic_opt_20261123/r1/features'


def relations(smiles):
    mol, meta = build_periodic_multimer_mol(smiles, 3, close_periodic=False)
    n = meta['base_atom_count']
    labels, adj = _topology(mol, n)
    topo = build_canonical_periodic_topology(smiles)
    if [x[0] for x in labels] != topo.atomic_numbers.tolist():
        raise ValueError('atom identity mismatch')
    short = Counter()
    edges, distances, segments, buckets, mass = [], [], [], [], []
    for dst in range(n):
        for hop, layer in enumerate(_layers(dst, labels, adj), 1):
            for (src, image), paths in sorted(layer.items()):
                if hop <= 2:
                    short[(src, dst, image, hop)] += 1
                    continue
                eid = len(edges)
                edges.append((src, dst))
                distance = _bucket((hop, tuple(sorted((labels[src], labels[dst])))), 1024)
                distances.append(distance)
                total = sum(paths.values())
                for tokens, count in sorted(paths.items()):
                    segments.append(eid)
                    buckets.append(_bucket(_undirected(tokens), 1024))
                    mass.append(count / total)
    native = Counter((int(src), int(dst), int(image), int(hop))
                     for (src, dst), image, hop in zip(topo.lga_edge_index.T.tolist(),
                         topo.lga_source_image_shift.tolist(), topo.lga_spd.tolist()) if hop in (1, 2))
    if native != short:
        raise ValueError(f'native two-hop graph mismatch {smiles}: {list((native-short).items())[:2]} {list((short-native).items())[:2]}')
    edge_index = np.asarray(edges, np.int32).reshape(-1, 2).T.copy()
    segment = np.asarray(segments, np.int32)
    if not np.allclose(np.bincount(segment, weights=mass, minlength=len(edges)), 1.0):
        raise ValueError('invalid path multiplicity')
    return (n, edge_index, np.asarray(distances, np.int32), segment,
            np.asarray(buckets, np.int32), np.asarray(mass, np.float32))


def main():
    smiles_list = json.loads((OLD/'identities.json').read_text())
    size_groups = defaultdict(Counter)
    rot_groups = defaultdict(Counter)
    ring_groups = defaultdict(Counter)
    records = {}
    for idx, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        with np.load(OLD/'structures'/f'{idx:05}.npz', allow_pickle=False) as record:
            if record['smiles'].item() != smi:
                raise ValueError('structure identity mismatch')
            valid = int(record['valid_conformers'])
        heavy = mol.GetNumHeavyAtoms()
        rot = rdMolDescriptors.CalcNumRotatableBonds(mol)
        rings = rdMolDescriptors.CalcNumRings(mol)
        for hist, key in [(size_groups, '1-15' if heavy<=15 else '16-30' if heavy<=30 else '31+'),
                          (rot_groups, '0-2' if rot<=2 else '3-6' if rot<=6 else '7+'),
                          (ring_groups, '0' if rings==0 else '1-3' if rings<=3 else '4+')]:
            hist[key].update({'structures':1,'two_or_more':int(valid>=2),'successful_requests':valid})
        records[smi] = relations(smi)
    if len(records) != 3654:
        raise ValueError('structure coverage mismatch')
    with (OUT/'relations.pkl').open('xb') as f:
        pickle.dump(records, f, protocol=5)
    with (OUT/'coverage.json').open('x') as f:
        json.dump(dict(heavy_atoms=size_groups,rotatable_bonds=rot_groups,rings=ring_groups,
                       structures=len(records), edges=sum(v[1].shape[1] for v in records.values())),f,indent=2)
    print('Prepared', len(records), flush=True)


if __name__ == '__main__':
    main()
