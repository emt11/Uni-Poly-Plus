"""Local conformer shape and torsion features on physical finite-Trimer neighborhoods."""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
import os
import pickle
import shutil
import time

import numpy as np
from rdkit import Chem
from scripts.native_path_geometry_pilot import PILOT, save
from scripts.native_path_geometry_population import RECORDS
from scripts.native_path_prepare import OLD, ROOT
from scripts.periodic_opt_features import CHEM_BINS, _measure, _path_sites, _seeds, _topology
from src.dataset.graph_data import build_periodic_multimer_mol

OUT = ROOT / 'results/ua3d_native_arap_20261123/r1'
WIDTH = 4 * CHEM_BINS + 2


def distortions(vectors):
    """Compare corresponding center-relative physical vectors with equal weights."""
    radial, aligned = [], []
    for x, y in combinations(vectors, 2):
        if x.shape != y.shape or x.ndim != 2 or x.shape[1] != 3 or not len(x):
            raise ValueError('invalid local edge correspondence')
        radial.append(np.sqrt(np.mean((np.linalg.norm(x, axis=1) - np.linalg.norm(y, axis=1))**2)))
        u, _, vt = np.linalg.svd(x.T @ y)
        if np.linalg.det(u @ vt) < 0:
            u[:, -1] *= -1
        rotation = u @ vt
        aligned.append(np.sqrt(np.mean(np.sum((x @ rotation - y)**2, axis=1))))
    if not radial or np.any(np.asarray(aligned) + 1e-10 < radial):
        raise ValueError('proper rotation fit below radial lower bound or missing conformer pair')
    return np.mean(radial), np.mean(aligned)


def features(mol, n, xyz):
    """Return per-central-atom features for all three methods, with identical valid sites."""
    if xyz.ndim != 3 or xyz.shape[1:] != (3*n, 3) or len(xyz) not in (2, 3) or not np.isfinite(xyz).all():
        raise ValueError('invalid coordinates or number of conformers')
    rows = np.zeros((3, n, WIDTH), dtype=np.float64)
    labels, adj = _topology(mol, n)
    groups = _path_sites(labels, adj, mol)[3]
    if groups:
        roots = np.array([root for root, _, _ in groups])
        bins = np.array([b for _, b, _ in groups])
        group_id = np.repeat(np.arange(len(groups)), [len(copies) for _, _, copies in groups])
        site_ids = np.array([ids for _,_,copies in groups for ids in copies])
        (cos, sin), valid = _measure(xyz, site_ids)
        group_id = group_id[valid]
        supported = np.bincount(group_id, minlength=len(groups))
        degree = np.bincount(roots[supported>0], minlength=n)
        norm = 1. / (supported[group_id] * degree[roots[group_id]])
        cos, sin = cos[:, valid], sin[:, valid]
        for k, value in enumerate((cos, sin, cos*cos-sin*sin, 2*cos*sin)):
            pos = (roots[group_id], bins[group_id] + CHEM_BINS*k)
            np.add.at(rows[0], pos, norm*value[0])
            np.add.at(rows[1], pos, norm*value.mean(axis=0))
        rows[2, :, :-2] = rows[1, :, :-2]
    neighbors = [{a.GetIdx() for a in atom.GetNeighbors()} for atom in mol.GetAtoms()]
    for i in range(n):
        root = n + i
        first = neighbors[root]
        within_two = first.union(*(neighbors[j] for j in first)) - {root}
        for k, shell in enumerate((first, within_two)):
            if not shell:
                raise ValueError('isolated central atom in a connected open Trimer')
            vec = xyz[:, sorted(shell), :] - xyz[:, root:root+1, :]
            rows[1, i, -2+k], rows[2, i, -2+k] = distortions(vec)
    if not np.isfinite(rows).all():
        raise FloatingPointError('nonfinite shape feature')
    return rows.astype(np.float32)


def structure(unit):
    i, smiles, folder = unit
    record = json.loads((folder/f'{i:05}.json').read_text())
    if (record['index'],record['smiles'],record['seeds']) != (i,smiles,_seeds(smiles)):
        raise ValueError('G2 physical identity mismatch')
    mol, meta = build_periodic_multimer_mol(smiles, 3, close_periodic=False)
    n = meta['base_atom_count']
    slots = np.flatnonzero(np.array(record['random'])=='valid')
    if len(slots)<2:
        return smiles,(n,len(slots),None)
    expected = [a.GetAtomicNum() for a in Chem.AddHs(mol).GetAtoms()]
    with np.load(folder/f'{i:05}.npz',allow_pickle=False) as raw:
        if raw['elements'].tolist()!=expected or not np.array_equal(raw['slots'],slots):
            raise ValueError('archived atom sequence or conformer slots differ')
        xyz = raw['xyz_angstrom'][:, :mol.GetNumAtoms(), :]
        return smiles,(n,len(slots),features(mol,n,xyz))


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('CPU-only geometry preparation')
    start=time.time()
    smiles=json.loads((OLD/'identities.json').read_text())
    pilot=dict(json.loads((PILOT/'sample.json').read_text())['units'])
    save(OUT/'prepare_start.json',dict(start=start,pid=os.getpid(),workers=12,source=str(RECORDS)))
    shutil.copy2(__file__,OUT/'features_source.py')
    with ProcessPoolExecutor(max_workers=12) as workers:
        store=dict(workers.map(structure,[(i,s,PILOT if i in pilot else RECORDS)
                                         for i,s in enumerate(smiles)],chunksize=4))
    active=[x for _, _,x in store.values() if x is not None]
    if len(store)!=3654 or len(active)!=3642 or any(x.shape[0]!=3 or x.shape[2]!=WIDTH for x in active):
        raise ValueError('unlabelled geometry feature coverage mismatch')
    with (OUT/'features.pkl').open('xb') as f:
        pickle.dump(store,f,protocol=5)
    save(OUT/'prepare.json',dict(start=start,end=time.time(),structures=len(store),
         available=len(active),local_atoms=sum(len(x[0]) for x in active),width=WIDTH,
         distinct_directional_features=sum(bool(np.any(x[2,:,-2:]>x[1,:,-2:]+1e-6)) for x in active)))


if __name__=='__main__':
    main()
