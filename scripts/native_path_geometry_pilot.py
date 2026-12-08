"""Label-free paired ETKDG coverage and seam geometry on 24 large repeat units."""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem

from scripts.native_path_prepare import OLD, OUT, ROOT
from scripts.periodic_opt_features import (
    _ExpectedGeometryFailure, _measure, _path_sites, _seeds, _topology,
    audit_double_bond_stereo_coordinates, audit_tetrahedral_stereo_coordinates,
)
from src.dataset.graph_data import build_periodic_multimer_mol

PILOT = OUT / 'geometry_pilot'


def save(path, value):
    with path.open('x') as file:
        json.dump(value, file, allow_nan=False, indent=2)


def seam_geometry(mol, n, coords):
    labels, adjacency = _topology(mol, n)
    result = {}
    if len(coords) < 2:
        return None
    xyz = np.stack(coords)
    for order, groups in _path_sites(labels, adjacency, mol).items():
        sites = sorted({min(ids, ids[::-1]) for _, _, copies in groups for ids in copies
                        if len({atom // n for atom in ids}) > 1})
        values, valid = _measure(xyz, np.asarray(sites, dtype=int).reshape(-1, order + 1))
        item = dict(sites=len(sites), common_valid=int(valid.sum()))
        if order == 3 and valid.any():
            angles = np.arctan2(values[1][:,valid],values[0][:,valid])
            pair_dist = [np.abs(np.angle(np.exp(1j*(left-right)))) for left,right in combinations(angles,2)]
            item['median_pair_circular_degrees'] = float(np.degrees(np.median(np.concatenate(pair_dist))))
        result[str(order)] = item
    return result


def one_structure(unit, *, output=PILOT):
    idx, smi = unit
    started = time.time()
    seeds = _seeds(smi)
    with np.load(OLD/'structures'/f'{idx:05}.npz', allow_pickle=False) as baseline:
        if baseline['smiles'].item()!=smi or baseline['seeds'].tolist()!=seeds:
            raise ValueError('historical coordinates identity mismatch')
        default = json.loads(baseline['diagnostics'].item())['outcomes']
        if len(default)!=3 or default.count('valid')!=baseline['valid_conformers'].item():
            raise ValueError('historical outcome mismatch')
    mol, meta = build_periodic_multimer_mol(smi,3,close_periodic=False)
    mol_h = Chem.AddHs(mol)
    coords, full, slots, random_outcomes, durations = [],[],[],[],[]
    for slot,seed in enumerate(seeds):
        tick = time.monotonic()
        params = AllChem.ETKDGv3()
        params.randomSeed = seed
        params.numThreads = 1
        params.maxIterations = 8
        params.enforceChirality = True
        params.clearConfs = True
        params.useRandomCoords = True
        if len(Chem.GetMolFrags(mol)) != 1:
            outcome = 'disconnected_trimer'
        elif AllChem.EmbedMolecule(mol_h,params) < 0:
            outcome = 'ETKDGv3_no_conformer'
        else:
            xyz = mol_h.GetConformer().GetPositions()
            if xyz.shape!=(mol_h.GetNumAtoms(),3) or not np.isfinite(xyz).all():
                raise FloatingPointError('invalid physical coordinates')
            try:
                audit_double_bond_stereo_coordinates(mol,xyz[:mol.GetNumAtoms()])
                audit_tetrahedral_stereo_coordinates(mol_h,xyz)
            except _ExpectedGeometryFailure as exc:
                outcome = str(exc)
            else:
                outcome = 'valid'
                full.append(xyz.copy())
                slots.append(slot)
                coords.append(xyz[:mol.GetNumAtoms()].copy())
        random_outcomes.append(outcome)
        durations.append(time.monotonic()-tick)
    seam = seam_geometry(mol,meta['base_atom_count'],coords)
    if slots:
        with (output/f'{idx:05}.npz').open('xb') as file:
            np.savez_compressed(file,slots=slots,xyz_angstrom=np.stack(full),
                                elements=[a.GetAtomicNum() for a in mol_h.GetAtoms()])
    result = dict(index=idx,smiles=smi,seeds=seeds,default=default,random=random_outcomes,
                  seconds=durations,seam=seam,started=started,ended=time.time())
    save(output/f'{idx:05}.json', result)
    return result


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('CPU-only run required')
    identities = json.loads((OLD/'identities.json').read_text())
    eligible = [i for i,s in enumerate(identities) if Chem.MolFromSmiles(s).GetNumHeavyAtoms()>=31]
    if len(eligible)!=652:
        raise ValueError('large repeat-unit cohort changed')
    indices = sorted(np.random.default_rng(20261123).choice(eligible,24,replace=False).tolist())
    units = [(i,identities[i]) for i in indices]
    save(PILOT/'sample.json',dict(eligible=len(eligible),units=units,seed=20261123,rdkit=rdBase.rdkitVersion,
                                  cwd=str(ROOT),argv=sys.argv,started=time.time()))
    shutil.copy2(__file__,PILOT/'source.py')
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(one_structure,units,chunksize=1))
    counts = {k:sum(r[k].count('valid') for r in results) for k in ('default','random')}
    paired = {k:0 for k in ('both','default_only','random_only','neither')}
    for r in results:
        pair = (r['default'].count('valid')>=2, r['random'].count('valid')>=2)
        paired[{(True,True):'both',(True,False):'default_only',(False,True):'random_only',
                (False,False):'neither'}[pair]]+=1
    seams = [r['seam']['3'] for r in results if r['seam'] is not None]
    deltas = [s['median_pair_circular_degrees'] for s in seams if s['common_valid']]
    save(PILOT/'result.json',dict(structures=len(results),requests_per_condition=3*len(results),
        valid_requests=counts,paired_two_or_more=paired,structures_with_valid_seam_torsions=len(deltas),
        median_across_structure_medians_degrees=float(np.median(deltas)) if deltas else None,
        elapsed_new_embedding_cpu_worker_seconds=sum(sum(r['seconds']) for r in results),
        ended=time.time()))


if __name__ == '__main__':
    main()
