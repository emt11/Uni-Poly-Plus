"""Label-free, periodic local and path kernels and repeat-unit descriptors."""
from collections import Counter,deque
from pathlib import Path
import math
import sys

import numpy as np
from rdkit import Chem
from rdkit.Chem import Crippen, rdMolDescriptors as md

from scripts.base_count_kernel import _sparse_counts,_tanimoto
from scripts.base_periodic_kernel import _trimer,_wl_id
from scripts.relative_inputs import SPSN, MANIFEST, digest, read, write, guard, VOCAB


def token(*items):
    return _wl_id(repr(items).encode('ascii'))


def periodic(smiles):
    atoms,tri = _trimer(smiles)
    n = len(atoms)
    graph = [[(bond,j%n,j//n-1) for bond,j in row] for row in tri[n:2*n]]
    pi = [a.GetIsAromatic() or a.GetHybridization() in (Chem.HybridizationType.SP,
                                                       Chem.HybridizationType.SP2) for a in atoms]
    kinds = [(a.GetAtomicNum(),a.GetFormalCharge(),a.GetIsAromatic(),
              a.GetTotalNumHs(includeNeighbors=True)) for a in atoms]
    colors = [token(0,c) for c in kinds]
    local,pairs = Counter(colors),Counter()
    symmetry = []
    for r in (1,2,3):
        colors = [token(r,colors[i],sorted((bond,colors[j]) for bond,j,_ in row))
                  for i,row in enumerate(graph)]
        local.update(colors)
        h = np.array(list(Counter(colors).values()))/n
        symmetry.extend((len(h)/n, h.max(), -float(h@np.log(h))))
    for start in range(n):
        for mode in (0,1):
            if mode and not pi[start]:
                continue
            q,seen = deque([(start,0,0)]),{(start,0)}
            while q:
                i,shift,depth = q.popleft()
                if depth>=12:
                    continue
                for _,j,step in graph[i]:
                    item = (j,shift+step)
                    if item in seen or (mode and not pi[j]):
                        continue
                    seen.add(item)
                    q.append((*item,depth+1))
                    pair = sorted((kinds[start],kinds[j]))
                    pairs[token(mode,depth+1,pair)] += 1
    molecule = Chem.MolFromSmiles(smiles)
    sites = [a.GetIdx() for a in molecule.GetAtoms() if a.GetAtomicNum()==0]
    path = Chem.GetShortestPath(molecule,*sites)[1:-1]
    degree = Counter(map(len,graph))
    counts = Counter(a.GetAtomicNum() for a in atoms)
    rot = md.CalcNumRotatableBonds(molecule)
    ring = md.CalcNumRings(molecule)
    asa = md.CalcLabuteASA(molecule)
    mr = Crippen.MolMR(molecule)
    mw = md.CalcExactMolWt(molecule)
    tpsa = md.CalcTPSA(molecule)
    if min(asa,mw,n,len(path))<=0:
        raise ValueError(smiles)
    scalar = [math.log(n),math.log(mw),mw/n,mr/n,mr/asa,mr/mw,asa/n,tpsa/n,tpsa/asa,
              md.CalcNumHBD(molecule)/n,md.CalcNumHBA(molecule)/n,Crippen.MolLogP(molecule)/n,
              md.CalcFractionCSP3(molecule),len(path)/n,rot/n,ring/n,
              md.CalcNumAromaticRings(molecule)/n, md.CalcNumHeterocycles(molecule)/n,
              np.mean(pi),np.mean([a.GetIsAromatic() for a in atoms]),
              np.mean([a.IsInRing() for a in atoms]),np.mean([k[-1] for k in kinds]),
              sum(a.GetFormalCharge() for a in atoms)/n, np.mean([abs(k[1]) for k in kinds]),
              *(degree[k]/n for k in (1,2,3,4)),*(counts[k]/n for k in VOCAB),*symmetry]
    return ({k:v/n for k,v in local.items()},{k:v/n for k,v in pairs.items()},scalar)


def main(root):
    path = root.parents[2]/SPSN
    if digest(path/'manifest.json')!=MANIFEST:
        raise ValueError('carrier source')
    m = read(path/'manifest.json')
    out = root/'chemical'
    out.mkdir()
    smi = {k:s for v in m['tasks'].values() for k,s,_ in v}
    store = {}
    for i,(k,s) in enumerate(sorted(smi.items())):
        if i%100==0:
            guard(root,0)
        f = path/'records'/(k+'.npz')
        if digest(f)!=m['record_sha256'][k]:
            raise ValueError('fingerprint source')
        with np.load(f) as a:
            on = np.flatnonzero(a['fp'])
        store[k] = (*periodic(s),dict.fromkeys(on.tolist(),1))
    for task,rows in m['tasks'].items():
        guard(root,0)
        keys = [row[0] for row in rows]
        wl,pair,chem,fp = zip(*(store[k] for k in keys))
        blocks = dict(chem=np.array(chem,dtype=np.float64),keys=np.array(keys,dtype='S64'))
        for k,values in zip(('wl','path','fp'),(wl,pair,fp)):
            counts = _sparse_counts(values)
            gram = _tanimoto(counts,counts)
            if not np.allclose(gram.diagonal(),1.) or not np.allclose(gram,gram.T):
                raise ValueError(k)
            blocks[k] = gram
        if not np.isfinite(blocks['chem']).all():
            raise ValueError('nonfinite chemical descriptors')
        with (out/(task+'.npz')).open('xb') as f:
            np.savez(f,**blocks)
        print(task,len(keys),len(chem[0]),flush=True)
    write(out/'manifest.json',{k:digest(out/(k+'.npz')) for k in m['tasks']})


if __name__=='__main__':
    main(Path(sys.argv[1]))
