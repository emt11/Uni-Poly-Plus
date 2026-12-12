"""Label-free, single-point, closed-shell trimer features. No task JSONL access."""
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

BOHR = 0.529177210903
HARTREE = 27.211386245988


def structures(project, target):
    from src.dataset.spsn import DOWN
    from src.dataset.ua3d_ph_r2 import StructureReader
    manifest = project/'results/ua3d_spsn_20261211/r1/input_r2/manifest.json'
    seen, charges, elements = {}, Counter(), Counter()
    reader = StructureReader(project/DOWN)
    target.mkdir()
    for rows in json.loads(manifest.read_text())['tasks'].values():
        for k,s,ok in rows:
            if k != hashlib.sha256(s.encode()).hexdigest() or seen.setdefault(k,(s,ok)) != (s,ok):
                raise ValueError(k)
    rows = {}
    try:
        for k,(s,ok) in sorted(seen.items()):
            if not ok:
                continue
            record = reader.get(k)
            if record.normalized_smiles != s or record.final_geometry_status != 'PASS':
                raise ValueError(k)
            a = record.trimer
            z = a.trimer_atomic_number.numpy().ravel().astype(np.int32)
            xyz = a.trimer_pos.numpy().astype(np.float64)
            q = int(a.trimer_formal_charge.sum())
            middle = a.trimer_ru_offset.numpy().ravel() == 0
            if xyz.shape != (len(z),3) or not np.isfinite(xyz).all() or min(z) < 1 or not middle.any():
                raise ValueError(k)
            charges[(q, int((z.sum()-q)%2))] += 1
            elements.update(z.tolist())
            path = target/(k+'.npz')
            np.savez(path,z=z,xyz=xyz,charge=q,middle=middle)
            rows[k] = (len(z),hashlib.sha256(path.read_bytes()).hexdigest())
    finally:
        reader.close()
    if len(rows)!=3646 or len(seen)!=3654:
        raise ValueError('unexpected molecule count')
    (target/'index.json').write_text(json.dumps(rows,sort_keys=True))
    print(len(rows),charges,elements, np.percentile([v[0] for v in rows.values()],[0,50,95,100]))


def sp(path, sha):
    from tblite.interface import Calculator, TBLiteRuntimeError
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(path)
    with np.load(path) as d:
        z,xyz,q,mid = d['z'],d['xyz'],int(d['charge']),d['middle']
    if (z.sum()-q)%2 or q:
        return None, 'charged or odd-electron structure'
    calc = Calculator('GFN2-xTB',z,xyz/BOHR,charge=float(q),uhf=0)
    calc.set('verbosity',0)
    calc.set('max-iter',250)
    try:
        result = calc.singlepoint()
    except TBLiteRuntimeError as exc:
        if 'converg' in str(exc).lower():
            return None, str(exc)
        raise
    occ = result.get('orbital-occupations')
    ev = result.get('orbital-energies')*HARTREE
    chg = result.get('charges')
    dipole = result.get('dipole')
    if (not all(np.isfinite(t).all() for t in (ev,occ,chg,dipole))
            or abs(chg.sum()-q)>1e-4 or ev.ndim!=1 or (np.diff(ev)<-1.e-7).any()):
        raise ValueError(path)
    k = int(round(occ.sum()/2))
    if abs(k*2-occ.sum())>1.e-4 or k<2 or k+2>len(ev):
        raise ValueError('orbital count')
    homo,lumo = ev[k-1:k+1]
    stats = chg[mid & (z>1)]
    dip = np.linalg.norm(dipole)
    return [homo,lumo,lumo-homo,(homo+lumo)/2,homo-ev[k-2],ev[k+1]-lumo,
            stats.min(),stats.max(),stats.std(),np.abs(stats).mean(),dip,dip/len(z)], None


def pilot(folder):
    begin = time.monotonic()
    structures(folder.parents[3],folder/'all_atoms')
    d = folder/'all_atoms'
    rows = json.loads((d/'index.json').read_text())
    records = {}
    for k,(_,sha) in list(rows.items())[:32]:
        t = time.monotonic()
        values, reason = sp(d/(k+'.npz'),sha)
        records[k] = dict(values=values,missing=reason,seconds=time.monotonic()-t)
        print(k[:8], (values or [])[:3],reason,records[k]['seconds'],flush=True)
    (folder/'pilot.json').write_text(json.dumps(records,allow_nan=False,indent=2))
    print('wall seconds',time.monotonic()-begin)


if __name__=='__main__':
    pilot(Path(sys.argv[1]))
