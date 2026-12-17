"""Inspect existing downstream Trimer views and representation ambiguity without labels."""
from collections import Counter
from itertools import combinations
import hashlib
import time

import numpy as np
from results.ua3d_chainwindow_20261211.trimer_only.review.verify_geometry import (
    MEASUREMENTS, physical_sites, measurements)
from scripts.chain_common import ROOT, OUT, CACHE, SOURCE, TRIMER, read_json, sha256, write, require
from src.dataset.ua3d_ph_r2 import StructureReader


def summarize(rows):
    totals = np.array([info['converged'] for info in rows])
    values = {k: [value for row in rows for value in row['diffs'][k]] for k in MEASUREMENTS.values()}
    return dict(n=len(rows), valid_views=sum(x['n'] for x in rows), c0_converged=sum(x['c0'] for x in rows),
                converged=int(totals.sum()), none=int((totals==0).sum()),
                stats={k:dict(n=len(v), quartiles=np.percentile(v,[25,50,75]).tolist()) for k,v in values.items()})


def analyze(source, key, item):
    file = TRIMER/'downstream_geometry_r2/records'/f'{key}.npz'
    receipt = read_json(file.with_suffix('.json'))
    require(sha256(file)==receipt['archive_sha256']==item['raw_sha256'],key)
    with np.load(file) as data:
        full = source.get(key).trimer.trimer_pos.numpy()
        require(hashlib.sha256(full.tobytes()).hexdigest()==item['c0_sha256'],key)
        views = [full[data['trimer_atom_index']]]+[data[f'pos{i}'] for i in item['slots']]
        bonds = np.c_[data['edge_index'].T,data['bond_type']]
        groups = physical_sites(bonds,data['ru_offset'])
    diffs={}
    for group, label in MEASUREMENTS.items():
        sites=np.asarray(sorted(groups[group]),int)
        observations=[measurements(x.astype(float),sites) for x in views]
        diffs[label]=[]
        for (a,va),(b,vb) in combinations(observations,2):
            d=np.abs((a-b)[va & vb])
            if len(d):
                if 'torsion' in label:
                    d=np.minimum(d,360.-d)
                diffs[label].append(float(d.mean()))
    c0 = int(receipt['frozen0']['mmff_converged'])
    nconv = c0+sum(int(receipt['starts'][str(i)]['mmff_converged']) for i in item['slots'])
    return dict(diffs=diffs,n=len(views),c0=c0,converged=nconv)


def main():
    path=TRIMER/'fit/inputs/manifest.json'
    data=read_json(path)
    reader=StructureReader(ROOT/SOURCE)
    records={}
    try:
        for k,item in data['structures'].items():
            if item['C0']:
                records[k]=analyze(reader,k,item)
            if len(records)%500==0:
                pressure=float(open('/proc/pressure/io').readlines()[1].split()[1].split('=')[1])
                if pressure>2:
                    time.sleep(3)
                print(len(records))
    finally:
        reader.close()
    tasks={}
    folds=read_json(OUT/'parents.json')['folds']
    for task,rows in read_json(CACHE/'rows.json').items():
        result=summarize([records[r['key']] for r in rows if r['available']])
        with np.load(OUT/'structure'/f'{task}.npz') as st:
            gram=st['gram']
            equivalent=gram>=1-1.e-12
            result['different_key_same_periodic_features']=int(np.triu(equivalent,1).sum())
            result['cross_fold_identical_features']=sum(int(equivalent[np.ix_(v['test'],v['train'])].any(axis=1).sum())
                                     for k,v in folds.items() if k.startswith(task+'/'))
        with np.load(OUT/'geometry'/f'{task}.npz') as g:
            active=np.array([r['available'] for r in rows])
            s,m,d=[g[k][active] for k in 'SMD']
            result['median_cos_single_mean']=float(np.median((s*m).sum(axis=1)))
            result['median_fraction_squared_norm_dispersion']=float(np.median((d[:,m.shape[1]:]**2).sum(axis=1)))
        tasks[task]=result
    unique=summarize(list(records.values()))
    print(unique)
    write(OUT/'geometry_audit.json',dict(unique=unique,tasks=tasks,manifest_sha=sha256(path),
               helper_sha=sha256(TRIMER/'review/verify_geometry.py')))


if __name__=='__main__':
    main()
