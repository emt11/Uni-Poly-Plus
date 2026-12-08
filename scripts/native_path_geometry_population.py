"""Confirm paired ETKDG coverage outside the pilot, retaining full coordinates."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from pathlib import Path
import json
import os
import shutil
import sys
import time

import numpy as np
from rdkit import Chem, rdBase
from scripts.native_path_geometry_pilot import PILOT, one_structure, save
from scripts.native_path_prepare import OLD, OUT, ROOT
from scripts.periodic_opt_features import _seeds

DEST = OUT / 'geometry_population'
RECORDS = DEST / 'structures'


def generate(unit):
    i,_ = unit
    save(RECORDS/f'{i:05}.started.json',dict(pid=os.getpid(),started=time.time(),index=i))
    return one_structure(unit, output=RECORDS)


def verify_record(folder, unit, record):
    i,smi = unit
    if (record['index'],record['smiles'],record['seeds']) != (i,smi,_seeds(smi)):
        raise ValueError('structure/seed mismatch')
    if len(record['default']) != 3 or len(record['random']) != 3:
        raise ValueError('paired generation count mismatch')
    slots = np.flatnonzero(np.array(record['random']) == 'valid')
    path = folder/f'{i:05}.npz'
    if path.exists() != bool(len(slots)):
        raise ValueError('coordinate archive mismatch')
    if len(slots):
        with np.load(path, allow_pickle=False) as raw:
            xyz, elements = raw['xyz_angstrom'], raw['elements']
            if (not np.array_equal(raw['slots'],slots) or xyz.shape!=(len(slots),len(elements),3)
                or not np.isfinite(xyz).all() or (elements<=0).any()):
                raise ValueError('invalid coordinate array or seed order')
    if (record['seam'] is None) != (len(slots)<2):
        raise ValueError('seam geometry availability mismatch')


def summarize(records):
    pairs = Counter()
    degrees = []
    valid = Counter()
    common = Counter()
    for record in records:
        a,b = (record[k].count('valid') for k in ('default','random'))
        valid.update({'default':a,'random':b})
        name = {(True,True):'both',(True,False):'default_only',(False,True):'random_only',
                (False,False):'neither'}[(a>=2,b>=2)]
        pairs[name]+=1
        if record['seam'] is not None:
            for k,site in record['seam'].items():
                common[k]+=site['common_valid']
            torsion = record['seam']['3']
            if torsion['common_valid']:
                degrees.append(torsion['median_pair_circular_degrees'])
    return dict(structures=len(records),valid_requests=dict(valid),requests_per_condition=len(records)*3,
                default_ge2=pairs['both']+pairs['default_only'],random_ge2=pairs['both']+pairs['random_only'],
                paired_ge2={k:pairs[k] for k in ('both','default_only','random_only','neither')},
                common_seam_sites=dict(common),structures_with_measurable_torsions=len(degrees),
                median_within_structure_pair_degrees=float(np.median(degrees)) if degrees else None)


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise ValueError('population preparation is CPU only')
    units = list(enumerate(json.loads((OLD/'identities.json').read_text())))
    pilot = dict(json.loads((PILOT/'sample.json').read_text())['units'])
    if len(units)!=3654 or len(pilot)!=24:
        raise ValueError('structure inventory mismatch')
    RECORDS.mkdir(exist_ok=False)
    save(DEST/'start.json',dict(cwd=str(ROOT),script=sys.argv,pid=os.getpid(),started=time.time(),workers=12,
                                rdkit=rdBase.rdkitVersion,new_requests=(len(units)-len(pilot))*3))
    for path in (Path(__file__),ROOT/'scripts/native_path_geometry_pilot.py'):
        shutil.copy2(path,DEST/path.name)
    readouts = {}
    for i,s in pilot.items():
        if units[i]!=(i,s):
            raise ValueError('pilot identity mismatch')
        readouts[i]=json.loads((PILOT/f'{i:05}.json').read_text())
        verify_record(PILOT,(i,s),readouts[i])
    pending = [unit for unit in units if unit[0] not in pilot]
    with ProcessPoolExecutor(max_workers=12) as pool:
        for record in pool.map(generate,pending,chunksize=1):
            i=record['index']
            verify_record(RECORDS,units[i],record)
            readouts[i]=record
    if set(readouts)!=set(range(len(units))):
        raise ValueError('incomplete population run')
    sizes=[Chem.MolFromSmiles(s).GetNumHeavyAtoms() for _,s in units]
    groups={'all':list(range(len(units))),'1-15':[i for i,n in enumerate(sizes) if n<=15],
            '16-30':[i for i,n in enumerate(sizes) if 15<n<=30],
            '31+':[i for i,n in enumerate(sizes) if n>=31],
            '31+_outside_pilot':[i for i,n in enumerate(sizes) if n>=31 and i not in pilot]}
    if [len(v) for v in groups.values()]!=[3654,1501,1501,652,628]:
        raise ValueError('size cohort identity mismatch')
    save(DEST/'results.json',dict(groups={k:summarize([readouts[i] for i in ids]) for k,ids in groups.items()},
         pilot_source=str(PILOT),new_source=str(RECORDS),ended=time.time()))


if __name__=='__main__':
    main()
