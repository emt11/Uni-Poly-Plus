"""Prepare PolyConFM evaluation splits on the project's unchanged eight cohorts."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random

import numpy as np
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/ua3d_polyconfm_20261211/r1'
LOG = ROOT / 'logs/ua3d_polyconfm_20261211/r1'
DIRECT = ROOT / 'data/processed/mcl_ph_r4_20260930/downstream_direct_01.staging'
TASKS = ('eea','egb','egc','ei','eps','nc','xc','eat')
PARENTS = {
    'BASE': ('results/ua3d_ph_stability_20261210/r1/pt/A/pt42/attempt-01/output/deploy.pt',
             'f1cc0c721745091e87bf13ce1c53f139a66284bc623e23455e1c201d4261435e'),
    'ADD256': ('results/ua3d_optimization_20261124/26/r1/pretrain/ADD256/attempt1/step10000.pt',
               'a6e5233d9a77ffdc5d9005f091955e88913454bb0e5312d1786e34e8789212db'),
}


def digest(path):
    with open(path,'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_name(path.name+'.pending')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False)+'\n')
    tmp.replace(path)


def active_scope(registration):
    units = registration['units']
    amendment = OUT / 'scope-r2.json'
    if not amendment.is_file():
        return dict(enumerate(units)), TASKS
    scope = json.loads(amendment.read_text())
    indices = [i for i, unit in enumerate(units) if unit['task'] != 'egc']
    tasks = tuple(task for task in TASKS if task != 'egc')
    if (scope['registration_sha256'] != digest(OUT / 'registration.json')
            or scope['revision'] != 'r2' or scope['active_indices'] != indices
            or scope['active_tasks'] != list(tasks) or scope['excluded_task'] != 'egc'
            or scope['ft'] != len(indices) or scope['test'] != len(indices)):
        raise ValueError('scope amendment differs from the frozen unit identities')
    return {i: units[i] for i in indices}, tasks


def rows(task):
    return [json.loads(line) for line in (DIRECT/f'{task}.jsonl').read_text().splitlines()]


def grouping(smiles):
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    canonical = [Chem.MolToSmiles(m) for m in mols]
    if len(set(canonical)) != len(mols):
        raise ValueError('duplicate chemistry within a task')
    scaffolds = {}
    for i,mol in enumerate(mols):
        scaffolds.setdefault(MurckoScaffold.MurckoScaffoldSmiles(mol=mol,includeChirality=False),[]).append(i)
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=1024)
    fps = [generator.GetFingerprint(m) for m in mols]
    distances = np.concatenate([1-np.asarray(DataStructs.BulkTanimotoSimilarity(fp,fps[:i]))
                                for i,fp in enumerate(fps) if i])
    return {'cluster': [list(g) for g in Butina.ClusterData(distances,len(fps),0.4,isDistData=True)],
            'scaffold': list(scaffolds.values())}


def folds(units):
    bins = [[] for _ in range(5)]
    for group in units:
        min(bins,key=len).extend(group)
    return bins


def rotate(bins, fold):
    v = (fold+1)%5
    return {'test':bins[fold],'valid':bins[v],
            'train':[row for i,g in enumerate(bins) if i not in (fold,v) for row in g]}


def holdout(groups, n):
    # Large common groups enter training. Reserve two whole groups for OOD evaluation.
    groups = sorted(groups,key=lambda g:(-len(g), min(g)))
    train=[]
    while len(groups)>2 and abs(len(train)+len(groups[0])-0.8*n)<=abs(len(train)-0.8*n):
        train.extend(groups.pop(0))
    partitions = [[],[]]
    for group in groups:
        min(partitions,key=len).extend(group)
    return dict(train=train,valid=partitions[0],test=partitions[1])


def prepare():
    if (OUT/'registration.json').exists():
        raise FileExistsError('registered campaign already exists')
    for path,expected in PARENTS.values():
        if digest(ROOT/path)!=expected:
            raise ValueError(path)
    units=[]; split_files={}; audits={}
    for task in TASKS:
        raw_path=ROOT/f'data/raw/smi_{task}.csv'
        with raw_path.open() as f:
            raw=list(csv.reader(f))[1:]
        cohort=rows(task); n=len(raw)
        if len(cohort)!=n or any((i,s,float(y))!=(r['original_row'],r['source_smiles'],float(r['label']))
                                 for i,((s,y),r) in enumerate(zip(raw,cohort))):
            raise ValueError(f'raw / feature source mismatch: {task}')
        groups=grouping([s for s,_ in raw])
        splits={}
        def add(protocol,repeat,fold,parts,blocks):
            membership={}
            for role,ids in parts.items():
                if len(ids)<2 or any(i in membership for i in ids) or len(ids)!=len(set(ids)):
                    raise ValueError((task,protocol,role))
                membership.update(dict.fromkeys(ids,role))
            if sorted(membership)!=list(range(n)) or any(len({membership[i] for i in g})!=1 for g in blocks):
                raise ValueError('omitted rows or group leakage')
            name=f'{protocol}/{repeat}/{fold}'
            splits[name]=parts
            seeds=range(5) if protocol.endswith('_holdout') else [0]
            for seed in seeds:
                for model in PARENTS:
                    units.append(dict(task=task,model=model,split=name,ft_seed=seed,
                                      id=f'{protocol}/{task}/r{repeat}f{fold}/s{seed}/{model}'))
        singles=[[i] for i in range(n)]
        random.Random(42).shuffle(singles)
        conventional=folds(singles)
        for k in range(5):
            add('regular',0,k,rotate(conventional,k),singles)
        for mode,blocks in groups.items():
            add(mode+'_holdout',0,0,holdout(blocks,n),blocks)
            order=blocks.copy()
            for rep in range(5):
                if mode=='cluster':
                    order=blocks.copy()
                random.Random(rep).shuffle(order)
                allocation=folds(order)
                for k in range(5):
                    add(mode+'_cv',rep,k,rotate(allocation,k),blocks)
        path=OUT/'splits'/f'{task}.json'
        save(path,splits);split_files[task]=digest(path)
        audits[task]=dict(rows=n,raw_sha256=digest(raw_path),carrier_sha256=digest(DIRECT/f'{task}.jsonl'),
                          groups={k:len(v) for k,v in groups.items()},
                          sizes={k:{part:len(ids) for part,ids in v.items()} for k,v in splits.items()})
    if len(units)!=1040 or len(set(x['id'] for x in units))!=1040:
        raise ValueError('matrix coverage')
    save(OUT/'registration.json',dict(parents=PARENTS,units=units,split_sha256=split_files,
         cohorts=audits,rdkit=rdBase.rdkitVersion,pt=0,ft=len(units),test=len(units),
         protocols='project-defined holdouts and regular; public CV algorithm; whole project cohorts'))


if __name__=='__main__':
    prepare()
