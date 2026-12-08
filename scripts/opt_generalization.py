"""Fold-local chemical proximity and unlabelled pretraining exposure, without property targets."""
import argparse
from collections import Counter,defaultdict
import fcntl
import json
from pathlib import Path
import time

import numpy as np
from rdkit import Chem,DataStructs
from scripts.opt_prepare_pt import ROOT,SOURCE,RUN,TOTAL,headroom
from scripts.path_degree_fold import CACHE,SPLITS,TASKS
from scripts.prepare_path_degree import inventory
from scripts.opt_recut_cache import qualify,make_views
from scripts.run_ua3d_base_ptmid_r1 import read,write

OUT=ROOT/'results/ua3d_optimization_20261124/generalization'
BINS=(.4,.6,.8)


def views_for(smi):
    checked={smi,Chem.MolToSmiles(Chem.MolFromSmiles(smi),canonical=True)}
    recut=make_views(smi).get('recut')
    if recut is not None:
        alt,order=recut
        if qualify(smi,alt,order):
            checked.add(alt)
            checked.add(Chem.MolToSmiles(Chem.MolFromSmiles(alt),canonical=True))
    return checked


def wait_resources():
    while not headroom():
        time.sleep(5)


def build():
    if (OUT/'manifest.json').exists():
        raise FileExistsError(OUT/'manifest.json')
    source,fp=inventory()
    if source!=read(CACHE/'rows.json'):
        raise ValueError('FP/source and downstream materialized input identities')
    identities=sorted({row['smiles'] for rows in source.values() for row in rows})
    views={}
    for i,s in enumerate(identities):
        if i%64==0:
            wait_resources()
        views[s]=views_for(s)
    allowed=set().union(*views.values())
    exposure=Counter()
    keys=np.load(RUN/'pt_templates/keys.npy',allow_pickle=False)
    rows=np.load(RUN/'pt_templates/source_rows.npy',allow_pickle=False)
    cursor=0
    with (SOURCE/'records.jsonl').open() as stream:
        for line in stream:
            record=json.loads(line)
            if cursor>=TOTAL:
                break
            if record['source_index']==rows[cursor]:
                if bytes.fromhex(record['sample_key'])!=keys[cursor].tobytes() or record['pretrain_role']!='train':
                    raise ValueError('pretraining registry/source identity')
                s=record['normalized_smiles']
                if s in allowed:
                    exposure[s]+=1
                cursor+=1
    if cursor!=TOTAL:
        raise ValueError('PT population coverage')
    counts={}
    for task in TASKS:
        entries=source[task]
        bits=[DataStructs.CreateFromBinaryText(fp[task,r['row']]) for r in entries]
        if any(f.GetNumBits()!=2048 or not f.GetNumOnBits() for f in bits):
            raise ValueError('binary Morgan schema')
        folds={}
        for fold,split in enumerate(read(SPLITS/(task+'.json'))['folds']):
            train=sorted(split['train_indices'])
            valid=set(split['validation_indices'])
            test=sorted(split['test_indices'])
            if set(train)&set(test) or valid&set(test) or set(train)&valid or len(set(train)|set(test)|valid)!=len(entries):
                raise ValueError('role overlap or missing rows')
            train_bits=[bits[i] for i in train]
            train_smiles={entries[i]['smiles'] for i in train}
            train_views=set().union(*(views[s] for s in train_smiles))
            fold_rows=[]
            for row in test:
                e=entries[row]
                similar=np.asarray(DataStructs.BulkTanimotoSimilarity(bits[row],train_bits))
                j=int(similar.argmax())
                nearest=float(similar[j])
                s=e['smiles']
                fold_rows.append(dict(row=row,key=e['key'],smiles=s,nearest_train=train[j],tanimoto=nearest,
                     bin=int(np.searchsorted(BINS,nearest,side='right')),train_exact=s in train_smiles,
                     train_verified_view=bool(views[s]&train_views),pt_exact=exposure[s],
                     pt_downstream_views=sum(exposure[v] for v in views[s])))
            folds[str(fold)]=fold_rows
        counts[task]=len(entries)
        write(OUT/(task+'.json'),folds)
    write(OUT/'manifest.json',dict(status='FROZEN',time=time.time(),rows=counts,total=sum(counts.values()),pt=cursor,
                    cutpoints=BINS,identities=len(identities),fitted='same task, same fold train only',target_reads=0))


def scan(item):
    directory=ROOT/'results/ua3d_path_degree_20261124/r1' if item=='01' else OUT.parent/item/'r1'
    res=read(directory/'results.json')
    jobs=read(directory/'jobs.json')
    manifest=read(OUT/'manifest.json')
    if item=='01':
        control='C'
    elif item=='06':
        control='BASE'
    else:
        from scripts.opt_registry import CONTROL
        control=CONTROL
    stats={}
    for arm in res['formal']:
        stats[arm]={}
        for task in TASKS:
            errors=defaultdict(list)
            cohorts=read(OUT/(task+'.json'))
            for fold,records in cohorts.items():
                job=jobs['test'][f'{arm}/{task}/{fold}']
                path=Path(job['folder'])/'predictions.npz'
                if item!='01' and manifest['time']>=job['start']:
                    raise ValueError('chemical strata manifest was not frozen before TEST')
                with np.load(path,allow_pickle=False) as p:
                    if ([e['row'] for e in records]!=p['indices'].tolist() or [e['key'] for e in records]!=p['sample_keys'].tolist()
                        or [e['smiles'] for e in records]!=p['smiles'].tolist()):
                        raise ValueError('chemical stratum formal row mismatch')
                    for e,err in zip(records,p['y_pred'].astype(float)-p['y_true']):
                        errors['tanimoto_'+str(e['bin'])].append(err)
                        errors['train_exact_'+str(int(e['train_exact']))].append(err)
                        errors['train_view_'+str(int(e['train_verified_view']))].append(err)
                        errors['pt_exact_'+str(int(e['pt_exact']>0))].append(err)
                        errors['pt_view_'+str(int(e['pt_downstream_views']>0))].append(err)
            groups={}
            for name,levels in [('tanimoto',4),('train_exact',2),('train_view',2),('pt_exact',2),('pt_view',2)]:
                if sum(len(errors[f'{name}_{i}']) for i in range(levels))!=manifest['rows'][task]:
                    raise ValueError('chemical stratum coverage')
                for i in range(levels):
                    key=f'{name}_{i}'
                    e=np.asarray(errors[key])
                    groups[key]=dict(n=len(e),mae=float(np.abs(e).mean()) if len(e) else None,
                                     rmse=float(np.sqrt(np.mean(e**2))) if len(e) else None)
            stats[arm][task]=groups
    for arm in stats:
        for task,groups in stats[arm].items():
            for group,value in groups.items():
                ref=stats[control][task][group]
                if value['n']!=ref['n']:
                    raise ValueError('unpaired distribution bin')
                for metric in ('mae','rmse'):
                    value[metric+'_minus_control']=value[metric]-ref[metric] if value['n'] else None
    target=OUT/'01_posthoc.json' if item=='01' else directory/'chemical_generalization.json'
    write(target,dict(item=item,control=control,posthoc=item=='01',manifest=str(OUT/'manifest.json'),tasks=stats))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['prepare']+[f'{i:02d}' for i in range(1,29)])
    args=p.parse_args()
    with (OUT/'writer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.mode=='prepare':
            build()
        else:
            scan(args.mode)
