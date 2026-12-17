"""Shared inventory of the electronic response experiment."""
import csv
import json
import numpy as np
from scripts.chain_common import (ROOT, SOURCE, TASKS, OUT as CHAIN, SEEDS, CACHE,
                                  sha256, write, read_json, require)
from scripts.ph_stability_devices import GPU_UUIDS

RUN='ua3d_response_20261212/r1'
OUT,LOG=ROOT/'results'/RUN,ROOT/'logs'/RUN
ARMS=('A','O','Q','D','L','S','U')
AUX=('R','B42','B142','B242')
PAIRS=('L-O','O-A','Q-O','D-Q','L-D','L-S','L-U')
GROUPS=[(a,s) for s in SEEDS for a in ARMS]+[(a,42) for a in AUX]
PT=[(a,s) for s in SEEDS for a in ('A','O')]
PARENT_SHA='420af11723c79b33744cc449670e5efcb1fbfd1f7fdf891ea9ed2838ebe6786c'


def checked(p,h):
    require(sha256(p)==h,f'changed file {p}')
    return p


def parent(a):
    return a if a in AUX else None if a=='U' else 'F'


def partitions(g,part):
    for ti,t in enumerate(TASKS):
        for f in range(5):
            if (ti+f)%4==part:
                yield t,f


def pt_arm(a):
    return 'A' if a=='A' else 'O'


def read_features(t,rows,inputs,device):
    import torch
    table={}
    for folder,subset in ((CHAIN/'structure',('gram','x')),(CHAIN/'geometry',('M',)),
                          (OUT/'axis',('fp','A','O','comp','density','backbone')),(OUT/'electronic',None)):
        p=folder/f'{t}.npz'
        with np.load(checked(p,inputs[str(p.relative_to(ROOT))])) as data:
            require(data['keys'].tolist()==[r['key'] for r in rows],p)
            for k in (subset or set(data.files)-{'keys'}):
                a=data[k]
                require(k not in table and np.isfinite(a).all(),k)
                table[k]=torch.as_tensor(a,device=device)
    return table


def read_y(task,f,idx,rows,role):
    wanted=set(idx)
    y={}
    with (ROOT/SOURCE/f'{task}.jsonl').open() as stream:
        for i,line in enumerate(stream):
            if i in wanted:
                r=json.loads(line)
                require((r['original_row'],r['sample_key'],r['fold_membership'][f])==
                        (i,rows[i]['key'],{'fold':f,'role':role}),'fold label identity')
                y[i]=float(r['label'])
    a=np.array([y[j] for j in idx])
    require(len(wanted)==len(a) and np.isfinite(a).all(),'labels')
    return a


def dump(file,rows,idx,y,estimate):
    with file.open('x',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['row','y_true','y_pred','sample_key','geometry_available'])
        for i,v,p in zip(idx,y,estimate,strict=True):
            writer.writerow([i,float(v),float(p),rows[i]['key'],int(rows[i]['available'])])
