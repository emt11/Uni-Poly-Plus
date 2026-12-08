"""Verify the actual coefficient schedule or residual counts, then audit frozen label strata."""
import json
import math
from pathlib import Path

import numpy as np
from scripts.opt_registry import ITEM,ARMS,TASKS,OUT,SPLITS
from scripts.run_ua3d_base_ptmid_r1 import read,write
from src.training.ua2d_a020_fp_fusion import transform


def audit(jobs,frozen):
    strata={}
    for arm in ARMS:
        strata[arm]={}
        for task in TASKS:
            errors=[[],[],[]]
            for fold,data in enumerate(read(SPLITS/(task+'.json'))['folds']):
                k=f'{arm}/{task}/{fold}'
                history=Path(jobs['fit'][k]['folder'])/'objective_diagnostics.jsonl'
                rows=[json.loads(line) for line in history.read_text().splitlines()]
                n=len(data['train_indices'])
                if len(rows)!=70 or any(x['steps']!=(n+23)//24 for x in rows):
                    raise ValueError('observed objective schedule')
                if not math.isclose(sum(x['coefficient_sum'] for x in rows[10:])/sum(x['steps'] for x in rows[10:]),.08,abs_tol=1e-12):
                    raise ValueError('joint average coefficient')
                if ITEM=='23':
                    if any(sum(x['train_residual_bins'])!=n for x in rows):
                        raise ValueError('train residual distribution coverage')
                    prediction=Path(jobs['test'][k]['folder'])/'predictions.npz'
                    with np.load(prediction,allow_pickle=False) as p:
                        z=transform(p['y_true'].astype(float),frozen['units'][k]['scaler'])
                        diff=p['y_pred'].astype(float)-p['y_true']
                        for i,mask in enumerate((z< -1,(z>=-1)&(z<=1),z>1)):
                            errors[i].extend(diff[mask])
            if ITEM=='23':
                strata[arm][task]=[dict(n=len(e),mae=float(np.mean(np.abs(e))) if e else None,
                                  rmse=float(np.sqrt(np.mean(np.square(e)))) if e else None) for e in errors]
    if ITEM=='23':
        for t in TASKS:
            for a,b in zip(strata[ARMS[1]][t],strata[ARMS[0]][t]):
                if a['n']!=b['n']:
                    raise ValueError('unmatched formal strata')
                for name in ('mae','rmse'):
                    a[name+'_minus_control']=a[name]-b[name] if a['n'] else None
        write(OUT/'train_label_strata.json',strata)
