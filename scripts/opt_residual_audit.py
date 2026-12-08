"""Check true zero-update controls and frozen readout inputs after formal prediction."""
from pathlib import Path
import numpy as np
from scripts.opt_residual import PARENT
from scripts.opt_registry import ITEM,ARMS,OUT,SPLITS,TASKS
from scripts.run_ua3d_base_ptmid_r1 import read,write


def audit(jobs):
    parent=read(PARENT/'jobs.json')
    summary={}
    active_total=0
    for task in TASKS:
        task_rows={}
        for fold,split in enumerate(read(SPLITS/(task+'.json'))['folds']):
            anchor=f'A/{task}/{fold}'
            pkey=f'BASE/{task}/{fold}'
            source=Path(parent['test'][pkey]['folder'])
            with (np.load(Path(jobs['test'][anchor]['folder'])/'predictions.npz',allow_pickle=False) as a,
                  np.load(source/'predictions.npz',allow_pickle=False) as ref):
                if any(not np.array_equal(a[k],ref[k]) for k in ('sample_keys','indices','y_true','availability','y_pred')):
                    raise ValueError('new A predictions differ from identical frozen parent')
                baseline=a['y_pred'];mask=a['surface_available'] if ITEM=='27' else np.ones(len(baseline),bool)
            active_total+=int(mask.sum())
            per_arm={}
            for arm in ARMS[1:]:
                k=f'{arm}/{task}/{fold}'
                fit=Path(jobs['fit'][k]['folder'])
                stats=read(fit/'statistics_source.json')
                if stats['train_rows']!=split['train_indices']:
                    raise ValueError('fit statistics used other rows or changed order')
                with np.load(Path(jobs['test'][k]['folder'])/'predictions.npz',allow_pickle=False) as p:
                    if ITEM=='27' and (not np.array_equal(p['surface_available'],mask) or
                        not np.array_equal(p['y_pred'][~mask],baseline[~mask])):
                        raise ValueError('surface eligibility or residual bypass')
                    err=p['y_pred'].astype(float)-p['y_true']
                    per_arm[arm]=dict(eligible=int(mask.sum()),missing=int((~mask).sum()),
                            eligible_mae=float(np.abs(err[mask]).mean()) if mask.any() else None,
                            eligible_rmse=float(np.sqrt(np.mean(err[mask]**2))) if mask.any() else None)
            task_rows[str(fold)]=per_arm
        summary[task]=task_rows
    if ITEM=='28' and active_total!=5875:
        raise ValueError('missing FP rows')
    write(OUT/'frozen_readout_audit.json',dict(parent=str(PARENT/'frozen.json'),train_statistics='verified',
                                 usable_rows=active_total,formal_rows_per_arm=5875,fold_diagnostics=summary))
