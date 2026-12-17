"""Recompute the complete registered experiment from original-row TEST CSVs."""
from collections import Counter
import csv
import json
import math
from pathlib import Path
from statistics import fmean, stdev
import sys
import time
import numpy as np
from scripts.add_response_common import (TASKS, ROOT, OUT, ROOTS, LOG, HISTORICAL_BASE, require, sha256,
    write, read_json, digest, inventory)
from scripts.add_response_manifest import receipts, cpu, code
from scripts.add_response_controller import wait_for_receipt
from scripts.ph_stability_eval import load_cohort, prediction_scores


def variance_terms(pred, truth):
    """Balanced two-factor decomposition. Scaled by this fold's SST."""
    x = np.asarray(pred, dtype=np.float64)
    y = np.asarray(truth, dtype=np.float64)
    require(x.ndim==3 and x.shape[-1]==len(y) and np.isfinite(x).all() and np.isfinite(y).all(),
            'unpaired predictions')
    sst = float(np.sum((y-y.mean())**2))
    require(sst>0, 'undefined R2')
    mu = x.mean((0,1))
    a = x.mean(axis=1,keepdims=True)-mu
    b = x.mean(axis=0,keepdims=True)-mu
    res = x-mu-a-b
    def squared(u):
        return float(np.square(u).sum(-1).mean()/sst)
    terms = dict(common=squared(mu-y), V=squared(x-mu), first=squared(a), second=squared(b),
                 interaction=squared(res), loss=squared(x-y))
    require(math.isclose(terms['interaction']+terms['first']+terms['second'],terms['V'],abs_tol=1e-12)
            and math.isclose(terms['common']+terms['V'],terms['loss'],abs_tol=1e-12),'SST decomposition failed')
    return terms


def gates(grid,task_grid,v,reference_v):
    x = np.asarray(grid,dtype=np.float64)
    scores = np.asarray(task_grid,dtype=np.float64)
    require(x.ndim==2 and min(x.shape)>=2 and scores.shape==(len(TASKS),*x.shape) and
            np.isfinite(x).all() and np.isfinite(scores).all(), 'incomplete crossed run')
    mean = fmean(x.ravel())
    spread = {t:float(np.ptp(s)) for t,s in zip(TASKS,scores,strict=True)}
    pt_sd = max(map(stdev,x.T))
    pt_range,ft_range = float(np.ptp(x,axis=0).max()),float(np.ptp(x,axis=1).max())
    checks = dict(all_above_0810=bool(x.min()>.810),pt_sd=pt_sd<=.003,pt_range=pt_range<=.005,
                  ft_range=ft_range<=.005,tasks=max(spread.values())<=.020,variance=v<=.5*reference_v)
    return dict(mean=mean,sd=stdev(x.ravel()),minimum=float(x.min()),maximum=float(x.max()),
                pt_sd_max=pt_sd,pt_means_sd=stdev(x.mean(axis=1)),pt_range=pt_range,ft_range=ft_range,
                task_ranges=spread,delta_vs_base=mean-HISTORICAL_BASE,
                performance_pass=mean-HISTORICAL_BASE>=.010,target_met=all(checks.values()),
                checks=checks,variance_reduction=1-v/reference_v if reference_v>0 else None)


def read_predictions(path, cohort, fold):
    score = prediction_scores(path,cohort,fold)
    with path.open(newline='') as f:
        rows=list(csv.DictReader(f))
    require([int(r['row']) for r in rows]==cohort['folds'][fold]['test'],'row order')
    return score,np.array([float(r['y_pred']) for r in rows],dtype=np.float64)


def neural(stage, cohort):
    frozen_path = OUT/f'frozen_{stage}.json'
    seal = read_json(OUT/f'seal_{stage}.json')
    frozen = read_json(frozen_path)
    require(seal['sha256']==sha256(frozen_path) and code()==seal['code'] and
            frozen['registration']==sha256(OUT/f'register_{stage}.json') and
            frozen['units'].keys()==inventory(stage).keys(), 'frozen registry')
    jobs = receipts('test_'+stage,frozen['units'])
    scores, predictions, hashes = {},{},{}
    for key, entry in frozen['units'].items():
        task,f = entry['config']['task'],entry['config']['fold']
        cell=key.rsplit('/',2)[0]
        path=OUT/'test'/key
        state=read_json(path/'consumption.json')
        job=jobs['test_'+stage+'/'+key]
        require(job['pid']==state['pid'] and frozen['time']<job['started']<=state['started']<state['ended']<=job['ended']
                and state['complete'] and state['test_rows']==len(entry['indices']) and
                state['attempted']==state['train_rows']==state['validation_rows']==0,'TEST timing or count '+key)
        require(seal['units'][key]==digest(entry) and entry['sha256']==sha256(Path(entry['best']))
                and read_json(path/'config.json')==entry['config'], 'BEST identity '+key)
        csv_path=path/'predictions.csv'
        score,values=read_predictions(csv_path,cohort[task],f)
        metrics=read_json(path/'metrics.json')
        require(all(math.isclose(metrics[k],score[k],rel_tol=1e-11,abs_tol=1e-11)
                    for k in ('r2','rmse','mae')), 'metric mismatch '+key)
        hashes[key]=sha256(csv_path)
        scores.setdefault(cell,{}).setdefault(task,{})[str(f)]=score
        predictions.setdefault(cell,{})[task,f]=values
    return scores,predictions,hashes


def gp(cohort,scores,predictions,hashes):
    archive=read_json(LOG/'audit_gp/main.log')
    require(archive['rows']==211500 and len(archive['groups'])==36,'incomplete GP cohort')
    keys=[f'P{root}/{seed}/{part}' for root in ROOTS for seed in (42,43) for part in range(4)]
    jobs=receipts('fit_gp',keys)
    receipts('test_gp',keys)
    freeze=read_json(OUT/'gp/frozen.json')['time']
    for group,g in archive['groups'].items():
        arm,source,seed,order=group.split('/')
        cell = '/'.join((arm,source,seed)) if source[1:]==order[1:] else group
        scores[cell],predictions[cell]={},{}
        for task in TASKS:
            scores[cell][task]={}
            for fold in range(5):
                key=f'{group}/{task}/{fold}'
                part=(TASKS.index(task)+fold)%4
                for action in ('fit','test'):
                    job=jobs[f'{action}_gp/{source}/{seed}/{part}']
                    folder=OUT/'gp'/action/key
                    att=read_json(folder/'attempt.json')
                    end=read_json(folder/'done.json')['end']
                    require(att['pid']==job['pid'] and job['started']<=att['time']<=end<=job['ended'] and
                            (job['ended']<freeze if action=='fit' else job['started']>freeze), 'GP process '+key)
                path=OUT/'gp/test'/key/'predictions.csv'
                score,y=read_predictions(path,cohort[task],fold)
                require(score==g['tasks'][task]['folds'][str(fold)],'GP readback '+key)
                scores[cell][task][str(fold)] = score
                predictions[cell][task,fold] = y
                hashes[key]=sha256(path)


def cell_metrics(scores):
    cells={}
    for cell,table in scores.items():
        require(set(table)==set(TASKS),'incomplete task inventory')
        tasks={}
        for task in TASKS:
            values=[table[task][str(f)]['r2'] for f in range(5)]
            tasks[task]=dict(mean=fmean(values),sd=stdev(values),folds=table[task])
        cells[cell]=dict(tasks=tasks,macro=fmean(x['mean'] for x in tasks.values()))
    return cells


def factorial(cohort,predictions,keys):
    result={}
    for task in TASKS:
        for f in range(5):
            rows=cohort[task]
            y=[rows['rows'][i]['label'] for i in rows['folds'][f]['test']]
            result[f'{task}/{f}']=variance_terms([[predictions[key][task,f] for key in line] for line in keys],y)
    terms={k:fmean(r[k] for r in result.values()) for k in next(iter(result.values()))}
    return dict(terms=terms,folds=result)


def paired(cells,keys,reference):
    require(len(keys)==len(reference)>0,'unpaired runs')
    matched=list(zip(keys,reference,strict=True))
    require(all(a.split('/')[1:]==b.split('/')[1:] for a,b in matched),'root or FT pairing')
    changes=[cells[a]['macro']-cells[b]['macro'] for a,b in matched]
    tasks={t:fmean(cells[a]['tasks'][t]['mean']-cells[b]['tasks'][t]['mean'] for a,b in matched) for t in TASKS}
    return dict(delta=fmean(changes),sd=stdev(changes),changes=changes,task_delta=tasks,
                positive_pairs=sum(x>0 for x in changes),positive_gain=fmean(changes)>.003)


def summarize(stage,cohort,cells,predictions,pairs):
    sources = ['F','R'] if stage=='p123' else [f'P{x}' for x in ROOTS]
    arms = list(dict.fromkeys(x.split('/')[0] for x in cells))
    keys, results = {},{}
    for arm in ['A50']+[a for a in arms if a!='A50']:
        grid=[[f'{arm}/{s}/{f}' for f in (42,43)] for s in sources]
        keys[arm]=sum(grid,[])
        variance=factorial(cohort,predictions,grid)
        scores=[[cells[k]['macro'] for k in row] for row in grid]
        tasks=[[[cells[k]['tasks'][t]['mean'] for k in row] for row in grid] for t in TASKS]
        v=variance['terms']['V']
        parent_v=v if arm=='A50' else results['A50']['variance']['terms']['V']
        summary=gates(scores,tasks,v,parent_v)
        require(abs(1-summary['mean']-variance['terms']['loss'])<1.e-10,'macro identity')
        results[arm]=dict(**summary,grid=grid,variance=variance,macro=scores,
                          tasks={t:fmean(np.asarray(x).ravel()) for t,x in zip(TASKS,tasks,strict=True)})
    effects={}
    for contrast in pairs:
        candidate,parent=contrast.split('-')
        effects[contrast]=paired(cells,keys[candidate],keys[parent])
    extra={}
    if stage=='p123':
        for p in ('30','10'):
            extra['BminusA_'+p+'_vs_50']=effects['B'+p+'-A'+p]['delta']-effects['B50-A50']['delta']
    else:
        grid=[[f'D/{s}/42'+('' if s==o else '/O'+o[1:]) for o in sources] for s in sources]
        extra['crossed_D_FT42']=dict(grid=grid,variance=factorial(cohort,predictions,grid),
            macro=[[cells[key]['macro'] for key in line] for line in grid])
        a='A50/P42/42'
        for source in ('P42repeat','P42replica'):
            b=f'A50/{source}/42'
            extra[source]=dict(delta=cells[b]['macro']-cells[a]['macro'],
                  max_abs_prediction_difference=max(float(np.max(abs(v-predictions[b][k])))
                  for k,v in predictions[a].items()))
    return dict(arms=results,pairs=effects,extra=extra)


def audit(stage):
    import os
    dependencies=['test_'+stage]+(['audit_gp'] if stage=='p5' else [])
    for name in dependencies:
        wait_for_receipt(OUT/'status.json',name,os.getppid())
    cohort,_=load_cohort(ROOT)
    scores,predictions,hashes=neural(stage,cohort)
    reg=read_json(OUT/f'register_{stage}.json')
    pairs=reg['pairs']
    if stage=='p5':
        gp(cohort,scores,predictions,hashes)
        pairs+=['D-O','L-O','D-L','O-A50']
    cells=cell_metrics(scores)
    rows=sum(len(x) for v in predictions.values() for x in v.values())
    require(len(cells)==(48 if stage=='p123' else 70) and rows==len(cells)*5875
            and len(hashes)==35*len(cells),'wrong number of cells')
    result=summarize(stage,cohort,cells,predictions,pairs)
    write(OUT/f'audit_{stage}.json',dict(stage=stage,time=time.time(),predictions=hashes,cells=cells,
              rows=rows,independent_review='PENDING',**result))
    print('audited',stage,'rows',rows,'cells',len(cells))


def enqueue():
    require((LOG/'cpu_audit.exit').read_text().strip()=='0','audit CPU suite')
    for stage in ('p123','p5'):
        cpu('audit_'+stage,'scripts.add_response_audit',[stage],
            ['test_'+stage]+(['audit_gp'] if stage=='p5' else []))


if __name__=='__main__':
    if sys.argv[1]=='submit':
        enqueue()
    else:
        audit(sys.argv[1])
