"""Read-only re-scoring of archived formal predictions and error attribution."""
import csv
import json
from pathlib import Path
from statistics import fmean, stdev

import numpy as np
from rdkit import Chem

from scripts.chain_common import ROOT, TRIMER, TASKS, read_json, require, sha256, write
from scripts.ph_stability_eval import load_cohort, prediction_scores, cell_summary, HISTORICAL_BASE

PH = ROOT/'results/ua3d_ph_stability_20261210/r3'
ADD = ROOT/'results/ua3d_optimization_20261124/26/r1'
SERIAL = ROOT/'results/ua3d_add256_scratch_20261208/r1-gpu2'
CHAIN = TRIMER/'fit'
OUT = ROOT/'results/ua3d_readout_audit_20261212/r1'


def read_fold(root, records, arm, task, f, tc):
    jobs, frozen, results = records
    ids = tc['folds'][f]['test']
    rows = [tc['rows'][i] for i in ids]
    raw = np.array([r['label'] for r in rows])
    truth = raw
    if root == PH:
        variant, pt, ft = arm.split('/')
        uid = f'{variant}/pt{pt}/ft{ft}/{task}/fold{f}'
        job = jobs['accepted']['test/'+uid]
        path = Path(job['artifact'])
        require(job['start'] > frozen['time'] and job['sha256']==sha256(path) and
                read_json(path.parent/'config.json')['parent_sha256'] == frozen['units']['ft/'+uid]['sha256'],uid)
        prediction_scores(path, tc, f)
        with path.open() as inp:
            values = {int(r['row']):float(r['y_pred']) for r in csv.DictReader(inp)}
        pred = np.array([values[i] for i in ids])
        reference = results['formal'][variant]['cells'][f'{pt}/{ft}']['tasks'][task]['folds'][f]
    else:
        if root == CHAIN:
            uid = f'{arm}/{task}/fold{f}'
            job = jobs['accepted']['test'][uid]
            path = Path(job['artifact'])
            require(job['started']>frozen['time'] and sha256(path)==job['artifact_sha256'],uid)
            reference = results['task_metrics'][task]['folds'][f]['scores'][arm]['r2']
            fields = ('row','key','truth','pred')
        else:
            uid = f'ADD256/{task}/{f}'
            job = jobs['test'][uid]
            fit = jobs['fit'][uid]
            require(fit['exit']==0 and fit['end']<=frozen['time']<job['start'],uid)
            path = Path(job['folder'])/'predictions.npz'
            scaler = frozen['units'][uid]['scaler']
            m, s = scaler['mean'][0],scaler['scale'][0]
            truth = ((raw-m)/s).astype(np.float32).astype(float)*s+m
            reference = results['formal']['ADD256']['tasks'][task]['folds'][f]
            fields = ('indices','sample_keys','y_true','y_pred')
        with np.load(path) as p:
            row,key,saved,pred = [p[k] for k in fields]
            mask = p['available_conformers']>0 if root==CHAIN else p['availability'][:,1]
            require(row.tolist()==ids and key.tolist()==[r['sample_key'] for r in rows] and
                    p['smiles'].tolist()==[r['normalized_smiles'] for r in rows] and
                    mask.tolist()==[r['geometry_status']=='PASS' for r in rows] and np.array_equal(truth,saved),uid)
    r2 = 1 - ((truth-pred)**2).sum()/((truth-truth.mean())**2).sum()
    require(job['exit']==0 and np.isfinite(pred).all() and abs(reference-r2)<1e-12,uid)
    return reference, (raw-pred)/np.linalg.norm(raw-raw.mean()), sha256(path)


def decomposition(values, cohort):
    # Population variance identity in normalized residual space. No new predictor.
    per_task = {}
    for task in TASKS:
        matrix = np.stack([v[task] for v in values])
        rows = cohort[task]['rows']
        common = matrix.mean(axis=0)**2/5
        variance = matrix.var(axis=0)/5
        total = common+variance
        by_row = np.argsort(-total)
        missing = [i for i,r in enumerate(rows) if r['geometry_status']!='PASS']
        extras = {}
        if task in ('eps','nc'):
            aromatic_s = [i for i,r in enumerate(rows)
                          if any(a.GetAtomicNum()==16 and a.GetIsAromatic()
                                 for a in Chem.MolFromSmiles(r['normalized_smiles']).GetAtoms())]
            extras.update(aromatic_s=len(aromatic_s),aromatic_s_share=float(total[aromatic_s].sum()/total.sum()),
                          four_row_share=float(total[[55,57,237,357]].sum()/total.sum()))
        per_task[task] = dict(common=float(common.sum()), variance=float(variance.sum()),
                     missing=float(total[missing].sum()), top=by_row[:10].tolist(),
                     fold_variance=[float(5*variance[fold['test']].sum()) for fold in cohort[task]['folds'].values()],
                     **extras)
    return dict(tasks=per_task, **{k:fmean(r[k] for r in per_task.values()) for k in ('common','variance','missing')})


def history():
    a,b = [[json.loads(line) for line in (root/'pretrain/ADD256/attempt1/history.jsonl').read_text().splitlines()]
           for root in (ADD,SERIAL)]
    require(len(a)==len(b)==10000, 'PT history coverage')
    report = {}
    for field in ('step','lr','stream','objective','grad_norm'):
        diff = [x['step'] for x,y in zip(a,b) if x[field]!=y[field]]
        report[field] = dict(count=len(diff),first=diff[0] if diff else None)
    return report


def main():
    cohort, inputs = load_cohort(ROOT)
    cells, residuals, files = {},{},{}
    archive = json.loads((ROOT/'PROJECT_HISTORY.md').read_text().split('```json\n',1)[1].split('\n',1)[0])
    base = cell_summary({t:archive['sota']['BASE_ORIGINAL'][t]['project']['folds'] for t in TASKS})
    require(abs(base['macro']-HISTORICAL_BASE)<1e-14, 'historical baseline')
    a05 = [f'A05/{s}/42' for s in (42,142,242)]
    a03 = [f'A03/{s}/{f}' for f in (42,43) for s in (42,142,242)]
    for root, arms in [(PH,a05+a03),(ADD,['original']),(SERIAL,['serial']),(CHAIN,['single','up_to_three'])]:
        records = [read_json(root/(k+'.json')) for k in ('jobs','frozen','results')]
        for arm in arms:
            scores, errors = {},{}
            for task, tc in cohort.items():
                scores[task] = []
                errors[task]=np.full(len(tc['rows']),np.nan)
                for f,split in tc['folds'].items():
                    r2, err, sha = read_fold(root,records,arm,task,f,tc)
                    files[f'{arm}/{task}/{f}']=sha
                    scores[task].append(r2)
                    errors[task][split['test']]=err
                require(np.isfinite(errors[task]).all(),task)
            cell=cell_summary(scores)
            cell['raw_label_macro']=1-fmean(float(v@v)/5 for v in errors.values())
            cells[arm],residuals[arm]=cell,errors
            print(arm,cell['macro'])
    require(len(files)==455 and all(np.allclose(residuals[a05[0]][t],residuals['single'][t],rtol=0,atol=1e-15)
                                  for t in TASKS), 'prediction inventory or carrier')
    groups={}
    for label,arms in [('A05',a05),('A03_ft42',a03[:3]),('A03_all',a03),('ADD',['original','serial'])]:
        macros = [cells[a]['macro'] for a in arms]
        ranges = {}
        for t in TASKS:
            matrix = np.array([cells[a]['tasks'][t]['folds'] for a in arms])
            ranges[t] = dict(task=float(np.ptp(matrix.mean(axis=1))),folds=np.ptp(matrix,axis=0).tolist())
        groups[label]=dict(mean=fmean(macros),sd=stdev(macros),span=float(np.ptp(macros)),ranges=ranges,
                error=decomposition([residuals[a] for a in arms],cohort))
    gap = residuals[a05[2]]['eps']**2-residuals[a05[1]]['eps']**2
    ids=cohort['eps']['folds'][2]['test']
    require({55,357}<=set(ids),'wrong EPS fold')
    require(cohort['eps']['folds']==cohort['nc']['folds'] and
            [r['sample_key'] for r in cohort['eps']['rows']]==[r['sample_key'] for r in cohort['nc']['rows']],
            'EPS/Nc pairing')
    write(OUT/'audit.json',dict(base=base,cells=cells,groups=groups,history=history(),inputs=inputs,
            prediction_sha256=files,eps_fold2=dict(gap=float(gap[ids].sum()),rows_55_357=float(gap[[55,357]].sum())),
            review='PENDING'))


if __name__=='__main__':
    main()
