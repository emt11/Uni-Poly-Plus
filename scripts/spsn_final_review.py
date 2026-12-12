"""Executor's verification after SPSN global freeze and formal report."""
import csv
from pathlib import Path
import json
import sys

import numpy as np
import torch

from scripts.relative_control import SEEDS,BASELINE,TASKS,need
from scripts.relative_report import compare,describe
from scripts.spsn_recover import REGISTRATION
from scripts.spsn_report import predictions
from src.dataset.spsn import read,read_cohort,write
from src.training.spsn import sha


def paired_parent_report(root, ledger, previous, reg, base):
    study = root.parents[2]/'results/ua3d_relative_20261212/r1'
    need((study/'verify.exit').read_text().strip()=='0','relative report incomplete')
    other = read(study/'registration.json')
    detail = read(study/'report.json')
    need(other['roots']==list(SEEDS)==reg['roots'] and other['primary']=='H'
         and detail['registration']==sha(study/'registration.json'),'pairing registration')
    pt = {}
    candidate = np.empty_like(base)
    for i,s in enumerate(SEEDS):
        k = f'pt/BASE/{s}'
        job = ledger[k]
        path = Path(job['folder'])/'output'
        spent = read(path/'consumption.json')
        h = sha(path/'deploy.pt')
        need(h==previous['inherited_sha256'][k]==other['base'][str(s)]['sha']
             and spent['gpu_uuid']==job['uuid']==reg['cards'][str(job['gpu'])]
             and spent['status']=='COMPLETE' and spent['completed_updates']==10000
             and spent['attempted_updates']==10000 and job['exit']==0,k+' parent provenance')
        lines = [json.loads(line) for line in (path/'history.jsonl').read_text().splitlines()]
        need([z['step'] for z in lines]==list(range(1,10001)) and
             all(np.isfinite([z['grad_norm'],*z['sums'].values()]).all() for z in lines),k+' trace')
        pt[s] = dict(seconds=job['end']-job['start'],parameters=spent['parameters'],
                     max_gradient=max(z['grad_norm'] for z in lines),sha256=h)
        for j,t in enumerate(TASKS):
            for f in range(5):
                item = detail['folds'][f'H/{s}/{t}/{f}']
                reference = reg['units'][f'BASE/{s}/{t}/fold{f}']
                need(other['splits'][t]==reference['split_sha256'] and
                     item['rows']==reference['counts']['test'],'row or split mismatch')
                candidate[i,j,f] = item['r2']
    need(abs(describe(candidate)['mean']-detail['primary_mean'])<1.e-12,'primary identity')
    return pt,compare(candidate-base)


def verify(out):
    project = out.parents[2]
    need(read(out/'status.json')['phase']=='COMPLETE' and
         (out/'controller.exit').read_text().strip()=='0','controller did not complete')
    reg = read(out/'registration.json')
    ledger = read(out/'jobs.json')
    frozen = read(out/'frozen.json')
    previous = read(out/'handover.json')
    reported = read(out/'report.json')
    need(REGISTRATION==sha(out/'registration.json')==frozen['registration_sha256'] and
         set(reg['units'])==set(frozen['models'])==set(reported['units']) and
         len(reg['units'])==1050 and len(previous['partial'])==15,'registered matrix')
    raw = read_cohort(project,labels=True)
    rows = {}
    r2 = {a:np.full((3,7,5),np.nan) for a in reported['arms']}
    total,updates = 0,0
    heads = {}
    diagnostics = {}
    parameters = {}
    absent = {}
    for key,spec in reg['units'].items():
        train,test = (ledger[stage+'/'+key] for stage in ['ft','test'])
        cfg = read(Path(train['folder'])/'job.json')
        ft,te = (Path(j['folder'])/'output' for j in (train,test))
        t,s,f,a = (spec[k] for k in ('task','root','fold','arm'))
        ff = project/f'data/splits/mips_paper5_outer/{t}.json'
        need(spec['seed']==s+f and sha(ff)==spec['split_sha256'],key+' seed/split')
        split = read(ff)['folds'][f]
        tr,idx = split['train_indices'],split['test_indices']
        truth = np.asarray([raw[t][i][-1] for i in tr])
        original = np.asarray([raw[t][i][-1] for i in idx])
        for job in (train,test):
            c = read(Path(job['folder'])/'output/consumption.json')
            need(job['exit']==0 and job['uuid']==reg['cards'][str(job['gpu'])]==c['gpu_uuid']
                 and c['status']=='COMPLETE',key+' exit or GPU')
            if a=='BASE':
                need(c['physical_gpu']==job['gpu'],key+' physical ID')
        need(train['end']<=frozen['unix']<=test['start'] and
             str(ft/'best.pt')==frozen['models'][key]['file'],key+' timeline')
        pack = torch.load(ft/'best.pt',map_location='meta',weights_only=True)
        if a=='BASE':
            best = read(ft/'best.json')
            need(cfg['ft_root']==s==cfg['pt_seed'] and best['seed']==s+f and
                 best['parent_sha256']==previous['inherited_sha256'][f'pt/BASE/{s}'],key+' parent')
            scaler = [pack['scaler']['mean'][0],pack['scaler']['scale'][0]]
        else:
            need(cfg['seed']==s+f and pack['identity']==key,key+' identity')
            scaler = pack['scaler']
        need(np.allclose(scaler,[truth.mean(),truth.std()],rtol=2.e-12,atol=2.e-12),key+' train-only scaler')
        n = sum(v.numel() for v in pack['state_dict'].values())
        c = read(ft/'consumption.json')
        size = c.get('parameters')
        if size is not None:
            need(parameters.setdefault(a,size)==size,key+' parameter count')
        heads.setdefault(a,[]).append(n)
        history = [json.loads(x) for x in (ft/'history.jsonl').read_text().splitlines()]
        if a=='BASE':
            size = sum(g['parameters'] for g in history[-1]['groups'])
            need(history[-1]['stage']=='joint' and parameters.setdefault(a,size)==size,key+' joint parameters')
        best = min(history,key=lambda h:h['validation']['rmse'])
        need(len(history)==spec['epochs'] and best['epoch']==pack['epoch'] and
             best['epoch']==reported['units'][key]['best_epoch'],key+' checkpoint')
        loss = [h.get('mean_loss',h.get('train_loss')) for h in history]
        gradients = [h['max_gradient'] for h in history if 'max_gradient' in h]
        need(np.isfinite(loss).all() and np.isfinite(gradients).all(),key+' numerical trace')
        order,y,p,keys,mask = predictions(te,a)
        need(np.array_equal(order,idx) and np.array_equal(y,original) and
             np.array_equal(keys,[raw[t][i][0] for i in idx]) and
             np.array_equal(mask,[raw[t][i][2] for i in idx]) and np.isfinite(p).all(),key+' rows')
        error = y-p
        missing_error = error[~mask.astype(bool)]
        if len(missing_error):
            absent.setdefault(a,{}).setdefault(t,[]).extend(missing_error.tolist())
        stats = dict(r2=float(1.-error@error/np.square(y-y.mean()).sum()),
                     rmse=float(np.sqrt(np.square(error).mean())),mae=float(np.abs(error).mean()))
        d = read(te/'metrics.json')
        need(all(abs(v-reported['units'][key]['scores'][k])<1.e-12 and
                 abs(v-d.get('scores',d)[k])<1.e-12 for k,v in stats.items()),key+' metric recomputation')
        for name,value in d.get('diagnostics',{}).items():
            need(np.isfinite(value).all(),key+' diagnostic '+name)
            diagnostics.setdefault(a,{}).setdefault(name,[]).append(value)
        r2[a][SEEDS.index(s),TASKS.index(t),f] = stats['r2']
        rows[key] = dict(arm=a,root=s,seed=s+f,task=t,fold=f,**stats,epoch=pack['epoch'],
                         first_loss=loss[0],final_loss=loss[-1],max_gradient=max(gradients,default=None),
                         fit_seconds=train['end']-train['start'],test_seconds=test['end']-test['start'],
                         rows=len(y),missing=int((~mask.astype(bool)).sum()),state_elements=n)
        total+=len(y)
        updates+=c['completed_updates']
    need((updates,total)==(1896000,176250),'FT and TEST budget')
    pairs = {a+'-'+b:compare(r2[a]-r2[b]) for a,b in
             [reg['main_comparison']]+reg['mechanisms']+[['A5','R3'],['A1','R3']]}
    summary = {}
    for a,m in r2.items():
        info = [x for x in rows.values() if x['arm']==a]
        stats = describe(m)
        need(abs(stats['mean']-reported['arms'][a]['macro']['mean'])<1.e-12 and
             sum(x['missing'] for x in info)==45,'macro or missing rows '+a)
        need({k:len(v) for k,v in absent[a].items()}=={'egb':21,'egc':24},a+' absent rows')
        errors = {k:dict(rows=len(v),mae=float(np.abs(v).mean()),rmse=float(np.sqrt(np.square(v).mean())))
                  for k,v in absent[a].items()}
        summary[a] = dict(stats,missing=errors,first_loss=np.mean([x['first_loss'] for x in info]),
                          final_loss=np.mean([x['final_loss'] for x in info]),
                          max_gradient=max((x['max_gradient'] for x in info if x['max_gradient'] is not None),default=None),
                          fit_worker_hours=sum(x['fit_seconds'] for x in info)/3600.,
                          test_worker_hours=sum(x['test_seconds'] for x in info)/3600.,
                          state_elements=[min(heads[a]),max(heads[a])],parameters=parameters.get(a),
                          diagnostics={k:np.mean(v,axis=0).tolist() for k,v in diagnostics.get(a,{}).items()})
    pt,cross = paired_parent_report(out,ledger,previous,reg,r2['BASE'])
    return rows,dict(summary=summary,pairs=pairs,updates=updates,test_rows=total,
                     parent_pt=pt,relative_H_minus_BASE=cross,
                     cutoff=frozen['unix'],registration=REGISTRATION,
                     target_met=summary['A5']['mean']>=.810,
                     performance_pass=summary['A5']['mean']-BASELINE>=.010,
                     historical_delta=summary['A5']['mean']-BASELINE,
                     independent_review='PENDING',verified=True)


if __name__=='__main__':
    p=Path(sys.argv[1])
    records,details=verify(p)
    with (p/'verified_folds.csv').open('x',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(next(iter(records.values()))))
        w.writeheader()
        w.writerows(records.values())
    write(p/'verified.json',details)
    print(details['verified'],len(records),details['updates'],details['test_rows'])
