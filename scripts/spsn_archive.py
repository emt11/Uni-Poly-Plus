"""Audit archived SPSN and relative-contact scores after planned model cleanup.

No fitting, inference or checkpoint deserialization. Existing receipts are read-only.
"""
from pathlib import Path
import json
import sys

import numpy as np

from scripts.spsn_report import predictions
from src.dataset.spsn import TASKS, read, read_cohort
from src.training.spsn import sha


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def compare_rows(sample, rows, index, scores, name):
    order, y, p, keys, geom = sample
    check(np.array_equal(order,index) and np.isfinite(p).all() and y.shape==p.shape==(len(index),),
          'order or predicted values '+name)
    for given,i in ((keys,0),(geom,2),(y,3)):
        check(np.array_equal(given,[rows[j][i] for j in index]),'identity '+name)
    e = y-p
    r2 = 1.-np.dot(e,e)/np.sum((y-y.mean())**2)
    for k,value in [('r2',r2),('rmse',np.sqrt(np.mean(e**2))),('mae',np.mean(np.abs(e)))]:
        check(abs(value-scores[k])<1.e-12,'metric '+name+' '+k)
    return r2


def check_means(values, expected):
    result = {}
    for a,x in values.items():
        check(x.shape==(3,7,5) and np.isfinite(x).all(),a+' incomplete')
        roots = x.mean(axis=2).mean(axis=1)
        check(np.allclose(roots,expected[a]['roots'],atol=1.e-12,rtol=0.)
              and abs(roots.std(ddof=1)-expected[a]['sd'])<1.e-12,a+' summary')
        result[a] = float(roots.mean())
    return result


def audit(project):
    out = project/'results/ua3d_spsn_20261211/r5'
    other = project/'results/ua3d_relative_20261212/r1'
    raw = read_cohort(project,labels=True)
    splits = {t:project/'data/splits/mips_paper5_outer'/(t+'.json') for t in TASKS}
    fold = {t:read(p)['folds'] for t,p in splits.items()}
    for d in (out,other):
        check(all((d/(name+'.exit')).read_text().strip()=='0' for name in ('controller','verify'))
              and read(d/'status.json')['phase']=='COMPLETE','completion '+str(d))
    v = read(out/'verified.json')
    s = read(out/'report.json')
    jobs = read(out/'jobs.json')
    reg = read(out/'registration.json')
    frozen = read(out/'frozen.json')
    removed = read(out/'close/proposed.json')['remove']
    check(sha(out/'registration.json')==frozen['registration_sha256']==v['registration']
          and v['verified'] and len(reg['units'])==1050,'registration')
    check(all(not (project/p).exists() for p in removed),'pruned artifact present')
    check(v['pairs']['A5-BASE']['mean']<=.003 and v['pairs']['A3-A2']['mean']>.003,'retention')
    arrays = {k:np.full((3,7,5),np.nan) for k in v['summary']}
    kept,deleted,rows = 0,0,0
    for key,u in reg['units'].items():
        a,t,f,root = (u[k] for k in ('arm','task','fold','root'))
        check(sha(splits[t])==u['split_sha256'],key+' fold digest')
        ft,te = (jobs[p+'/'+key] for p in ('ft','test'))
        for j in (ft,te):
            d = Path(j['folder'])
            check(j['exit']==0 and (d/'worker.exit').read_text().strip()=='0' and
                  read(d/'output/consumption.json')['status']=='COMPLETE',key+' job')
        item = frozen['models'][key]
        checkpoint = Path(item['file'])
        check(ft['end']<=frozen['unix']<=te['start'] and
              checkpoint==Path(ft['folder'])/'output/best.pt',key+' freeze')
        history = [json.loads(line) for line in (checkpoint.parent/'history.jsonl').read_text().splitlines()]
        epoch = min(history,key=lambda h:h['validation']['rmse'])['epoch']
        check(len(history)==u['epochs'] and epoch==s['units'][key]['best_epoch']
              and epoch==read(checkpoint.parent/'best.json')['epoch'],key+' best')
        if a=='A5':
            check(not checkpoint.exists() and
                  removed[str(checkpoint.relative_to(project))]['sha256']==item['sha256'],key+' removal')
            deleted+=1
        else:
            check(sha(checkpoint)==item['sha256'],key+' retained model')
            kept+=1
        sample = predictions(Path(te['folder'])/'output',a)
        arrays[a][reg['roots'].index(root),TASKS.index(t),f] = compare_rows(
            sample,raw[t],fold[t][f]['test_indices'],s['units'][key]['scores'],key)
        rows+=len(sample[0])
    check((kept,deleted,rows)==(945,105,176250),'SPSN counts')
    result = dict(spsn=check_means(arrays,v['summary']),retained_spsn=kept,deleted_spsn=deleted,
                  spsn_rows=rows)
    relative = read(other/'report.json')
    other_reg = read(other/'registration.json')
    lock = read(other/'freeze.json')
    check(sha(other/'registration.json')==relative['registration'] and
          lock['inputs']==sha(other/'input_lock.json'),'relative registration')
    for name,h in read(other/'account/retain.json')['sha256'].items():
        check(sha(other/name)==h,'relative retained asset '+name)
    check(other_reg['roots']==reg['roots'] and len(lock['models'])==630,'relative axes')
    for seed,entry in other_reg['base'].items():
        check(sha(project/entry['file'])==entry['sha']==v['parent_pt'][seed]['sha256'],'parent '+seed)
    arrays = {a:np.full((3,7,5),np.nan) for a in relative['results']}
    count = 0
    for k,item in lock['models'].items():
        a,seed,t,idx = k.split('/')
        i = int(idx)
        r = other/'test'/k
        rec = read(r/'receipt.json')
        check(sha(splits[t])==other_reg['splits'][t] and
              read(other/'ft'/k/'receipt.json')['end']<=lock['time']<=rec['started']
              and rec['frozen']==item['sha'] and sha(r/'predictions.npz')==rec['predictions'],k+' receipts')
        with np.load(r/'predictions.npz',allow_pickle=False) as z:
            sample = [z[x] for x in ('idx','y','p','keys','available')]
        arrays[a][reg['roots'].index(int(seed)),TASKS.index(t),i] = compare_rows(
            sample,raw[t],fold[t][i]['test_indices'],relative['folds'][k],k)
        count+=len(sample[0])
    check(count==105750,'relative rows')
    result.update(relative=check_means(arrays,{a:x['r2'] for a,x in relative['results'].items()}),
                  relative_rows=count,retained_relative=len(lock['models']))
    check(abs(result['relative']['H']-result['spsn']['BASE']-
              v['relative_H_minus_BASE']['mean'])<1.e-12,'matched comparison')
    return result


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1]).resolve()),allow_nan=False,indent=2))
