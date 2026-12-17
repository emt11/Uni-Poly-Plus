"""Preflight the split and model interfaces; summarize complete paired formal TEST."""
import json
import math
from pathlib import Path
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score
from scripts.polyconfm_splits import OUT, TASKS, PARENTS, active_scope, save, rows


def read(path):
    return json.loads(path.read_text())


def cpu():
    from scripts.polyconfm_worker import build_eat, Dataset, regressor, native
    import torch
    build_eat()
    reg=read(OUT/'registration.json')
    for task in TASKS:
        src=rows(task);splits=read(OUT/'splits'/f'{task}.json')
        for parts in splits.values():
            combined=sum(parts.values(),[])
            if sorted(combined)!=list(range(len(src))):
                raise ValueError('row coverage')
            if any(np.var([src[i]['label'] for i in parts[role]])<=0 for role in ('train','valid','test')):
                raise ValueError('constant fold')
        ds=Dataset(task,[0,len(src)-1])
        try:
            packet=next(iter(native.loader(ds,[0,1])))
            if task=='eat':
                for model in PARENTS:
                    net=regressor(model,0,True).eval()
                    with torch.no_grad():
                        pred=net.predict(packet)[0]
                    assert pred.numel()==2 and torch.isfinite(pred).all()
        finally:
            ds.close()
    save(OUT/'cpu.json',dict(status='PASS',units=len(reg['units']),checked_tasks=TASKS))


def summarize():
    from scipy.stats import tukey_hsd
    reg=read(OUT/'registration.json')
    units, tasks = active_scope(reg)
    common_tasks = [task for task in tasks if task != "eat"]
    cells={}
    rows_by_task={t:rows(t) for t in tasks}
    splits={t:read(OUT/'splits'/f'{t}.json') for t in tasks}
    for u in units.values():
        slot=OUT/'units'/u['id']
        folder=Path(read(slot/'accepted.json')['folder'])
        score=read(folder/'metrics.json')
        with np.load(folder/'predictions.npz',allow_pickle=False) as data:
            ids=splits[u['task']][u['split']]['test']
            expected=np.array([rows_by_task[u['task']][i]['label'] for i in ids])
            if not np.array_equal(data['row'],ids) or not np.array_equal(data['truth'],expected):
                raise ValueError(u['id'])
            r2=float(r2_score(expected,data['prediction']))
            rmse=math.sqrt(mean_squared_error(expected,data['prediction']))
            if not np.allclose([r2,rmse],[score['r2'],score['rmse']],rtol=1e-12,atol=1e-12):
                raise ValueError('formal metrics reconciliation')
        protocol=u['split'].split('/')[0]
        key=(protocol,u['task'],u['model'])
        cells.setdefault(key,{})[(u['split'],u['ft_seed'])]={'r2':r2,'rmse':rmse}
    results={}
    for protocol in ['regular','cluster_holdout','scaffold_holdout','cluster_cv','scaffold_cv']:
        table={}
        for task in tasks:
            table[task]={}
            base,add=(cells[protocol,task,m] for m in PARENTS)
            if base.keys()!=add.keys() or len(base)!=(25 if protocol.endswith('_cv') else 5):
                raise ValueError('pairing')
            for metric in ('r2','rmse'):
                a,b=(np.array([c[i][metric] for i in sorted(c)]) for c in (base,add))
                ddof=int(protocol!='regular')
                result={m:dict(mean=float(arr.mean()),sd=float(arr.std(ddof=ddof))) for m,arr in zip(PARENTS,(a,b))}
                result['add_minus_base']=float((b-a).mean())
                if protocol.endswith('_cv'):
                    hsd=tukey_hsd(b,a);interval=hsd.confidence_interval()
                    result['tukey']=dict(p=float(hsd.pvalue[0,1]),low=float(interval.low[0,1]),high=float(interval.high[0,1]))
                table[task][metric]=result
        summary = dict(tasks=table)
        for group in (tasks, common_tasks):
            summary[f'macro{len(group)}'] = {
                m:float(np.mean([table[t]['r2'][m]['mean'] for t in group])) for m in PARENTS
            }
        results[protocol] = summary
    save(OUT/'formal.json',dict(status='COMPLETE',independent_review='PENDING',tasks=tasks,common_tasks=common_tasks,protocols=results))
    lines=['# PolyConFM 协议下的 BASE 与 ADD256 正式 TEST','','各协议独立汇总，差值按 ADD256 减 BASE。']
    for protocol,v in results.items():
        lines+=['',f'## {protocol}','','|任务|BASE R² ± SD|ADD256 R² ± SD|ΔR²|BASE RMSE ± SD|ADD256 RMSE ± SD|','|---|---:|---:|---:|---:|---:|']
        for t,met in v['tasks'].items():
            def show(name,m):
                x=met[name][m];return f"{x['mean']:.3f} ± {x['sd']:.3f}"
            lines.append(f"|{t}|{show('r2','BASE')}|{show('r2','ADD256')}|{met['r2']['add_minus_base']:+.3f}|{show('rmse','BASE')}|{show('rmse','ADD256')}|")
        for group in (tasks, common_tasks):
            macro = v[f'macro{len(group)}']
            lines.extend(['', f"{'、'.join(group)} 的等权 macro R² 为 BASE {macro['BASE']:.3f}，ADD256 {macro['ADD256']:.3f}。"])
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    import sys
    if sys.argv[1]=='cpu':
        cpu()
    else:
        summarize()
