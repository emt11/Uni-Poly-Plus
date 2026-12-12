"""Recompute the complete registered Relative TEST and its paired contrasts."""
from collections import Counter
import csv
from pathlib import Path
import json
import math
import sys

import numpy as np
import torch

from scripts.relative_control import (ARMS, SEEDS, STEPS, TASKS, ID, BASELINE, need,
                                      groups, units, sha, read, write)
from src.dataset.spsn import read_cohort
from src.training.ua2d_p10k_nofp_align import metrics

TITLES = ('Eea','Egb','Egc','Ei','EPS','Nc','Xc')
PAPER = np.asarray([.934,.923,.911,.839,.787,.856,.423])
COMPARISONS = {'H-G':{'H':1,'G':-1},'T-G':{'T':1,'G':-1},'P-G':{'P':1,'G':-1},
               'H-T':{'H':1,'T':-1},'H-P':{'H':1,'P':-1},
               'H-T-P+G':{'H':1,'T':-1,'P':-1,'G':1},
               'G-B':{'G':1,'B':-1},'H-H0':{'H':1,'H0':-1}}


def describe(arr):
    tasks = arr.mean(axis=2)
    seed = tasks.mean(axis=1)
    return dict(mean=float(seed.mean()),sd=float(seed.std(ddof=1)),worst=float(seed.min()),
                spread=float(np.ptp(seed)),roots=seed.tolist(),task=tasks.mean(0).tolist(),
                task_sd=tasks.std(0,ddof=1).tolist(),per_root_task=tasks.tolist(),
                fold_sd=arr.std(2,ddof=1).tolist())


def compare(delta):
    mean = delta.mean(0)
    return dict(**describe(delta),positive_roots=int((delta.mean((1,2))>0).sum()),
                positive_tasks=int((mean.mean(1)>0).sum()),positive_folds=int((mean>0).sum()),
                positive_root_folds=int((delta>0).sum()))


def replay(root):
    project = root.parents[2]
    need((root/'controller.exit').read_text().strip()=='0' and
         read(root/'status.json')['phase']=='COMPLETE','controller exit')
    reg,book = read(root/'registration.json'),read(root/'jobs.json')
    digest = sha(root/'registration.json')
    freeze = read(root/'freeze.json')
    locked = read(root/'input_lock.json')
    need(reg['plan']==ID and reg['units']==units() and reg['reference']=='G'
         and reg['primary']=='H' and set(freeze['models'])==set(units())
         and freeze['inputs']==sha(root/'input_lock.json'),'identity')
    for v in locked.values():
        need(sha(root/v['file'])==v['sha'],'input SHA')
    counts = Counter()
    pt,anchors = {},{}
    want = set()
    for stage in ('pt','base','ft','test'):
        for a,s in groups(stage):
            key = f'{stage}/{a}/{s}'
            want.add(key)
            j = book[key]
            folder = root/key
            rec = read(folder/'consumption.json')
            need(j['registration']==digest==rec['registration'] and rec==j['consumption'] and
                 j['gpu_uuid']==reg['cards'][str(j['gpu'])]==rec['gpu_uuid'] and
                 rec['job']==key and rec['status']=='COMPLETE' and
                 j['start']<=rec['started']<=rec['end']<=j['end'] and
                 j['exit']==0 and j['out']==str(folder),'worker '+key)
            if stage=='pt':
                need(rec['steps']==rec['attempted']==3072 and rec['rows']==98304 and
                     rec['deploy']==sha(folder/'deploy.pt') and rec['embedding']==sha(folder/'embedding.npz')
                     and rec['views']==10936 and anchors.setdefault(s,rec['init_sha256'])==rec['init_sha256'],key)
                history = [json.loads(line) for line in (folder/'epochs.jsonl').read_text().splitlines()]
                need(len(history)==12 and all(np.isfinite([h['loss'],h['max_grad']]).all() for h in history),key)
                pt[key] = dict(params=rec['parameters'],initial=history[0]['loss'],final=history[-1]['loss'],
                               max_grad=max(h['max_grad'] for h in history),seconds=j['end']-j['start'])
                counts.update(pt=1,pt_steps=rec['steps'])
            elif stage=='base':
                need(rec['rows']==5875 and rec['steps']==0,key)
                counts.update(encode=1)
            elif stage=='ft':
                need(j['end']<=freeze['time'] and rec['steps']==rec['attempted']==35*STEPS and
                     rec['units']==35 and rec['rows']==18786,key)
                counts.update(ft=35,ft_steps=rec['steps'])
            else:
                need(j['start']>=freeze['time'] and j['freeze']==sha(root/'freeze.json')
                     and rec['steps']==0 and rec['rows']==5875 and rec['units']==35,key)
                counts.update(test=35,test_rows=rec['rows'])
    need(set(book)==want and counts==reg['budget'],'coverage or budget')
    raw = read_cohort(project,labels=True)
    matrices = {a:{m:np.zeros((3,7,5)) for m in ('r2','mae','rmse')} for a in ARMS}
    scores,weights = {},{}
    for it,t in enumerate(TASKS):
        f = project/f'data/splits/mips_paper5_outer/{t}.json'
        need(sha(f)==reg['splits'][t],t+' split')
        rows = raw[t]
        for fold,part in enumerate(read(f)['folds']):
            train,hold = part['train_indices'],part['test_indices']
            vals = np.array([rows[i][-1] for i in train])
            truth = [rows[i][-1] for i in hold]
            for a,s in groups('ft'):
                key = f'{a}/{s}/{t}/{fold}'
                model = root/'ft'/key/'best.pt'
                tr = read(model.parent/'receipt.json')
                item = freeze['models'][key]
                te = root/'test'/key
                test = read(te/'receipt.json')
                need(tr['key']==test['key']==key and tr['end']<=freeze['time']<=test['started']
                     and tr['inputs']==test['inputs']==freeze['inputs'] and tr['steps']==STEPS and
                     model==root/item['file'] and sha(model)==item['sha']==test['frozen']==tr['sha']
                     and tr['registration']==test['registration']==digest
                     and test['predictions']==sha(te/'predictions.npz'),key+' freeze')
                state = torch.load(model,map_location='cpu',weights_only=True)
                need(state['key']==key and state['train']==train and state['history'].shape==(64,2)
                     and state['history'].isfinite().all().item() and state['alpha'].numel()==len(train)
                     and np.allclose([float(state['mean']),float(state['sd']),tr['mean'],tr['sd']],
                                     [vals.mean(),vals.std()]*2,rtol=1.e-12,atol=1.e-12)
                     and tr['max_residual']<1.e-7,key+' train')
                with np.load(te/'predictions.npz') as z:
                    need(np.array_equal(z['idx'],hold) and np.array_equal(z['y'],truth) and
                         np.array_equal(z['keys'],[rows[i][0] for i in hold]) and
                         np.array_equal(z['available'],[rows[i][2] for i in hold]),key+' rows')
                    y,p = z['y'],z['p']
                    base = float(state['mean']+state['sd']*state['intercept'])
                    need(np.isfinite(p).all() and np.allclose(base+z['components'].sum(0),p,
                         rtol=1.e-11,atol=1.e-11),key+' decomposition')
                    m = metrics(y,p)
                    need(all(abs(test['scores'][k]-v)<1.e-12 for k,v in m.items()),key+' scores')
                    original = 1.-((y-p)**2).sum()/((y-y.mean())**2).sum()
                    need(abs(m['r2']-original)<1.e-12,key+' independent R2 formula')
                    weights[key] = dict(zip(tr['names']+['noise'],tr['weights'],strict=True))
                    scores[key] = dict(arm=a,task=t,seed=s,fold=fold,**m,rows=len(y),
                                       missing=int((~z['available']).sum()),
                                       loss=tr['loss'],max_gradient=tr['max_gradient'])
                    for name,value in m.items():
                        matrices[a][name][SEEDS.index(s),it,fold] = value
    detail = {a:{m:describe(v) for m,v in values.items()} for a,values in matrices.items()}
    pairs = {name:compare(sum(w*matrices[a]['r2'] for a,w in terms.items()))
             for name,terms in COMPARISONS.items()}
    h = detail['H']['r2']['mean']
    absolute = h-BASELINE
    gap = h-detail['G']['r2']['mean']
    phys = read(root/'physics/points.json')
    return dict(plan=ID,registration=digest,budget=dict(counts),freeze=freeze['time'],pt=pt,
                coverage=dict(usable=sum(x['values'] is not None for x in phys.values()),total=len(phys)),
                results=detail,pairs=pairs,primary_mean=h,historical_delta=absolute,primary_delta=gap,
                target_met=h>=.810,performance_pass=absolute>=.010,retention_gain=gap>.003,
                independent_review='PENDING',folds=scores,weights=weights)


def table(d):
    lines = ['# 相对同调正式 TEST','',
             '相同配方按根 42、142、242 各自独立预训练和求解。先对每任务五折 R² 等权，再对七任务等权，最后对根等权。SD 为跨根样本标准差。主候选 H，预登记同期主对照 G。','',
             '|模型|42|142|242|均值|SD|最差|极差|','|---|---:|---:|---:|---:|---:|---:|---:|']
    def row(a,vals):
        return '|'+a+'|'+'|'.join(f'{v:.3f}' for v in vals)+'|'
    for a,k in d['results'].items():
        x = k['r2']
        lines.append(row(a,[*x['roots'],x['mean'],x['sd'],x['worst'],x['spread']]))
    lines+=['','## 分任务结果','',
            '|模型|任务|R²|跨根 SD|原单位 RMSE|原单位 MAE|','|---|---|---:|---:|---:|---:|']
    for a,k in d['results'].items():
        for j,t in enumerate(TITLES):
            lines.append(row(a+'|'+t,[k['r2']['task'][j],k['r2']['task_sd'][j],
                                     k['rmse']['task'][j],k['mae']['task'][j]]))
    lines+=['','## 配对结果','',
            '|差值|均值|SD|最差根差值|提高根数 / 3|提高任务数 / 7|提高折数 / 35|',
            '|---|---:|---:|---:|---:|---:|---:|']
    for name,v in d['pairs'].items():
        lines.append(f"|{name}|{v['mean']:+.3f}|{v['sd']:.3f}|{v['worst']:+.3f}|"
                     f"{v['positive_roots']}|{v['positive_tasks']}|{v['positive_folds']}|")
    lines+=['','提高折数先对同任务同折的三个根求差值均值。任务级差值再对五折平均。各根共用样本，不能视作独立数据集。所有判定均用未舍入值。','',
            '## 论文数值对照','',
            '|任务|H 的 R²|论文最佳均值|论文模型|H−论文|','|---|---:|---:|---|---:|']
    for j,t in enumerate(TITLES):
        model = 'Periodic-TDL' + (' (+Chem, +RC)' if j in (1,2) else '')
        score = d['results']['H']['r2']['task'][j]
        lines.append(f'|{t}|{score:.3f}|{PAPER[j]:.3f}|{model}|{score-PAPER[j]:+.3f}|')
    lines+=['',f'[论文附表](https://arxiv.org/pdf/2605.26833#page=35)的七项最佳配方包络为 {PAPER.mean():.3f}。项目用 paper5_outer 五折、三根预训练。'
             '论文报告五折，样本与各折 TEST、训练根和统计口径未证明相同。Egc 和 Xc 的样本数存在差异。','',
             '逐折 R²、RMSE、MAE 和训练诊断保存在同目录 folds.csv，完整精度汇总和核幅值见 report.json。执行者复算，独审待完成。']
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    root = Path(sys.argv[1])
    report = replay(root)
    write(root/'report.json',report)
    with (root/'folds.csv').open('x',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(next(iter(report['folds'].values()))))
        w.writeheader()
        w.writerows(report['folds'].values())
    (root/'report.md').write_text(table(report))
    print({k:report[k] for k in ('primary_mean','target_met','performance_pass','primary_delta')})
