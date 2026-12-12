"""Describe the already verified relative homology experiment without inference."""
from pathlib import Path
import json
import sys

import numpy as np

from scripts.relative_report import TITLES, table
from scripts.relative_control import ARMS, SEEDS, TASKS, need, sha, read


def describe_jobs(root):
    report = read(root/'report.json')
    book = read(root/'jobs.json')
    need((root/'verify.exit').read_text().strip()=='0' and report['registration']==sha(root/'registration.json'),
         'verified report required')
    seconds = {k:v['end']-v['start'] for k,v in book.items()}
    details = {}
    for arm in ARMS:
        records = [(key,r) for key,r in report['folds'].items() if r['arm']==arm]
        fits = [read(root/'ft'/key/'receipt.json') for key,_ in records]
        need(len(fits)==105,'complete matrix for '+arm)
        pt = [x for k,x in report['pt'].items() if k.split('/')[1]==arm]
        def runtime(stage):
            return sum(seconds[f'{stage}/{arm}/{s}'] for s in SEEDS)
        dim = {len(r['weights']) for r in fits}
        need(len(dim)==1 and all(len(r['names'])+1 in dim for r in fits),'kernel count')
        errors = {}
        for key,row in records:
            if row['missing']==0:
                continue
            folder = root/'test'/key
            need(sha(folder/'predictions.npz')==read(folder/'receipt.json')['predictions'],key)
            with np.load(folder/'predictions.npz') as z:
                mask = ~z['available'].astype(bool)
                need(int(mask.sum())==row['missing'],key+' geometry')
                errors.setdefault(row['task'],[]).extend((z['p']-z['y'])[mask].tolist())
        need({k:len(v) for k,v in errors.items()}=={'egb':21,'egc':24},'missing rows')
        details[arm] = dict(pt_seconds=sum(x['seconds'] for x in pt),
                            pt_initial=np.mean([x['initial'] for x in pt]) if pt else None,
                            pt_last=np.mean([x['final'] for x in pt]) if pt else None,
                            pt_max_gradient=max((x['max_grad'] for x in pt),default=None),
                            log_variances=dim.pop(),ft_seconds=runtime('ft'),test_seconds=runtime('test'),
                            max_gradient=max(r['max_gradient'] for r in fits),
                            max_residual=max(r['max_residual'] for r in fits),
                            missing={k:dict(count=len(e),mae=float(np.mean(np.abs(e))),
                                            rmse=float(np.mean(np.square(e))**.5)) for k,e in errors.items()})
    return report, details


def render(report, details):
    lines = [table(report).replace('同目录 folds.csv','运行目录 folds.csv').rstrip(),
             '', '## 每项配对的任务差值', '', '|配对|'+'|'.join(TITLES)+'|正向折根数 / 105|',
             '|---|'+'---:|'*8]
    for name,v in report['pairs'].items():
        lines.append('|'+name+'|'+'|'.join(f'{x:+.3f}' for x in v['task'])+f"|{v['positive_root_folds']}|")
    lines += ['', '正负零保留了很小差异的方向。折根指某个任务、某个外折与某条随机轨迹的组合。'
              '三条轨迹共用相同测试行，多次出现的同一结构不能当作独立证据。','',
              '## 执行诊断','',
              '|臂|PT 首轮损失|PT 末轮损失|PT 最大梯度范数|PT 秒|拟合秒|评估秒|对数方差数|拟合最大梯度范数|最大求解残差|',
              '|---|'+'---:|'*9]
    for a,x in details.items():
        pt = [x[k] for k in ('pt_initial','pt_last','pt_max_gradient')]
        row = [a]+[f'{y:.3f}' if y is not None else '—' for y in pt]
        row += [f"{x[k]:.3f}" for k in ('pt_seconds','ft_seconds','test_seconds')]
        lines.append('|'+'|'.join(row)+f"|{x['log_variances']}|{x['max_gradient']:.3f}|{x['max_residual']:.3e}|")
    lines += ['', '耗时为各进程实际运行秒数之和，含启动和 I/O。B 无额外预训练，H0 共用 H 的编码，'
              '共享 BASE 和物理准备没有重复计时。新增编码器各有 41,046 个可训练参数。PT 损失按三根平均，'
              '最大梯度为裁剪前范数。对数方差数含噪声项，另有闭式截距和按训练行确定的后验系数。'
              '拟合日志中的逐步目标含先验罚项，终态 loss 是不带罚项的限制似然目标，两者不宜直接相减。',
              '', '## 三维结构缺失的行','',
              '|臂|Egb MAE|Egb RMSE|Egc MAE|Egc RMSE|','|---|---:|---:|---:|---:|']
    for a,x in details.items():
        lines.append('|'+a+'|'+'|'.join(f"{x['missing'][t][m]:.3f}" for t in ('egb','egc') for m in ('mae','rmse'))+'|')
    lines += ['', '仅作缺失诊断。Egb 有 7 行，Egc 有 8 行，各按 3 根汇总原单位误差。'
              '其余任务未缺失几何。固定全样本评分包含这些行，未用此表改动评价。']
    return '\n'.join(lines)+'\n'


if __name__ == '__main__':
    root = Path(sys.argv[1])
    report, details = describe_jobs(root)
    with (root/'details.json').open('x') as f:
        json.dump(details,f,allow_nan=False,indent=2)
    with (root/'details.md').open('x') as f:
        f.write(render(report,details))
    print('verified inputs, diagnostics for',len(details),'arms')
