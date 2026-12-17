"""Numerical reporting of the fixed seven arms. Never average predictions."""
from statistics import fmean,stdev
from scripts.chainmap_common import (ARMS,FOLDS,OUT,PLAN,ROOT,SEEDS,TASKS,TUNES,
        iso,require,sha256,write)
from scripts.chainmap_stages import unit
from scripts.ph_stability_eval import (HISTORICAL_BASE as BASE,TASK_LABELS,cell_summary)

PAIRS=(('J','C'),('J','D'),('J','P'),('W','C'),('H','C'),('S','C'),('C','D'),('D','P'))
CELLS=tuple((s,f) for s in SEEDS for f in TUNES)
PAPER=dict(eea=(.934,.013),egb=(.923,.009),egc=(.911,.008),ei=(.839,.018),eps=(.787,.033),
           nc=(.856,.032),xc=(.423,.102))


def spread(values):
    return max(values)-min(values)


def aggregate(scores):
    expected={a+'/'+unit((s,t,k,f)) for s,t in CELLS for k in TASKS for f in FOLDS for a in ARMS}
    require(scores.keys()==expected,'missing or extra arm, seed, task or fold')
    arms={}
    for a in ARMS:
        cells={}
        for s,t in CELLS:
            values={k:[scores[a+'/'+unit((s,t,k,f))]['r2'] for f in FOLDS] for k in TASKS}
            row=cell_summary(values)
            row.update(target_met=row['macro']>.810,delta_base=row['macro']-BASE,
                    performance_pass=row['macro']-BASE>=.010)
            cells[unit((s,t))]=row
        numbers=[v['macro'] for v in cells.values()]
        tasks={}
        for k in TASKS:
            data=[v['tasks'][k]['mean'] for v in cells.values()]
            tasks[k]=dict(mean=fmean(data),cell_sd=stdev(data),range=spread(data),
                           delta_paper=fmean(data)-PAPER[k][0])
        by_ft={str(t):[cells[unit((s,t))]['macro'] for s in SEEDS] for t in TUNES}
        by_pt={str(s):[cells[unit((s,t))]['macro'] for t in TUNES] for s in SEEDS}
        checks=dict(all_over=min(numbers)>.810,max_cross_pt_sd=max(map(stdev,by_ft.values())),
            max_cross_pt_range=max(map(spread,by_ft.values())),max_cross_ft_range=max(map(spread,by_pt.values())),
            max_task_range=max(v['range'] for v in tasks.values()))
        stable=(checks['all_over'] and checks['max_cross_pt_sd']<=.003 and checks['max_cross_pt_range']<=.005
                and checks['max_cross_ft_range']<=.005 and checks['max_task_range']<=.020)
        mean=fmean(numbers)
        arms[a]=dict(cells=cells,tasks=tasks,macro=mean,cell_sd=stdev(numbers),minimum=min(numbers),
            maximum=max(numbers),over=sum(x>.810 for x in numbers),delta_base=mean-BASE,
            target_met=mean>.810,performance_pass=mean-BASE>=.010,stability=checks,stable=stable)
    comparisons={}
    for a,b in PAIRS:
        x,y=arms[a],arms[b]
        delta=x['macro']-y['macro']
        diffs={k:x['cells'][k]['macro']-y['cells'][k]['macro'] for k in x['cells']}
        roots={str(s):fmean(diffs[unit((s,t))] for t in TUNES) for s in SEEDS}
        task_deltas={k:x['tasks'][k]['mean']-y['tasks'][k]['mean'] for k in TASKS}
        omit={k:fmean(v for name,v in task_deltas.items() if name!=k) for k in TASKS}
        positive=sum(v>0 for v in diffs.values())
        comparisons[a+'-'+b]=dict(delta=delta,by_task=task_deltas,by_pt=roots,by_cell=diffs,
            positive=positive,retention_delta=delta>.003,leave_one_task_out=omit,
            gain_evidence=delta>.003 and positive>=5 and min(roots.values())>0)
    result=dict(plan=PLAN,arms=arms,comparisons=comparisons,primary='J',n_cells=6,
                formal_folds=len(scores),target_met=arms['J']['target_met'],
                performance_pass=arms['J']['performance_pass'],stable=arms['J']['stable'],
                main_gain=comparisons['J-C']['gain_evidence'],historical_base=BASE,
                paper={k:dict(mean=v[0],sd=v[1],model='Periodic-TDL'+(' (+Chem, +RC)' if k in ('egb','egc') else ''))
                       for k,v in PAPER.items()},paper_envelope=fmean(v[0] for v in PAPER.values()))
    return result


def md(result):
    lines=['# CHAINMAP r1 七任务正式 TEST','',
      '完整评估包含 210 组同折父模型和 1,260 个解析预测器。每个任务先取五折均值和样本标准差，'
      '七个任务等权得到每格 macro R²，再汇总 3 个预训练根与 2 个微调种子的六格分数。'
      '未对不同格的预测取平均。共享开发评价，不能推断跨数据集泛化。','',
      '|臂|42 / 42|42 / 43|142 / 42|142 / 43|242 / 42|242 / 43|六格均值|格间 SD|最低|Δ BASE|>0.810|',
      '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,v in result['arms'].items():
        cells=''.join(f"|{z['macro']:.3f}" for z in v['cells'].values())
        lines.append(f"|{name}{cells}|{v['macro']:.3f}|{v['cell_sd']:.3f}|{v['minimum']:.3f}|"
                     f"{v['delta_base']:+.3f}|{v['over']}/6|")
    lines+=['','## 同期配对','',
        '|配对|六格等权 Δ|正向格数|PT 42|PT 142|PT 242|逐一去掉任务后的 Δ 范围|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for pair,v in result['comparisons'].items():
        roots=''.join(f'|{x:+.3f}' for x in v['by_pt'].values())
        omit=v['leave_one_task_out'].values()
        lines.append(f"|{pair}|{v['delta']:+.3f}|{v['positive']}/6{roots}|{min(omit):+.3f} 至 {max(omit):+.3f}|")
    lines+=['','J−C 为主配对。W、H、S 各自相对 C 仅替换一个匹配槽，J 同时替换三个。'
        'J−D 与 C−D 还改变输入容量和核权重先验。D−P 涵盖全部新增输入与求解方法。'
        '所有模型共享同格父模型及划分，预训练根同时影响 P 和 O。六格之间存在依赖。','',
        '## 论文数值对照','',
        '|任务|P|D|C|J|J−C|论文最佳均值 ± SD|配置|J−论文|',
        '|---|---:|---:|---:|---:|---:|---:|---|---:|']
    for k in TASKS:
        vals=''.join(f"|{result['arms'][a]['tasks'][k]['mean']:.3f}" for a in ('P','D','C','J'))
        delta=result['comparisons']['J-C']['by_task'][k]
        p=result['paper'][k]
        d=result['arms']['J']['tasks'][k]['delta_paper']
        lines.append(f"|{TASK_LABELS[k]}{vals}|{delta:+.3f}|{p['mean']:.3f} ± {p['sd']:.3f}|{p['model']}|{d:+.3f}|")
    lines+=['',f"论文数值取项目 SOTA_RESULT.md 各任务最佳配置，七项包络为 {result['paper_envelope']:.3f}。"
        '本项目采用 paper5_outer，保留 5,875 行及 15 个缺失几何样本。'
        '[Periodic-TDL 表 S1](https://arxiv.org/pdf/2605.26833#page=35) 列出 Egc 4,124、Xc 430 行，项目分别为 3,380、432 行。'
        '[下游参考实现](https://github.com/yasharthy/Periodic-TDL/blob/f3ba6dff6f0d065accdd235dfba160324714f30b/code/5_downstream.py)'
        '默认训练种子 17，折内划分 random_state 为 42。该代码默认值不能证明论文实际运行的种子。'
        '双方都用五折，最终行集及每折成员未证实相同，仅作数值对照。','',
        '## 分任务五折均值 ± 样本标准差','',
        '|臂|PT|FT|'+''.join(TASK_LABELS[k]+'|' for k in TASKS),'|---|---:|---:|'+'---:|'*len(TASKS)]
    for name,v in result['arms'].items():
        for cell,row in v['cells'].items():
            values=''.join(f"{x['mean']:.3f} ± {x['std']:.3f}|" for x in row['tasks'].values())
            lines.append('|'+name+'|'+cell.replace('-','|')+'|'+values)
    lines+=['','完整精度和逐项判定保存在同目录的 summary.json，逐折指标在 metrics.json。'
              '计算完成与独立验收分别记录。','']
    return '\n'.join(lines)


def report(record):
    result=aggregate(record['scores'])
    result.update(utc=iso(),predictions=sum(r['rows'] for r in record['scores'].values()),
           metrics=sha256(OUT/'metrics.json'),reference=sha256(ROOT/'SOTA_RESULT.md'),
           independent_review='PENDING_AT_RECOMPUTE',formal_test='COMPLETE')
    with (OUT/'report.md').open('x') as f:
        f.write(md(result))
    write(OUT/'summary.json',result)
