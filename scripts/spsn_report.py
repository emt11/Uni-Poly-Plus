"""Recompute registered held-out predictions and report task/seed contrasts."""
import csv
import json
from pathlib import Path

import numpy as np

from src.dataset.spsn import TASKS, read, read_cohort, write
from src.training.spsn import sha
from src.training.ua2d_p10k_nofp_align import metrics


def predictions(folder, arm):
    if arm == 'BASE':
        with (folder/'predictions.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        return (np.array([int(r['row']) for r in rows]), np.array([float(r['y_true']) for r in rows]),
                np.array([float(r['y_pred']) for r in rows]), np.array([r['sample_key'] for r in rows]),
                np.array([bool(int(r['geometry_available'])) for r in rows]))
    with np.load(folder/'predictions.npz', allow_pickle=False) as p:
        return tuple(p[k] for k in ('row','y_true','y_pred','key','geometry'))


def stats(values):
    return dict(mean=float(np.mean(values)), sd=float(np.std(values, ddof=1)) if len(values)>1 else None,
                minimum=float(np.min(values)), per_seed=values)


PAPER = dict(eea=(.934,.013), egb=(.923,.009), egc=(.911,.008), ei=(.839,.018),
             eps=(.787,.033), nc=(.856,.032), xc=(.423,.102))


def formal_report(project, out, reports):
    reg = read(out/'registration.json')
    ledger = read(out/'jobs.json')
    freeze = read(out/'frozen.json')
    data = read_cohort(project, labels=True)
    folders = {}
    records = {}
    for root in reg['roots']:
        job = ledger[f'pt/BASE/{root}']
        consumption = read(Path(job['folder'])/'output/consumption.json')
        if (job['exit'], consumption['completed_updates'], consumption['presentations']) != (0, 10000, 10080000):
            raise ValueError(f'BASE PT seed {root} incomplete')
    for key, spec in reg['units'].items():
        test = ledger[f'test/{key}']
        fit = ledger[f'ft/{key}']
        if test['exit'] != 0 or fit['exit'] != 0 or test['start'] < freeze['unix']:
            raise ValueError('failed worker or TEST predates freeze')
        output = Path(test['folder'])/'output'
        record = read(output/'consumption.json')
        usage = read(Path(fit['folder'])/'output/consumption.json')
        for epoch_field, expected in (('epochs', spec['epochs']), ('completed_updates', spec['updates']),
                                      ('attempted_updates',spec['updates']),
                                      ('train_rows',spec['counts']['train']*spec['epochs']),
                                      ('validation_rows',spec['counts']['validation']*spec['epochs'])):
            if usage[epoch_field] != expected:
                raise ValueError(f'{key}: wrong consumption {epoch_field}')
        if record['test_rows'] != spec['counts']['test'] or sha(freeze['models'][key]['file']) != freeze['models'][key]['sha256']:
            raise ValueError('formal consumption or frozen checkpoint differs')
        task, fold = spec['task'], spec['fold']
        indices, truth, estimate, keys, geometry = predictions(output, spec['arm'])
        split = read(project/'data/splits/mips_paper5_outer'/f'{task}.json')['folds'][fold]
        rows = [data[task][i] for i in split['test_indices']]
        if not all(np.array_equal(a,b) for a,b in (
            (indices,split['test_indices']), (truth,[r[-1] for r in rows]),
            (keys,[r[0] for r in rows]), (geometry,[r[2] for r in rows]))):
            raise ValueError(f'{key}: TEST row identity mismatch')
        scores = metrics(truth, estimate)
        detail = read(output/'metrics.json')
        history = [json.loads(line) for line in (Path(fit['folder'])/'output/history.jsonl').open()]
        best = min(history,key=lambda entry: entry['validation']['rmse'])
        best_reported = detail.get('best_epoch',detail.get('epoch'))
        if len(history)!=spec['epochs'] or best['epoch']!=best_reported:
            raise ValueError(f'{key}: fold BEST mismatch')
        records[key] = dict(scores=scores, best_epoch=best_reported, parameters=usage.get('parameters'),
                            wall_seconds=fit['end']-fit['start'], diagnostics=detail.get('diagnostics',{}),
                            max_gradient=max((h.get('max_gradient',0.) for h in history)) or None,
                            initial_loss=history[0].get('mean_loss',history[0].get('train_loss')),
                            final_loss=history[-1].get('mean_loss',history[-1].get('train_loss')))
        folders.setdefault(spec['arm'],{}).setdefault(spec['root'],{}).setdefault(task,[]).append(scores)
    aggregate = {}
    for arm, roots in folders.items():
        details = {}
        for root, task_scores in roots.items():
            details[root] = {task:{metric:stats([r[metric] for r in rows])
                                   for metric in ('r2','rmse','mae')} for task,rows in task_scores.items()}
        values = [float(np.mean([details[s][task]['r2']['mean'] for task in TASKS])) for s in reg['roots']]
        per_task_seed_stats = {task:stats([details[s][task]['r2']['mean'] for s in reg['roots']]) for task in TASKS}
        aggregate[arm] = dict(macro=stats(values), folds=details, per_task_seed_stats=per_task_seed_stats)
    pairs = {}
    for a,b in ([reg['main_comparison']] + reg['mechanisms'] + [['A5','R3'],['A1','R3']]):
        pairs[f'{a}-{b}'] = stats([x-y for x,y in zip(aggregate[a]['macro']['per_seed'],
                                                     aggregate[b]['macro']['per_seed'],strict=True)])
    historical_delta = aggregate['A5']['macro']['mean'] - reg['historical_base']
    write(out/'report.json',dict(phase='FORMAL_COMPLETE', arms=aggregate, units=records, comparisons=pairs,
         historical_delta=historical_delta, performance_pass=historical_delta>=reg['threshold'],
         independent_review='PENDING'))
    lines = ['# SPSN 正式 TEST', '', '七任务纸面划分 paper5_outer，五折等权，再对三个训练种子报告均值和样本标准差。',
             '', '|模型|Macro R²|种子 SD|最差 seed|42|142|242|', '|---|---:|---:|---:|---:|---:|---:|']
    for arm, values in aggregate.items():
        macro = values['macro']
        numbers = [macro['mean'],macro['sd'],macro['minimum'],*macro['per_seed']]
        lines.append(f'|{arm}|'+'|'.join(f'{x:.3f}' for x in numbers)+'|')
    lines.extend(['', '## 逐任务与逐种子结果', '', '|模型|seed|任务|R²|RMSE|MAE|','|---|---:|---|---:|---:|---:|'])
    for arm, values in aggregate.items():
        for seed in reg['roots']:
            for task in TASKS:
                q = values['folds'][seed][task]
                lines.append(f'|{arm}|{seed}|{task}|{q["r2"]["mean"]:.3f}|{q["rmse"]["mean"]:.3f}|{q["mae"]["mean"]:.3f}|')
    (reports/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    lines = ['# SPSN 机制消融', '', '|配对|Δmacro R²|跨种子 SD|最小差值|','|---|---:|---:|---:|']
    for pair,v in pairs.items():
        lines.append(f'|{pair}|{v["mean"]:+.3f}|{v["sd"]:.3f}|{v["minimum"]:+.3f}|')
    (reports/'ABLATION.md').write_text('\n'.join(lines)+'\n')
    ref = sorted((a for a in aggregate if a.startswith('R')),
                 key=lambda name: (-aggregate[name]['macro']['mean'], aggregate[name]['macro']['sd'], name))
    a5 = aggregate['A5']['macro']
    base = aggregate['BASE']['macro']
    historical = reg['historical_base']
    paper_rows = []
    for task in TASKS:
        candidate = aggregate['A5']['per_task_seed_stats'][task]['mean']
        literature, sd = PAPER[task]
        name = 'Periodic-TDL (+Chem, +RC)' if task in ('egb','egc') else 'Periodic-TDL'
        paper_rows.append(f'|{task}|{candidate:.3f}|{literature:.3f} ± {sd:.3f}|{name}|{candidate-literature:+.3f}|')
    sections = [
        '# SPSN 研究报告', '',
        f'历史指定 BASE 为 {historical:.3f}。同期从零 BASE 为 {base["mean"]:.3f} ± {base["sd"]:.3f}，'
        f'SPSN A5 为 {a5["mean"]:.3f} ± {a5["sd"]:.3f}，'
        f'配对差 {pairs["A5-BASE"]["mean"]:+.3f}，相对历史 BASE {historical_delta:+.3f}。',
        f'正式历史性能门槛通过状态为 {historical_delta>=reg["threshold"]}。独立审查状态为 PENDING。',
        '', '## 方案', '',
        '同一 P-SMILES 生成的周期 2D 图和冻结重原子三聚体分别用于原子化学和局部空间拓扑。'
        '参考包含周期 GIN、SchNet、两路拼接和 Morgan MLP。SPSN 从 2.5、3.5、4.5 Å 下的嵌套 VR 复形读取顶点、'
        '边及三角形。空间边和化学边通过类型区分，三角形由排序后的三条边长编码。',
        '两个跨阶层使用边界关联作平均聚合。边读取其端点和含有该边的三角形，三角形读取三条边，'
        '原子读取关联边与图邻居。三个尺度共用参数。中央单元用于原子读出。',
        '持久秩 C₁(s,t) 计数满足 birth ≤ s 且 death > t 的 H1 区间。最大边长处仍存活的区间保留右删失。'
        'A3 与 A4 的 PH 向量同宽，Betti 网格包含秩网格，比较同时涉及编码和尺度分辨率。'
        'A5 以初值为零的标量缩放 PH 更新，随后拼接周期图表示。',
        '', '## 正式性能与稳定性', '',
        f'四个参考的完整正式 macro 排序为 {"、".join(ref)}。预登记 A0 为 R3。SPSN 最差 seed 宏均值 {a5["minimum"]:.3f}，'
        f'同期 BASE 最差 seed {base["minimum"]:.3f}。单模型按任务内五折平均，各任务等权。',
        '', '|任务|SPSN 三种 seed 的均值|论文最佳值|模型|差值|','|---|---:|---:|---|---:|',
        *paper_rows,
        '', f'论文七任务最佳值包络为 {np.mean([x[0] for x in PAPER.values()]):.3f}。'
        '双方 cohort、切分和训练种子未证明等价，论文列用于数值对照。完整折与种子记录见 RESULTS.md。',
        '', '## 机制与限制', '',
        'Ablation.md 对照包括多尺度图、跨阶传播、Betti、持久秩及残差门控。'
        '三聚体有限边界、单份构象及小样本任务的 fold 变差限制材料层面的解释。'
        '同种子与异卡测试只验证已运行的数值前置。跨种子稳定性采用三个已登记根种子的实际分布。',
        '', '## 运行和失败', '',
        'PT 3 条每条 10K、FT 和 TEST 各 1050 个。原启动器的三个 BASE PT 进程在数值配置阶段退出，'
        '消耗为零，修订后继承已完成参考作业。真实错误和调度账本见虚拟工作树之外的 results/ua3d_spsn_20261211/r1。',
        'PGST 未纳入本轮冻结矩阵，是否建立新方案由完整 SPSN 机制结果决定。',
    ]
    (reports/'FINAL_REPORT.md').write_text('\n'.join(sections)+'\n')
