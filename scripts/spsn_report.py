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


def formal_report(project, out, reports):
    reg = read(out/'registration.json')
    ledger = read(out/'jobs.json')
    freeze = read(out/'frozen.json')
    data = read_cohort(project, labels=True)
    folders = {}
    records = {}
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
                            wall_seconds=fit['end']-fit['start'], gradual=best.get('diagnostics',{}))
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
    (reports/'FINAL_REPORT.md').write_text(
        '# SPSN 研究报告\n\n'+f'A5 相对历史指定 BASE 的差为 {historical_delta:+.3f}。'
        f'同期重新训练 BASE 的配对差为 {pairs["A5-BASE"]["mean"]:+.3f}。'
        '完整逐折结果见 RESULTS，机制结果见 ABLATION。独立审查待登记。\n')
