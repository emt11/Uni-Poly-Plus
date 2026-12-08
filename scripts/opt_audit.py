"""Serial three-arm path-degree campaign, global freeze and final CPU audit."""
from collections import Counter
import fcntl
import itertools
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

from scripts.base_physhead_eval import PAPER
from scripts.native_path_model import relations
from scripts.opt_protocol import ARMS, CACHE, DOWN, OUT, PLAN, ROOT, SPLITS, TASKS, config, CONTROL, PRIMARY, PAIRS, LOG
from scripts.run_path_degree import accounting
from scripts.periodic_opt_device import attempt_gpu, environment, gpu
from scripts.run_ua3d_base_ptmid_r1 import read, write
from src.dataset.ua2d_a020_fp_fusion import source_rows
from src.training.ua2d_a020_fp_fusion import transform
from src.training.ua2d_p10k_nofp_align import metrics
from src.training.ua3m_paperfuse import summary

UNITS = tuple(itertools.product(ARMS, TASKS, range(5)))

REFERENCE = 0.804675462276949
TARGET = 0.805
THRESHOLD = 0.814675462276949


def freeze(jobs):
    identities = read(CACHE / 'rows.json')
    result = {}
    for arm, task, fold in UNITS:
        key = f'{arm}/{task}/{fold}'
        job = jobs['fit'][key]
        folder = Path(job['folder'])
        best = read(folder / 'best.json')
        state = read(folder / 'consumption.json')
        split = read(SPLITS / f'{task}.json')['folds'][fold]
        expected_steps = 70 * ((len(split['train_indices']) + 23) // 24)
        if (job['exit'] or not state['complete'] or state['epochs'] != 70
                or state['completed'] != state['attempted'] or state['completed'] != expected_steps
                or best['config'] != config(arm,task,fold,physical_gpu=attempt_gpu(job))
                or not all((folder / p).is_file() for p in ('best.pt','terminal.pt'))):
            raise ValueError(f'incomplete trained model at freeze: {key}')
        rows = sorted(split['test_indices'])
        source = {entry['row']: entry for entry in identities[task]}
        result[key] = dict(best=str(folder / 'best.pt'), config=best['config'], epoch=best['epoch'],
                           scaler=best['scaler'], indices=rows, keys=[source[i]['key'] for i in rows],
                           available=[source[i]['available'] for i in rows],
                           smiles=[source[i]['smiles'] for i in rows])
    write(OUT / 'frozen.json', dict(plan=PLAN, time=time.time(), primary=PRIMARY, units=result))


def audit():
    jobs = read(OUT / 'jobs.json')
    frozen = read(OUT / 'frozen.json')
    if (frozen['plan'] != PLAN or frozen['primary'] != PRIMARY
            or len(frozen['units']) != len(UNITS) or len(jobs['fit']) != len(UNITS) or len(jobs['test']) != len(UNITS)):
        raise ValueError('incomplete formal inventory')
    structure = relations()
    formal, by_metric, by_size = {}, {}, {}
    for arm in ARMS:
        scores = {name: {task: [] for task in TASKS} for name in ('r2','rmse','mae')}
        by_size[arm] = {}
        successful_updates = missing_geometry = tested = 0
        for task in TASKS:
            seen = Counter()
            size_errors = {'1-15': [], '16-30': [], '31+': []}
            for fold in range(5):
                key = f'{arm}/{task}/{fold}'
                unit, fit_job, test_job = frozen['units'][key], jobs['fit'][key], jobs['test'][key]
                folder = Path(test_job['folder'])
                if (fit_job['end'] > frozen['time'] or test_job['start'] <= frozen['time']
                        or fit_job['exit'] or test_job['exit']
                        or unit['config'] != config(arm,task,fold,physical_gpu=attempt_gpu(fit_job))):
                    raise ValueError(f'formal chronology or identity: {key}')
                rows = sorted(read(SPLITS / f'{task}.json')['folds'][fold]['test_indices'])
                keys, truth, smiles = source_rows(task,rows,DOWN,SPLITS)
                original = transform(transform(truth,unit['scaler']).astype(np.float32),unit['scaler'],True)
                state = read(folder / 'consumption.json')
                expected_mask = np.asarray([(True, a, True) for a in unit['available']], dtype=bool)
                if (not state['complete'] or state['test_rows'] != len(rows)
                        or unit['indices'] != rows or unit['keys'] != keys.tolist() or unit['smiles'] != smiles):
                    raise ValueError(f'frozen cohort mismatch: {key}')
                with np.load(folder / 'predictions.npz',allow_pickle=False) as p:
                    if (p['indices'].tolist() != rows or p['sample_keys'].tolist() != keys.tolist()
                            or p['smiles'].tolist() != smiles or not np.array_equal(p['y_true'],original)
                            or p['y_pred'].shape != original.shape or not np.isfinite(p['y_pred']).all()
                            or not np.array_equal(p['availability'],expected_mask)):
                        raise ValueError(f'prediction row, label or availability mismatch: {key}')
                    measured = metrics(original,p['y_pred'])
                    residual = p['y_pred'].astype(np.float64) - original.astype(np.float64)
                    for chem, error in zip(smiles,residual):
                        n = structure[chem][0]
                        size_errors['1-15' if n <= 15 else '16-30' if n <= 30 else '31+'].append(error)
                if measured != read(folder / 'metrics.json'):
                    raise ValueError(f'formal metric mismatch: {key}')
                successful_updates += read(Path(fit_job['folder']) / 'consumption.json')['completed']
                missing_geometry += sum(not a for a in unit['available'])
                tested += len(rows)
                for metric, value in measured.items():
                    scores[metric][task].append(value)
                seen.update(rows)
            if seen != Counter(range(read(SPLITS / f'{task}.json')['sample_count'])):
                raise ValueError(f'OOF coverage: {task}')
            by_size[arm][task] = {}
            for group, residuals in size_errors.items():
                errors = np.asarray(residuals)
                by_size[arm][task][group] = dict(n=len(errors), mae=float(np.abs(errors).mean()) if len(errors) else None,
                                                 rmse=float(np.sqrt(np.mean(errors**2))) if len(errors) else None)
        if (successful_updates, missing_geometry, tested) != (56000,15,5875):
            raise ValueError(f'successful budget or missing geometry: {arm}')
        formal[arm] = summary(scores['r2'])
        by_metric[arm] = {metric:summary(values)['tasks'] for metric,values in scores.items()}
    for arm in ARMS:
        for task in TASKS:
            for group, value in by_size[arm][task].items():
                reference = by_size[CONTROL][task][group]
                for metric in ('rmse','mae'):
                    value[f'{metric}_minus_control'] = value[metric]-reference[metric] if value['n'] else None
    paired = {}
    for a,b in PAIRS:
        delta = {task: (np.asarray(formal[a]['tasks'][task]['folds'])
                        - formal[b]['tasks'][task]['folds']).tolist() for task in TASKS}
        paired[f'{a}-{b}'] = summary(delta)
    primary = formal[PRIMARY]['macro']
    write(OUT / 'results.json',dict(plan=PLAN, formal=formal, primary=PRIMARY, historical_base=REFERENCE,
          target_met=primary>=TARGET, performance_pass=primary>=THRESHOLD, independent_review='PENDING',
          contrasts={f'{a}-{b}':formal[a]['macro']-formal[b]['macro'] for a,b in PAIRS},
          fold_paired_r2=paired, metrics=by_metric, size_groups=by_size, budget=accounting(jobs)))

    report = [f'# {PLAN} / r1', '', 'MID50，固定 FT seed 42，七任务 paper5_outer 共享开发 TEST。', '',
              '|臂|正式 macro R²|Δ同期控制|Δ历史 F|', '|---|---:|---:|---:|']
    for arm in ARMS:
        value = formal[arm]['macro']
        report.append(f"|{arm}|{value:.3f}|{value-formal[CONTROL]['macro']:+.3f}|{value-REFERENCE:+.3f}|")
    report += ['', '|任务|'+'|'.join(ARMS)+'|论文最佳 mean±std|对应模型|主候选−论文|',
               '|---|'+'---:|'*len(ARMS)+'---:|---|---:|']
    for task in TASKS:
        values = [formal[arm]['tasks'][task] for arm in ARMS]
        mean, std = PAPER[task]
        paper_model = 'Periodic-TDL (+Chem, +RC)' if task in ('egb','egc') else 'Periodic-TDL'
        report.append('|'+task+'|'+ '|'.join(f"{v['mean']:.3f}±{v['std']:.3f}" for v in values)
                      +f"|{mean:.3f}±{std:.3f}|{paper_model}|{formal[PRIMARY]['tasks'][task]['mean']-mean:+.3f}|")
    report += ['', f'主候选 {PRIMARY} 原值 {primary!r}，target_met={primary>=TARGET}，performance_pass={primary>=THRESHOLD}。',
               '独立审查 PENDING。论文逐任务最佳配置、样本与训练种子口径见 [参考表](../../../../SOTA_RESULT.md)。',
               '完整逐折配对差、RMSE/MAE、结构大小分组及累计消费见 [正式数据](results.json)。']
    (OUT/'report.md').write_text('\n'.join(report)+'\n')


if __name__ == '__main__':
    audit()
