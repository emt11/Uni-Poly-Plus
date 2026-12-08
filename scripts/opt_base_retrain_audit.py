"""Freeze all 35 fresh BASE folds and independently recalculate their saved TEST metrics."""
from src.training import seed_policy
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

from scripts.opt_base_retrain import CACHE, DOWN, LOG, OUT, PLAN, RECIPE, SPLITS, TASKS
from scripts.opt_base_retrain_fold import SCHEMA, config
from scripts.run_ua3d_base_ptmid_r1 import read, write
from src.dataset.ua2d_a020_fp_fusion import source_rows
from src.training.glt_dual_runtime import require_tmux
from src.training.ua2d_a020_fp_fusion import transform
from src.training.ua2d_p10k_nofp_align import SOTA, metrics
from src.training.ua3m_paperfuse import summary


def successful_job(name):
    run = read(LOG/f'{name}.job.json')
    if (run['exit'] != 0 or (LOG/f'{name}.exit').read_text().strip() != '0'
            or run['name'] != name or run['start'] > run['end']):
        raise ValueError(f'unsuccessful or inconsistent worker receipt: {name}')
    return run


def freeze():
    if (OUT/'frozen.json').exists():
        raise FileExistsError(OUT/'frozen.json')
    successful_job('pretrain')
    units = {}
    total_updates = 0
    metadata = read(CACHE/'rows.json')
    for task in TASKS:
        source = {r['row']: r for r in metadata[task]}
        for fold, split in enumerate(read(SPLITS/f'{task}.json')['folds']):
            job = successful_job(f'fit_{task}_{fold}')
            folder = OUT/'fit'/task/f'fold{fold}'
            state = read(folder/'consumption.json')
            best = read(folder/'best.json')
            history = [json.loads(s) for s in (folder/'history.jsonl').read_text().splitlines()]
            expected = 70*math.ceil(len(split['train_indices'])/24)
            if ([v['epoch'] for v in history] != list(range(1, 71)) or
                    (state['status'], state['epochs'], state['attempted_updates'], state['completed_updates'],
                     state['test_rows']) != ('COMPLETE', 70, expected, expected, 0) or
                    state['ended'] > job['end'] or best['config'] != config(task, fold)):
                raise ValueError(f'incomplete BASE FT trajectory: {task}/{fold}')
            elected = min(history, key=lambda v: v['validation']['rmse'])
            if (best['schema'], best['epoch'], best['stage'], best['validation']) != (
                    SCHEMA, elected['epoch'], elected['stage'], elected['validation']):
                raise ValueError('BASE earliest strict minimum validation RMSE')
            for name, estimator, epoch in [('best.pt','BEST',best['epoch']), ('terminal.pt','terminal',70)]:
                pack = torch.load(folder/name, weights_only=False, map_location='cpu', mmap=True)
                if (pack['config'], pack['schema'], pack['epoch'], pack['estimator'], pack['scaler']) != (
                        best['config'], SCHEMA, epoch, estimator, best['scaler']):
                    raise ValueError(f'BASE FT weight package identity: {name}')
                del pack
            indices = sorted(split['test_indices'])
            units[f'{task}/{fold}'] = dict(config=best['config'], epoch=best['epoch'], stage=best['stage'],
                    scaler=best['scaler'], best=str(folder/'best.pt'), indices=indices,
                    keys=[source[i]['key'] for i in indices], smiles=[source[i]['smiles'] for i in indices],
                    available=[source[i]['available'] for i in indices])
            total_updates += expected
    if (len(units), total_updates) != (35, 56000):
        raise ValueError('BASE FT inventory at freeze')
    write(OUT/'frozen.json', dict(plan=PLAN, recipe=RECIPE, time=time.time(), units=units))


def audit():
    if (OUT/'results.json').exists():
        raise FileExistsError(OUT/'results.json')
    frozen = read(OUT/'frozen.json')
    successful_job('prepare')
    successful_job('pretrain')
    successful_job('freeze')
    pt = read(OUT/'pretrain/consumption.json')
    if (pt['status'], pt['attempted_updates'], pt['completed_updates'], pt['microbatches'],
            pt['presentations'], pt['prepared_presentations']) != ('COMPLETE', 10000, 10000, 60000, 10080000, 10080000):
        raise ValueError('BASE PT consumption')
    values = {k: {task: [] for task in TASKS} for k in ('r2','rmse','mae')}
    tested = missing = updates = 0
    for task in TASKS:
        seen = Counter()
        split = read(SPLITS/f'{task}.json')
        for fold, part in enumerate(split['folds']):
            fit_job = successful_job(f'fit_{task}_{fold}')
            job = successful_job(f'test_{task}_{fold}')
            unit = frozen['units'][f'{task}/{fold}']
            test_dir = OUT/'test'/task/f'fold{fold}'
            state = read(test_dir/'consumption.json')
            rows = sorted(part['test_indices'])
            if (not fit_job['end'] < frozen['time'] < job['start'] <= state['started'] or
                    (state['status'], state['attempted_updates'], state['completed_updates'], state['test_rows']) != (
                        'COMPLETE', 0, 0, len(rows)) or rows != unit['indices']):
                raise ValueError(f'BASE fitted and frozen TEST chronology: {task}/{fold}')
            keys, labels, smiles = source_rows(task, rows, DOWN, SPLITS)
            truth = transform(transform(labels,unit['scaler']).astype(np.float32),unit['scaler'],True)
            availability = np.asarray([(True, v, True) for v in unit['available']], dtype=bool)
            with np.load(test_dir/'predictions.npz', allow_pickle=False) as data:
                if (data['indices'].tolist() != rows or not np.array_equal(keys, data['sample_keys']) or
                        unit['keys'] != keys.tolist() or unit['smiles'] != smiles or data['smiles'].tolist() != smiles or
                        data['y_pred'].shape != truth.shape or not np.array_equal(data['y_true'], truth) or
                        not np.array_equal(data['availability'], availability)):
                    raise ValueError(f'BASE original rows, labels or geometry identity: {task}/{fold}')
                measured = metrics(truth, data['y_pred'])
            if measured != read(test_dir/'metrics.json'):
                raise ValueError('BASE recomputed formal metrics disagree')
            for name in values:
                values[name][task].append(measured[name])
            seen.update(rows)
            tested += len(rows)
            missing += int((~availability[:,1]).sum())
            updates += read(OUT/'fit'/task/f'fold{fold}/consumption.json')['completed_updates']
        if seen != Counter(range(split['sample_count'])):
            raise ValueError(f'BASE out-of-fold coverage: {task}')
    if (tested, missing, updates, len(frozen['units'])) != (5875, 15, 56000, 35):
        raise ValueError('BASE final row or training budget')
    formal = {k: summary(v) for k, v in values.items()}
    score = formal['r2']['macro']
    lines = ['# BASE 重新预训练与正式 TEST', '',
             f'F_PD_N1_F0 重新训练后，七任务等权的正式 macro R² 为 **{score:.3f}**。'
             '各任务为五个外折的算术均值与样本标准差，完整精度保存在 results.json。', '',
             '|任务|实测 BASE R²|论文最佳均值|论文模型|BASE 减论文|',
             '|---|---:|---:|---|---:|']
    for task, per_task in formal['r2']['tasks'].items():
        name, model, paper = SOTA[task]
        lines.append(f"|{name}|{per_task['mean']:.3f} ± {per_task['std']:.3f}|{paper:.3f}|"
                     f"{model}|{per_task['mean']-paper:+.3f}|")
    ft_rule = '每折均为 42' if seed_policy.ordinary() else '为 42 加折号'
    lines.extend(['', f'PT seed 42，FT seed {ft_rule}，全部采用 paper5_outer。研究共享开发 TEST，'
                  '跨 PT seed 和跨数据集表现尚待独立评价。历史权重与原缓存的逐字节一致性未验证。'
                  '论文列采用各任务的最佳配置，样本及种子口径见[协议](../../../PIPELINE.md)和'
                  '[论文表](../../../SOTA_RESULT.md)。独立审查 PENDING。'])
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')
    write(OUT/'results.json', dict(plan=PLAN, recipe=RECIPE, formal=formal, reference_macro=score,
          required_combo_delta=.010, absolute_score_for_display=score+.010,
          pt_updates=10000, pt_presentations=10080000, ft_updates=updates, folds=35, test_rows=tested,
          missing_3d=missing, shared_development_test=True, independent_review='PENDING'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('freeze', 'audit'))
    args = parser.parse_args()
    require_tmux()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('BASE freeze and audit use CPU only')
    torch.set_num_threads(1)
    (freeze if args.phase == 'freeze' else audit)()
