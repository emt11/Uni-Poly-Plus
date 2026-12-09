"""Verify cohort and R0, select validation recipes, and audit frozen predictions."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import json
import math
import subprocess
import sys
import time

import numpy as np
import torch

from scripts.base_optimization_r1_fold import MatchedBase, optimizer_ft, pack_read
from scripts.base_optimization_r1_protocol import (
    CACHE, CFG, CODE, CONTROL, CONTROL_ARM, DOWN, FOLDS, HOME, LOG, MUTABLE, OUT,
    PARENT, PLAN, REGISTRY, SCHEMA, SPLITS, TASKS, commit, fold_key, folder, read,
    regularization_specs, sha, write,
)
from scripts.periodic_opt_device import UUIDS
from src.dataset.ua2d_a020_fp_fusion import source_rows
from src.modules import ua3d_base_opt_r6 as r6
from src.training.ua2d_a020_fp_fusion import scaler_validate, transform
from src.training.ua2d_p10k_nofp_align import SOTA, metrics
from src.training.ua3m_paperfuse import summary

MANIFEST = OUT/'dispatch.json'


def checked_exit(path):
    if Path(path).read_text().strip() != '0':
        raise ValueError(f'unsuccessful job {path}')


def history(path, epochs):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()][:epochs]
    if [r['epoch'] for r in rows] != list(range(1, epochs+1)):
        raise ValueError(f'incomplete fit history {path}')
    return rows


def job(phase, name, task, fold, *, out=OUT, log=LOG, devices=(2,)):
    dest = out/phase/name/task/f'fold{fold}'
    p = log/phase/name/task/f'fold{fold}'
    row = read(p/'job.json')
    state = read(dest/'consumption.json')
    checked_exit(p/'worker.exit')
    card = row['physical_gpu']
    if (row['exit'] != 0 or row['unit'] != [name, task, fold] or card not in devices
            or row['gpu_uuid'] != UUIDS[str(card)] or state['physical_gpu'] != card
            or state['status'] != 'COMPLETE' or state['pid'] != row['pid']
            or not row['start'] <= state['start_time'] <= state['end_time'] <= row['end']):
        raise ValueError(f'{phase} job receipt mismatch {name}/{task}/{fold}')
    return row, state


def val_check(task, fold, unit, scaler):
    split = read(SPLITS/f'{task}.json')['folds'][fold]
    rows = sorted(split['validation_indices'])
    keys, labels, _ = source_rows(task, rows, DOWN, SPLITS)
    order = np.searchsorted(rows, split['validation_indices'])
    ids, keys = np.asarray(rows)[order], keys[order]
    truth = transform(transform(labels[order], scaler).astype(np.float32), scaler, True)
    with np.load(unit['validation_prediction'], allow_pickle=False) as pred:
        if (not np.array_equal(ids, pred['indices']) or not np.array_equal(keys, pred['sample_keys'])
                or not np.array_equal(truth, pred['y_true']) or int(pred['epoch']) != unit['epoch']):
            raise ValueError('validation prediction row or scaler identity')
        return metrics(truth, pred['y_pred'])


def parent_inventory():
    frozen = read(PARENT/'frozen.json')
    formal = read(PARENT/'results.json')
    source = read(CACHE/'rows.json')
    if (frozen['recipe'], formal['reference_macro'], len(frozen['units']), formal['test_rows']) != (
            'F_PD_N1_F0', CFG['parent_macro'], 35, 5875):
        raise ValueError('specified 0.795 parent package identity')
    base_log = HOME/'logs'/PARENT.relative_to(HOME/'results')
    for event in ('prepare', 'pretrain', 'freeze', 'audit'):
        checked_exit(base_log/f'{event}.exit')
    parents = {}
    pt = PARENT/'pretrain/deploy.pt'
    pmeta = pack_read(pt)
    if (pmeta['step'], pmeta['seed'], pmeta['recipe']) != (10000, 42, 'F_PD_N1_F0'):
        raise ValueError('parent PT provenance')
    for task in TASKS:
        split = read(SPLITS/f'{task}.json')
        seen = Counter()
        for fold, f in enumerate(split['folds']):
            key = fold_key(task, fold)
            unit = frozen['units'][key]
            path = PARENT/'fit'/task/f'fold{fold}'/'best.pt'
            p = pack_read(path)
            a, b, c = (f[k+'_indices'] for k in ('train','validation','test'))
            if len(set(a+b+c)) != len(a+b+c) or len(a+b+c) != split['sample_count']:
                raise ValueError('split overlap or incomplete cohort')
            expected = [source[task][i] for i in sorted(c)]
            if (str(path), p['schema'], p['estimator'], p['config'], p['epoch'],
                    p['config']['pt'], p['scaler']) != (unit['best'], 'ua3d-base-retrain-ft-r1', 'BEST',
                    unit['config'], unit['epoch'], str(pt), unit['scaler']) or (
                    [v['row'] for v in expected], [v['key'] for v in expected],
                    [v['smiles'] for v in expected], [v['available'] for v in expected]) != (
                    unit['indices'], unit['keys'], unit['smiles'], unit['available']):
                raise ValueError(f'parent package or TEST identity {key}')
            checked_exit(base_log/f'fit_{task}_{fold}.exit')
            checked_exit(base_log/f'test_{task}_{fold}.exit')
            train_rows = sorted(a)
            _, labels, _ = source_rows(task, train_rows, DOWN, SPLITS)
            scaler_validate(labels, np.searchsorted(train_rows, a), unit['scaler'])
            seen.update(c)
            parents[key] = dict(path=str(path), sha256=sha(path), epoch=unit['epoch'],
                                config=unit['config'], scaler=unit['scaler'])
        if seen != Counter(range(split['sample_count'])):
            raise ValueError('TEST cohort incomplete')
    return parents, dict(path=str(pt), sha256=sha(pt), updates=10000, seed=42)


def verify_r0(parents):
    archived = read(CONTROL/'results.json')
    parent = read(CONTROL/'parent.json')
    if archived['formal'][CONTROL_ARM]['r2']['macro'] != CFG['historical_control_macro']:
        raise ValueError('historical R0 score identity')
    if read(CONTROL/'audit.json')['status'] != 'PASS':
        raise ValueError('historical R0 audit')
    subprocess.run(['sha256sum', '--quiet', '-c', str(CONTROL/'source_sha256.txt')],
                   cwd=HOME, check=True)
    proc = read(CONTROL/'interface.json')['checks'][CONTROL_ARM]
    model = MatchedBase(CFG['base_fit'])
    expect = {}
    for stage in ('head', 'joint'):
        _, groups = optimizer_ft(model, stage, CFG['base_fit'])
        expect[f'{stage}_groups'] = groups
    if any(expect[k] != proc[k] for k in expect):
        raise ValueError('historical R0 optimizer inventory differs')
    # Verify archived constructors, training/freeze paths and worker contracts.
    original_topo = (CONTROL/'code/topo_model.py').read_text()
    original_surface = (HOME/'results/ua3d_surface_fusion_20261208/r1/code/surface_model.py').read_text()
    original_worker = (CONTROL/'code/topo_fold.py').read_text()
    expected_snippets = ((original_topo, "super().__init__('BASE-FT')"),
                         (original_topo, "torch.optim.AdamW(groups, weight_decay=.02)"),
                         (original_surface, "TRAIN_JOINT = " + repr(MUTABLE[-3:])),
                         (original_surface, "self.fp_encoder.eval()"),
                         (original_surface, "self.encoder3d.eval()"),
                         (original_worker, "(('head', 10), ('joint', 60))"),
                         (original_worker, "fit(cfg, ds, folder, state)"))
    if any(text not in contents for contents, text in expected_snippets):
        raise ValueError('historical R0 source does not match the registered recipe')
    reference = read(CONTROL/'frozen.json')
    control_log = HOME/'logs'/CONTROL.relative_to(HOME/'results')
    checked_exit(control_log/'slots4/workflow.exit')
    units = {}
    for task, fold in FOLDS:
        key = fold_key(task, fold)
        q = parent['folds'][key]
        if (q['path'], q['sha256'], q['epoch']) != (
                parents[key]['path'], parents[key]['sha256'], parents[key]['epoch']):
            raise ValueError('R0 started from a different parent')
        unit = reference['units'][f'{CONTROL_ARM}/{key}']
        base = CONTROL/'fit'/CONTROL_ARM/task/f'fold{fold}'
        meta = unit['best_meta']
        cfg = meta['config']
        if (cfg['seed'], cfg['batch'], cfg['epochs'], cfg['head_epochs'], cfg['base_ft'],
                cfg['cache'], cfg['split'], cfg['parent'], cfg['shared_trainable'],
                cfg['joint_trainable'], meta['scaler'], cfg['precision']) != (
                42+fold, 24, 70, 10, r6.DEFAULT_FT, str(CACHE), str(SPLITS), q, list(MUTABLE[:-3]),
                list(MUTABLE[-3:]), parents[key]['scaler'], 'FP32 DET'):
            raise ValueError('R0 phase, seed, group or data identity')
        checked_exit(control_log/'fit'/CONTROL_ARM/task/f'fold{fold}'/'worker.exit')
        checked_exit(control_log/'test'/CONTROL_ARM/task/f'fold{fold}'/'worker.exit')
        h = history(base/'history.jsonl', 70)
        best = min(h, key=lambda row: row['validation']['rmse'])
        for epoch in h:
            stage = 'head' if epoch['epoch'] <= 10 else 'joint'
            if epoch['stage'] != stage or epoch['optimizer_groups'] != expect[f'{stage}_groups']:
                raise ValueError('R0 actual training groups or schedule phase')
        if (meta['epoch'], meta['validation']) != (best['epoch'], best['validation']) or sha(unit['best']) != unit['sha256']:
            raise ValueError('R0 BEST validation rule or weight SHA mismatch')
        pack = pack_read(unit['best'])
        if (pack['config'], pack['epoch'], pack['scaler'], pack['estimator']) != (cfg, meta['epoch'], meta['scaler'], 'BEST'):
            raise ValueError('R0 serialized weights identity')
        record = dict(best=unit['best'], sha256=unit['sha256'], checkpoint_config=cfg, epoch=meta['epoch'],
                      reused=True, history=str(base/'history.jsonl'), train_epochs=70,
                      val=meta['validation'], validation_prediction=str(base/'validation_best.npz'))
        if val_check(task, fold, record, meta['scaler']) != meta['validation']:
            raise ValueError('R0 validation prediction and metric mismatch')
        units[key] = record
    return units


def preflight():
    base = subprocess.check_output(['git', 'merge-base', 'HEAD', 'origin/dev'], cwd=CODE, text=True).strip()
    if base != CFG['starting_dev']:
        raise ValueError('experiment branch base mismatch')
    parents, pt = parent_inventory()
    try:
        control = verify_r0(parents)
        reason = None
    except (ValueError, FileNotFoundError, subprocess.CalledProcessError) as exc:
        control, reason = {}, str(exc)
    spec = regularization_specs()[0]
    model = MatchedBase(spec['fit'])
    checks = {}
    for stage in ('head', 'joint'):
        opt, groups = optimizer_ft(model, stage, spec['fit'])
        model.train()
        if model.fp_encoder.training or model.encoder3d.training or any(
                p.requires_grad for p in model.fp_encoder.parameters()) or any(
                group['weight_decay'] != .02 for group in opt.param_groups):
            raise ValueError('freeze mode or optimizer decay mismatch')
        checks[stage] = groups
    write(REGISTRY, dict(plan=PLAN, authorization=CFG, execution_commit=commit(), parents=parents,
        upstream_pt=pt, r0_reused=bool(control), r0_reuse_reason=reason, r0_units=control,
        optimizer_inventory=checks, trainable_prefixes=list(MUTABLE),
        source_config_sha256=sha(CODE/'configs/ua3d_base_optimization_r1.json'),
        cohort=dict(rows=5875, folds=35, missing_3d=15),
        selection='validation only before global freeze'))
    write(OUT/'preflight.json', dict(status='PASS', parents=35, r0_reused=bool(control), reason=reason,
                                    optimizer_updates=0, pt_updates=0))


def trained_units(name, *, prefix=False, folds=FOLDS, out=OUT, log=LOG, devices=(2,)):
    registered = read(out/'dispatch.json')['fit'][name]
    units = {}
    for task, fold in folds:
        spec = registered['task_specs'][task] if 'task_specs' in registered else registered['spec']
        maximum = 90 if prefix else spec['fit']['epochs']
        _, state = job('fit', name, task, fold, out=out, log=log, devices=devices)
        root = out/'fit'/name/task/f'fold{fold}'
        dest = root/'prefix90' if prefix else root
        fit = spec['fit']
        split = read(SPLITS/f'{task}.json')['folds'][fold]
        tr, val = len(split['train_indices']), len(split['validation_indices'])
        count = fit['epochs']-state['inherited_epochs']
        expected = math.ceil(tr/fit['batch'])*count
        if (state['completed_updates'], state['attempted_updates'], state['train_rows'],
                state['validation_rows'], state['epochs']) != (expected, expected, tr*count, val*count, fit['epochs']):
            raise ValueError(f'FT consumption {name}/{task}/{fold}')
        trail = history(root/'history.jsonl', maximum)
        best = min(trail, key=lambda r: r['validation']['rmse'])
        meta = read(dest/'best.json')
        pack = pack_read(dest/'best.pt')
        if any(meta[k] != best[k] for k in ('epoch','stage','validation')) or any(pack[k] != v for k,v in meta.items()):
            raise ValueError('elected checkpoint differs from earliest minimum')
        unit = dict(best=str(dest/'best.pt'), sha256=sha(dest/'best.pt'), checkpoint_config=meta['config'],
                    epoch=meta['epoch'], reused=False, history=str(root/'history.jsonl'), train_epochs=maximum,
                    val=meta['validation'], validation_prediction=str(dest/'validation_best.npz'),
                    train_at_best=read(dest/'train_at_best.json'))
        if val_check(task, fold, unit, meta['scaler']) != unit['val']:
            raise ValueError('validation metrics changed')
        units[fold_key(task,fold)] = unit
    return units


def summarize_experiment(spec, units, *, physical_train_reused=False):
    values = {m: {t:[units[fold_key(t,f)]['val'][m] for f in range(5)] for t in TASKS}
              for m in ('r2','rmse','mae')}
    tasks = {}
    for task in TASKS:
        fold_rows = []
        for fold in range(5):
            unit = units[fold_key(task,fold)]
            hist = history(unit['history'], unit['train_epochs'])
            champion = hist[unit['epoch']-1]
            part = read(SPLITS/f'{task}.json')['folds'][fold]
            rows = len(part['train_indices'])
            per_epoch = math.ceil(rows/spec['fit']['batch'])
            train = unit.get('train_at_best')
            fold_rows.append(dict(fold=fold, best_epoch=unit['epoch'], train_rows=rows,
                updates_per_epoch=per_epoch, full_trajectory_updates=per_epoch*unit['train_epochs'],
                full_trajectory_train_exposure=rows*unit['train_epochs'],
                train_loss_start=hist[0]['mean_train_loss'], train_loss_best_epoch=champion['mean_train_loss'],
                train_loss_end=hist[-1]['mean_train_loss'], validation_rmse_start=hist[0]['validation']['rmse'],
                validation_rmse_best=unit['val']['rmse'], validation_rmse_end=hist[-1]['validation']['rmse'],
                train_rmse_at_best=train['rmse'] if train else None,
                val_minus_train_rmse=unit['val']['rmse']-train['rmse'] if train else None))
        tasks[task] = fold_rows
    return dict(spec=spec, validation={m: summary(x) for m,x in values.items()}, diagnostics=tasks,
                units=units, physical_train_reused=physical_train_reused)


def paired(lhs, rhs, metric='r2'):
    values = {task:[a-b for a,b in zip(lhs['tasks'][task]['folds'],rhs['tasks'][task]['folds'],strict=True)]
              for task in TASKS}
    flat = [v for row in values.values() for v in row]
    return dict(**summary(values), macro_difference=lhs['macro']-rhs['macro'],
                improved_folds=sum(v>0 for v in flat), fold_difference_std=float(np.std(flat,ddof=1)))


def choose(arms, control):
    pairs = {k:paired(a['validation']['r2'],control['validation']['r2']) for k,a in arms.items()}
    winner = min(arms, key=lambda k:(-arms[k]['validation']['r2']['macro'],pairs[k]['fold_difference_std'],k))
    return dict(candidates=arms, selected=winner, versus_r0=pairs,
                selection='validation macro, paired-fold std tie break, then candidate id')


def freeze(final, control, confirmations):
    entries = {}
    specs = {'R0': control, 'S42': final, **confirmations}
    sources = read(CACHE/'rows.json')
    for name, result in specs.items():
        entries[name] = {}
        for task, fold in FOLDS:
            key = fold_key(task, fold)
            unit = result['units'][key].copy()
            rows = sorted(read(SPLITS/f'{task}.json')['folds'][fold]['test_indices'])
            picked = [sources[task][idx] for idx in rows]
            if sha(unit['best']) != unit['sha256']:
                raise ValueError('weight changed before shared freeze')
            unit.update(indices=rows, keys=[r['key'] for r in picked], smiles=[r['smiles'] for r in picked],
                        available=[r['available'] for r in picked])
            entries[name][key] = unit
    output = dict(plan=PLAN, execution_commit=commit(), time=time.time(), units=entries,
                  specs={name:v['spec'] for name,v in specs.items()})
    write(OUT/'frozen.json', output)
    return output


def formal_audit():
    frozen = read(OUT/'frozen.json')
    if (frozen['plan'], frozen['execution_commit']) != (PLAN, commit()) or set(frozen['units']) != {'R0','S42','S43','S44'}:
        raise ValueError('wrong formal inventory')
    registry = read(REGISTRY)
    result = {}
    for name, units in frozen['units'].items():
        if set(units) != {fold_key(*f) for f in FOLDS}:
            raise ValueError('missing frozen fold')
        per_metric = {m:{t:[] for t in TASKS} for m in ('r2','rmse','mae')}
        best_epoch = {}
        n = missing = 0
        for task in TASKS:
            seen = Counter()
            for fold in range(5):
                key = fold_key(task, fold)
                receipt, state = job('test', name, task, fold)
                unit = units[key]
                parent = registry['parents'][key]
                if (state['test_rows'],state['attempted_updates'],state['completed_updates']) != (
                        len(unit['indices']),0,0) or not frozen['time'] < receipt['start']:
                    raise ValueError('frozen TEST chronology, fold or update budget')
                if sha(parent['path']) != parent['sha256'] or sha(unit['best']) != unit['sha256']:
                    raise ValueError('formal or parent BEST content changed')
                pack = pack_read(unit['best'])
                if (pack['config'], pack['epoch'], pack['scaler']) != (
                        unit['checkpoint_config'], unit['epoch'], parent['scaler']):
                    raise ValueError('model identity in final CPU audit')
                sample_keys,y,smiles = source_rows(task, unit['indices'], DOWN, SPLITS)
                scaler = pack['scaler']
                truth = transform(transform(y, scaler).astype(np.float32), scaler, True)
                avail = np.asarray([(True, x, True) for x in unit['available']], dtype=bool)
                dest = folder('test', name, task, fold)
                with np.load(dest/'predictions.npz', allow_pickle=False) as pred:
                    if (pred['indices'].tolist(),pred['smiles'].tolist(),pred['sample_keys'].tolist(),
                            int(pred['epoch']),str(pred['best_sha256'])) != (
                            unit['indices'],smiles,sample_keys.tolist(),unit['epoch'],unit['sha256']) or (
                            not np.array_equal(pred['y_true'],truth) or not np.array_equal(pred['availability'],avail)):
                        raise ValueError('formal TEST prediction row, properties or identity mismatch')
                    values = metrics(truth, pred['y_pred'])
                if values != read(dest/'metrics.json'):
                    raise ValueError('formal predictions disagree with metrics')
                for m,v in values.items():
                    per_metric[m][task].append(v)
                best_epoch[key] = unit['epoch']
                n += len(truth)
                missing += int((~avail[:,1]).sum())
                seen.update(unit['indices'])
            if seen != Counter(range(read(SPLITS/f'{task}.json')['sample_count'])):
                raise ValueError('incomplete OOF cohort')
        if (n, missing) != (5875, 15):
            raise ValueError('incorrect final cohort')
        result[name] = dict(metrics={k:summary(v) for k,v in per_metric.items()}, best_epoch=best_epoch,
                            test_rows=n, missing_3d=missing)
    if registry['r0_reused']:
        old = read(CONTROL/'results.json')['formal'][CONTROL_ARM]['r2']['macro']
        if not abs(old-result['R0']['metrics']['r2']['macro']) <= 1e-6:
            raise ValueError('reused R0 predictions did not replay archived macro R2')
    pairs = {f'{name}-R0': {m:paired(result[name]['metrics'][m],result['R0']['metrics'][m],m)
                            for m in ('r2','rmse','mae')} for name in ('S42','S43','S44')}
    for name in ('S43','S44'):
        pairs[f'{name}-S42'] = {m:paired(result[name]['metrics'][m],result['S42']['metrics'][m],m)
                                for m in ('r2','rmse','mae')}
    seeds = result['S42'],result['S43'],result['S44']
    macros = [v['metrics']['r2']['macro'] for v in seeds]
    seed_result = dict(seeds=dict(zip((42,43,44),seeds)), macro_folds=macros, mean=float(np.mean(macros)),
                       sample_std=float(np.std(macros,ddof=1)), range=float(np.ptp(macros)),
                       per_task={t:dict(mean=float(np.mean([r['metrics']['r2']['tasks'][t]['mean'] for r in seeds])),
                           sample_std=float(np.std([r['metrics']['r2']['tasks'][t]['mean'] for r in seeds],ddof=1)))
                           for t in TASKS})
    resources = resource_totals()
    final = dict(plan=PLAN, execution_commit=frozen['execution_commit'], formal=result, seeds=seed_result,
        chosen_spec=frozen['specs']['S42'], performance_target=CFG['performance_target'],
        parent_macro=CFG['parent_macro'], historical_reference=CFG['reference_macro'],
        target_met=macros[0]>=CFG['performance_target'], all_seeds_target_met=min(macros)>=CFG['performance_target'],
        seed42_vs_parent=macros[0]-CFG['parent_macro'],
        seed42_vs_r0=pairs['S42-R0']['r2']['macro_difference'],
        resources=resources, cpu_audit='PASS', independent_review='PENDING')
    write(OUT/'paired_comparison.json', pairs)
    write(OUT/'seed_stability.json', seed_result)
    write(OUT/'results.json', final)
    render_report(final, pairs)
    write(OUT/'audit.json', dict(status='PASS', time=time.time(), fold_count=140,
        records=23500, per_arm_folds=35, per_arm_records=5875, independent_review='PENDING',
        registered_gpu=2, verified_predictions=True, verified_checkpoint_sha256=True))


def merged_gpu_hours(rows):
    total = lo = hi = 0.
    for a,b in sorted((v['start_time'],v['end_time']) for v in rows):
        if a > hi:
            total += hi-lo
            lo = a
        hi = max(hi,b)
    return (total+hi-lo)/3600


def resource_totals(out_dir=OUT):
    out = {}
    for phase in ('gap','fit','test'):
        states = [read(path) for path in sorted((out_dir/phase).glob('*/*/fold*/consumption.json'))]
        if not states:
            continue
        by_card = {card: merged_gpu_hours([v for v in states if v['physical_gpu']==card])
                   for card in sorted({v['physical_gpu'] for v in states})}
        out[phase] = dict(folds=len(states), worker_hours=sum(v['end_time']-v['start_time'] for v in states)/3600,
            gpu2_merged_hours=by_card.get(2,0.), gpu_hours=sum(by_card.values()), gpu_hours_by_device=by_card,
            peak_cuda_bytes=max(v['peak_cuda_bytes'] for v in states),
            updates=sum(v['completed_updates'] for v in states), train_row_draws=sum(v['train_rows'] for v in states),
            test_rows=sum(v['test_rows'] for v in states), train_eval_rows=sum(v['train_eval_rows'] for v in states))
    return out


def render_report(result, pairs):
    values = result['formal']
    rows = ['# UA3D-BASE-OPTIMIZATION-R1', '', '## 正式 TEST', '',
        f"根 seed 42 相对同期 R0 的 Δmacro R² 为 **{result['seed42_vs_r0']:+.3f}**。"
        f"绝对目标 0.805 {'达到' if result['target_met'] else '未达到'}。独立科学审查 PENDING。", '',
        '| 任务 | R0 | seed42 | seed43 | seed44 | 论文最佳 | seed42−论文 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for task in TASKS:
        n, model, score = SOTA[task]
        fmt = [values[key]['metrics']['r2']['tasks'][task]['mean'] for key in ('R0','S42','S43','S44')]
        rows.append(f"| {n} | {' | '.join(f'{v:.3f}' for v in fmt)} | {score:.3f} {model} | {fmt[1]-score:+.3f} |")
    rows.extend(['', '采用 paper5_outer 和 root seed + fold。论文列为逐任务最佳配置包络，作数值对照。',
                 '', '## 配对结果', '', '| 比较 | Δmacro R² | 改善折 |', '|---|---:|---:|'])
    for name,row in pairs.items():
        rows.append(f"| {name} | {row['r2']['macro_difference']:+.3f} | {row['r2']['improved_folds']}/35 |")
    rows.extend(['', f"三 seed macro R² 均值 {result['seeds']['mean']:.3f}，"
                     f"样本标准差 {result['seeds']['sample_std']:.3f}。", '', '## 验证阶段', ''])
    for file in ('regularization_analysis','batch_analysis','convergence_analysis','lr_analysis'):
        phase=read(OUT/f'{file}.json')
        rows.append(f"- {file} 选择 {phase['selected']}。[完整指标]({file}.json)")
    rows.extend(['', '## 资源和审计', '', '物理 GPU2，FT／TEST 最多四路，PT 更新为零。'])
    for phase, log in result['resources'].items():
        rows.append(f"- {phase} 共 {log['folds']} 个作业，{log['updates']} 次更新，"
                    f"工作进程累计 {log['worker_hours']:.3f} 小时，同卡区间合并后 {log['gpu2_merged_hours']:.3f} 卡小时。")
    rows.extend(['', 'CPU 审计按冻结权重摘要、每臂 35 折和 5,875 条预测复核，由 CPU 复算每折指标。',
                 '', '[冻结清单](frozen.json) · [正式指标](results.json) · [配对](paired_comparison.json) · '
                 '[跨 Seed](seed_stability.json) · [CPU 审计](audit.json)'])
    (OUT/'report.md').write_text('\n'.join(rows)+'\n')


if __name__ == '__main__':
    torch.set_num_threads(2)
    {'preflight':preflight,'audit':formal_audit}[sys.argv[1]]()
