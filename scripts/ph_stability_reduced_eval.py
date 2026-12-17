"""Formal TEST analysis for the registered reduced PH-STABILITY matrix."""

import math
from statistics import fmean, stdev

from scripts.ph_stability_eval import (
    FOLDS,
    FT_ROOTS,
    HISTORICAL_BASE,
    PERFORMANCE_GAIN,
    PRIMARY,
    PT_SEEDS,
    RETENTION_GAIN,
    TASK_LABELS,
    TASKS,
    cell_summary,
    load_cohort,
    paper_comparison,
    stability,
)


FULL_SEEDS = tuple((pt, ft) for pt in PT_SEEDS for ft in FT_ROOTS)
FT42_SEEDS = tuple((pt, 42) for pt in PT_SEEDS)
CELLS = {
    'A05': FT42_SEEDS,
    'A03': FULL_SEEDS,
    'C03': FT42_SEEDS,
    'D03': ((42, 42),),
    'E03': FULL_SEEDS,
    'E05': FT42_SEEDS,
}
PAIRS = (('E03', 'D03'), ('E03', 'C03'), ('E03', 'A03'), ('E03', 'A05'),
         ('D03', 'C03'), ('A03', 'A05'), ('E03', 'E05'))


def _registered_folds(fold_scores, root):
    expected = {(arm, pt, ft, task, fold) for arm, seeds in CELLS.items()
                for pt, ft in seeds for task in TASKS for fold in FOLDS}
    actual = set(fold_scores)
    if any(type(key) is not tuple or len(key) != 5 or
           tuple(type(part) for part in key) != (str, int, int, str, int) for key in actual):
        raise ValueError('reduced formal fold identity mismatch: invalid key types')
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(map(repr, actual - expected))
        raise ValueError(f'reduced formal fold identity mismatch: missing={len(missing)} {missing[:3]}, '
                         f'extra={len(extra)} {extra[:3]}')
    cohort, _ = load_cohort(root)
    for task, task_cohort in cohort.items():
        for fold in FOLDS:
            rows = task_cohort['folds'][fold]['test']
            coverage = (len(rows), sum(task_cohort['rows'][row]['geometry_status'] != 'PASS' for row in rows))
            for arm, seeds in CELLS.items():
                for pt, ft in seeds:
                    key = (arm, pt, ft, task, fold)
                    score = fold_scores[key]
                    observed = score.get('rows'), score.get('geometry_missing')
                    if observed != coverage or any(type(count) is not int for count in observed):
                        raise ValueError(f'{key}: formal TEST row or missing-geometry coverage mismatch')
                    if not all(math.isfinite(score.get(name, math.nan)) for name in ('r2', 'rmse', 'mae')):
                        raise ValueError(f'{key}: nonfinite formal TEST metric')


def _seed_summary(cells):
    """Summarize only the seed pairs in this arm or contrast."""
    by_pt = {str(pt): fmean(cell['macro'] for (p, _), cell in cells.items() if p == pt)
             for pt in PT_SEEDS if any(p == pt for p, _ in cells)}
    by_ft = {str(ft): fmean(cell['macro'] for (_, f), cell in cells.items() if f == ft)
             for ft in FT_ROOTS if any(f == ft for _, f in cells)}
    differences = {str(pt): abs(cells[pt, 42]['macro'] - cells[pt, 43]['macro'])
                   for pt in PT_SEEDS if (pt, 42) in cells and (pt, 43) in cells}
    pt_scores = list(by_pt.values())
    cell_scores = [cell['macro'] for cell in cells.values()]
    return {
        'cells': {f'{pt}/{ft}': cell for (pt, ft), cell in cells.items()},
        'cell_count': len(cells),
        'pt_count': len(by_pt),
        'mean': fmean(cell_scores),
        'pt_mean_across_ft': by_pt,
        'mean_by_ft_root': by_ft,
        'same_pt_ft_macro_absolute_difference': differences,
        'minimum_pt_mean': min(pt_scores),
        'maximum_pt_mean': max(pt_scores),
        'range_across_pt': max(pt_scores) - min(pt_scores),
        'sample_std_across_pt': stdev(pt_scores) if len(pt_scores) > 1 else None,
        'minimum_cell': min(cell_scores),
        'maximum_cell': max(cell_scores),
        'sample_std_across_cells': stdev(cell_scores) if len(cell_scores) > 1 else None,
    }


def _paired_cells(left, right):
    result = {}
    for seed in left.keys() & right.keys():
        metrics = {}
        for task in TASKS:
            metrics[task] = [
                {name: a[name] - b[name] for name in ('r2', 'rmse', 'mae')}
                for a, b in zip(left[seed]['original_unit_metrics'][task],
                                right[seed]['original_unit_metrics'][task], strict=True)
            ]
        result[seed] = _cell(metrics)
    return dict(sorted(result.items()))


def _cell(metrics):
    cell = cell_summary({task: [score['r2'] for score in scores] for task, scores in metrics.items()})
    cell['original_unit_metrics'] = metrics
    return cell


def _paired_summary(cells):
    result = _seed_summary(cells)
    result['positive_cells'] = sum(cell['macro'] > 0 for cell in cells.values())
    result['positive_pt_means'] = sum(value > 0 for value in result['pt_mean_across_ft'].values())
    return result


def analyze(fold_scores, root):
    _registered_folds(fold_scores, root)
    formal_cells = {
        arm: {(pt, ft): _cell({task: [fold_scores[arm, pt, ft, task, fold] for fold in FOLDS] for task in TASKS})
              for pt, ft in seeds}
        for arm, seeds in CELLS.items()
    }
    formal = {arm: _seed_summary(cells) for arm, cells in formal_cells.items()}
    paired = {f'{left}-{right}': _paired_cells(formal_cells[left], formal_cells[right]) for left, right in PAIRS}
    matched = {name: _paired_summary(cells) for name, cells in paired.items()}
    for item in matched.values():
        item['retention_gain_pass'] = item['mean'] > RETENTION_GAIN
    interaction = _paired_summary(_paired_cells(paired['E03-E05'], paired['A03-A05']))
    primary = formal[PRIMARY]
    delta = primary['mean'] - HISTORICAL_BASE
    passed = delta >= PERFORMANCE_GAIN
    return {
        'formal_status': 'COMPLETE',
        'primary': PRIMARY,
        'formal': formal,
        'matched': matched,
        'dropout_interaction': {'contrast': '(E03-E05)-(A03-A05)', **interaction},
        'confirmation': {
            'pt_seeds': list(PT_SEEDS),
            'ft_roots': list(FT_ROOTS),
            'expected_cells': len(FULL_SEEDS),
            'primary_cells_at_or_above_historical_base': sum(
                cell['macro'] >= HISTORICAL_BASE for cell in primary['cells'].values()),
        },
        'stability': {f'{PRIMARY}-A03': stability(primary, formal['A03'])},
        'historical_reference': {'macro': HISTORICAL_BASE, 'primary_minus_reference': delta,
                                 'gain_threshold': PERFORMANCE_GAIN},
        'performance_pass': passed,
        'target_met': passed,
        'paper_comparison': paper_comparison(root, primary),
        'independent_review': 'PENDING',
    }


def _number(value):
    return '—' if value is None else f'{value:.3f}'


def render_report(results):
    title = '# UA3D-PH-STABILITY-20261210 / r2 · 精简矩阵'
    if results['formal_status'] != 'COMPLETE':
        return f'{title}\n\n正式 TEST 未完成/不可比较。\n'
    rows = [title, '', '七任务 paper5_outer 正式 TEST 按登记组合统计，每任务先取五折均值，七任务等权汇总。'
            '各组合都是单模型结果，FT 实际 seed 为根 seed 加折号。', '',
            '|臂|登记组合数|均值|PT42|PT142|PT242|跨 PT SD|跨 PT 极差|最低 PT 均值|最低组合|',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm, summary in results['formal'].items():
        pt = '|'.join(_number(summary['pt_mean_across_ft'].get(str(seed))) for seed in PT_SEEDS)
        rows.append(f"|{arm}|{summary['cell_count']}|{summary['mean']:.3f}|{pt}|"
                    f"{_number(summary['sample_std_across_pt'])}|{summary['range_across_pt']:.3f}|"
                    f"{summary['minimum_pt_mean']:.3f}|{summary['minimum_cell']:.3f}|")
    rows.extend(['', '|PT / FT 根 seed|A05|A03|C03|D03|E03|E05|', '|---|---:|---:|---:|---:|---:|---:|'])
    for pt, ft in FULL_SEEDS:
        key = f'{pt}/{ft}'
        macros = [_number(results['formal'][arm]['cells'].get(key, {}).get('macro')) for arm in CELLS]
        rows.append(f"|{key}|{'|'.join(macros)}|")
    rows.extend(['', '|PT 根 seed|A03 同 PT 两 FT 的绝对差|E03 同 PT 两 FT 的绝对差|', '|---|---:|---:|'])
    for pt in PT_SEEDS:
        deltas = [results['formal'][arm]['same_pt_ft_macro_absolute_difference'][str(pt)] for arm in ('A03', 'E03')]
        rows.append(f'|{pt}|{deltas[0]:.3f}|{deltas[1]:.3f}|')
    rows.extend(['', '|同期配对|平均 Δmacro R²|PT42 Δ|PT142 Δ|PT242 Δ|正向组合|正向 PT 均值|',
                 '|---|---:|---:|---:|---:|---:|---:|'])
    interaction = results['dropout_interaction']
    for pair, summary in (*results['matched'].items(), (interaction['contrast'], interaction)):
        by_pt = summary['pt_mean_across_ft']
        pt = '|'.join(f'{by_pt[str(seed)]:+.3f}' if str(seed) in by_pt else '—' for seed in PT_SEEDS)
        rows.append(f"|{pair}|{summary['mean']:+.3f}|{pt}|{summary['positive_cells']}/{summary['cell_count']}|"
                    f"{summary['positive_pt_means']}/{summary['pt_count']}|")
    rows.extend(['', 'E03−A03 使用完整六格估计稳定性。A05、C03、E05 的配对固定 FT42。'
                 'E03−D03 和 D03−C03 使用 PT42／FT42 单一组合。C、D、E 的辅助总权重同为 0.10，'
                 '改变目标组合也会重分配各组权重。A 与 E 的整套比较同时改变编码架构、容量、PT 目标及推理输入。'
                 '普通几何独立效应需要化学掩码对照 B03。', '',
                 '|任务|E03 R²|E03−A03 ΔR²|E03 RMSE|E03 MAE|论文最佳 R² ± SD|论文模型|项目 − 论文|',
                 '|---|---:|---:|---:|---:|---:|---|---:|'])
    e_cells = results['formal']['E03']['cells'].values()
    pair_cells = results['matched']['E03-A03']['cells'].values()
    for task in TASKS:
        paper = results['paper_comparison']['tasks'][task]
        delta = fmean(cell['tasks'][task]['mean'] for cell in pair_cells)
        rmse, mae = (fmean(fmean(unit[name] for unit in cell['original_unit_metrics'][task]) for cell in e_cells)
                     for name in ('rmse', 'mae'))
        rows.append(f"|{TASK_LABELS[task]}|{paper['project_mean']:.3f}|{delta:+.3f}|{rmse:.3f}|{mae:.3f}|"
                    f"{paper['paper_mean']:.3f} ± {paper['paper_std']:.3f}|{paper['paper_model']}|"
                    f"{paper['project_minus_paper']:+.3f}|")
    reference = results['historical_reference']
    check = results['stability']['E03-A03']
    envelope = results['paper_comparison']['paper_macro_best_value_envelope']
    rows.extend(['', f'论文七任务最佳配置包络 macro R² 为 {envelope:.3f}。'
                 '论文各列为逐任务最佳配置及其原表标准差，项目列为六组五折均值。'
                 '数据、split 与 seed 统计协议存在差异，仅作数值对照。[论文数据表](../../../SOTA_RESULT.md)', '',
                 f"E03 相对历史 BASE 的差值为 {reference['primary_minus_reference']:+.3f}，"
                 f"performance_pass={results['performance_pass']}，target_met={results['target_met']}。",
                 f"E03−A03 稳定性判定为 {check['passes']}，主均值不降={check['mean_not_lower']}，"
                 f"最低 PT 均值提高={check['minimum_pt_mean_higher']}，跨 PT 样本 SD 降低={check['across_pt_sample_std_lower']}。",
                 '', f"独立审查 {results['independent_review']}。本轮属于共享开发 TEST。"
                 '完整精度、确认组合和逐折配对见 [正式结果](results.json)。', ''])
    return '\n'.join(rows)
