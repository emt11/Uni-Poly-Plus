"""P1: paired analysis of six scores, with prediction averages only for error decomposition."""
import csv
from statistics import fmean, stdev

from scripts import order_response as run
from scripts.add_response_audit import variance_terms
from scripts.chainmap_common import ROOT, SEEDS, TUNES, TASKS, FOLDS, read_json, require, write, iso, sha256
from scripts.ph_stability_eval import (HISTORICAL_BASE, TASK_LABELS, cell_summary, load_cohort,
    paired_summary, paper_comparison, prediction_scores, seed_summary)


def spread(x):
    return max(x) - min(x)


def summarize(scores):
    require(scores.keys() == run.GRID.keys(), 'missing fold')
    cells = {}
    for s in SEEDS:
        for ft in TUNES:
            row = cell_summary({t: [scores[f'{s}-{ft}-{t}-{f}']['r2'] for f in FOLDS] for t in TASKS})
            row['performance_pass'] = row['macro'] - HISTORICAL_BASE >= .010
            cells[f'{s}/{ft}'] = row
    data = seed_summary(cells)
    across = [[cells[f'{s}/{ft}']['macro'] for s in SEEDS] for ft in TUNES]
    ranges = {k: spread([r['tasks'][k]['mean'] for r in cells.values()]) for k in TASKS}
    by_ft = {str(ft):dict(pt_sd=stdev(x),pt_range=spread(x)) for ft,x in zip(TUNES,across,strict=True)}
    pt_sd = max(map(stdev, across))
    pt_range = max(map(spread, across))
    ft_range = max(data['same_pt_ft_macro_absolute_difference'].values())
    stable = pt_sd <= .003 and pt_range <= .005 and ft_range <= .005 and max(ranges.values()) <= .020
    score = data['mean'] >= .815 and data['minimum_cell'] > .810
    delta = data['mean'] - HISTORICAL_BASE
    return dict(**data, by_ft=by_ft, pt_sd=pt_sd, pt_range=pt_range, ft_range=ft_range, task_ranges=ranges,
                stability_pass=stable, score_pass=score, performance_pass=delta >= .010, delta_base=delta,
                target_met=stable and score and delta >= .010, paper=paper_comparison(ROOT, data))


def contrast(a, b):
    d = paired_summary(a, b)
    changes = {k: fmean(v['tasks'][k]['mean'] for v in d['cells'].values()) for k in TASKS}
    roots = d['pt_mean_across_ft']
    d.update(by_task=changes,
             leave_task_out={k:fmean(v for t,v in changes.items() if t != k) for k in TASKS},
             leave_pt_out={k:fmean(v for t,v in roots.items() if t != k) for k in roots},
             gain_evidence=d['retention_gain_pass'] and d['positive_cells'] >= 5 and min(roots.values()) > 0)
    return d


def compare(arms):
    sorted_sep, sorted_cross, true_sep, true_cross = [arms[k] for k in run.ARMS]
    primary = contrast(true_cross, true_sep)
    control = contrast(sorted_cross, sorted_sep)
    order = contrast(true_cross, sorted_cross)
    interaction = contrast(primary, control)
    for k in ('gain_evidence','retention_gain_pass'):
        interaction.pop(k)
    de = true_cross['errors']['common'] - true_sep['errors']['common']
    dv = true_cross['errors']['V'] - true_sep['errors']['V']
    require(abs(de + dv + primary['mean']) < 1e-10, 'error decomposition')
    specific = primary['gain_evidence'] and de < 0 and all(
        x['mean'] > 0 and x['positive_cells'] >= 5 for x in (order, interaction))
    return dict(primary=primary, sorted=control, order=order, interaction=interaction,
                delta_E=de, delta_V=dv, supports_order_interaction=specific)


def markdown(data):
    lines = ['# 周期顺序与有限场响应 · P1 正式 TEST', '',
             '七任务 paper5_outer 共享开发评价，3 个 PT 根与 2 个 FT seed 全交叉。每格先平均五折，再等权平均七任务。'
             '各格平均单模型分数。预测均值只用于误差分解，独审待完成。', '',
             '|臂|六格 macro|最低|最高|SD|Δ BASE|E|V|性能|分数|稳定|目标|',
             '|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|']
    for name, a in data['arms'].items():
        vals = [a[k] for k in ('mean','minimum_cell','maximum_cell','sample_std_across_cells','delta_base')]
        vals.extend([a['errors']['common'], a['errors']['V']])
        gates = [a[k] for k in ('performance_pass', 'score_pass', 'stability_pass', 'target_met')]
        lines.append('|'+name+'|'+''.join(f'{v:.3f}|' for v in vals)+''.join(f'{g}|' for g in gates))
    lines += ['', '|配对|平均 Δ|正向格数|去掉一任务后最低 Δ|去掉一根后最低 Δ|',
              '|---|---:|---:|---:|---:|']
    pairs = data['pairs']
    for key, label in [('primary','真实交互减真实分离'),('sorted','排序交互减排序分离'),
                       ('order','真实交互减排序交互'),('interaction','两差之差')]:
        p = pairs[key]
        lines.append(f"|{label}|{p['mean']:+.3f}|{p['positive_cells']}/6|"
                     f"{min(p['leave_task_out'].values()):+.3f}|{min(p['leave_pt_out'].values()):+.3f}|")
    lines += ['', f"主差证据 {pairs['primary']['gain_evidence']}，顺序机制证据 {pairs['supports_order_interaction']}。"
              f"主候选减同组件历史 D 为 {data['delta_D']:+.3f}，历史差包含先验与核数量变化。", '',
              '|臂|PT / FT|macro|'+'|'.join(TASK_LABELS.values())+'|', '|---|---|---:|'+'---:|'*7]
    for name, a in data['arms'].items():
        for key, v in a['cells'].items():
            lines.append(f"|{name}|{key}|{v['macro']:.3f}|"+''.join(
                f"{x['mean']:.3f} ± {x['std']:.3f}|" for x in v['tasks'].values()))
    lines += ['', '各任务列为五折均值 ± 样本 SD。论文最佳配置包络仅作数值对照，'
              '论文和本项目的样本、划分与训练 seed 未证实相同。', '',
              '|任务|TRUE_CROSS|论文模型|论文均值 ± SD|差值|','|---|---:|---|---:|---:|']
    for t,r in data['arms']['TRUE_CROSS']['paper']['tasks'].items():
        lines.append(f"|{TASK_LABELS[t]}|{r['project_mean']:.3f}|{r['paper_model']}|"
                     f"{r['paper_mean']:.3f} ± {r['paper_std']:.3f}|{r['project_minus_paper']:+.3f}|")
    return '\n'.join(lines)+'\n'


def recompute():
    reg, sha = run.registered()
    frozen, seal = run.frozen_registry(reg, sha)
    cohort, source = load_cohort(ROOT)
    require(all(reg['source'][p] == v for p,v in source.items()), 'source drift')
    scores = {k:{} for k in run.ARMS}
    predictions = {}
    for uid,(s,ft,t,f) in run.GRID.items():
        info = reg['units'][uid]
        rec = run.audit_unit('test', uid, info, sha, seal)
        for a in run.ARMS:
            r = rec['arms'][a]
            require(r['model'] == frozen['units'][uid]['sha'][a], 'wrong weights')
            run.checked(run.OUT/'solve'/uid/a/'best.pt', r['model'])
            path = run.checked(run.OUT/'test'/uid/a/'predictions.csv', r['sha'])
            scores[a][uid] = dict(**prediction_scores(path, cohort[t], f), sha256=r['sha'])
            with path.open(newline='') as h:
                records = list(csv.DictReader(h))
            for idx,row in zip(cohort[t]['folds'][f]['test'], records, strict=True):
                require((row['arm'],int(row['pt_seed']),int(row['ft_seed']),row['task'],int(row['fold']),
                         int(row['row']),row['normalized_smiles']) ==
                        (a,s,ft,t,f,idx,cohort[t]['rows'][idx]['normalized_smiles']), 'TEST row identity')
            predictions[a,s,ft,t,f] = [float(x['y_pred']) for x in records]
    arms = {}
    for a in run.ARMS:
        require(sum(x['rows'] for x in scores[a].values()) == 35250 and
                sum(x['geometry_missing'] for x in scores[a].values()) == 90, 'formal coverage')
        stats = summarize(scores[a])
        folds = {}
        for t in TASKS:
            for f in FOLDS:
                y = [cohort[t]['rows'][i]['label'] for i in cohort[t]['folds'][f]['test']]
                x = [[predictions[a,s,ft,t,f] for ft in TUNES] for s in SEEDS]
                folds[f'{t}/{f}'] = variance_terms(x, y)
        err = {k:fmean(v[k] for v in folds.values()) for k in next(iter(folds.values()))}
        require(abs(1-stats['mean']-err['loss']) < 1e-10, 'variance identity')
        arms[a] = dict(**stats, errors=err, error_folds=folds)
    d = read_json(run.checked(run.SOURCE/'summary.json', reg['parent_report']))['arms']['D']
    main = arms['TRUE_CROSS']
    historical = {f'{s}/{ft}':main['cells'][f'{s}/{ft}']['macro']-d['cells'][f'{s}-{ft}']['macro']
                  for s in SEEDS for ft in TUNES}
    require(abs(fmean(historical.values())-(main['mean']-d['macro'])) < 1e-10, 'historical cells')
    data = dict(plan=run.PLAN, delta_D_cells=historical, utc=iso(), seal=seal, arms=arms, pairs=compare(arms),
                delta_D=main['mean']-d['macro'], formal_test='COMPLETE', folds=840, rows=141000,
                performance_pass=main['performance_pass'], target_met=main['target_met'],
                independent_review='PENDING', paper_sha=sha256(ROOT/'SOTA_RESULT.md'))
    write(run.OUT/'metrics.json', scores)
    with (run.OUT/'report.md').open('x') as h:
        h.write(markdown(data))
    write(run.OUT/'summary.json', data)
