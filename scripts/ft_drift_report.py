"""Recompute all formal fold metrics and matched effects from immutable CSVs."""
import csv
from statistics import fmean, median

from scripts import chainmap_gp as gp
from scripts.add_response_audit import variance_terms
from scripts.chainmap_common import (ROOT, OUT as OLD, SEEDS, TUNES, TASKS, FOLDS, write, read_json,
    iso, sha256, require)
from scripts.ft_drift_common import (OUT, ARMS, PROBES, PLAN, GRID, registered, sealed, charge,
    checked, success, fit_name, folder_for)
from scripts.ft_drift_audit import GRAPH, stamp
from scripts.order_response_report import contrast, summarize
from scripts.ph_stability_eval import TASK_LABELS, load_cohort, prediction_scores

PAIRS = [('F11','F00'), ('F10','F00'), ('F01','F00'), ('F11','F10'), ('F11','F01')]


def compare(arms):
    pairs = {}
    for a,b in PAIRS:
        row = contrast(arms[a],arms[b])
        for k, name in [('common','delta_E'),('V','delta_V')]:
            row[name] = arms[a]['errors'][k]-arms[b]['errors'][k]
        require(abs(row['mean']+row['delta_E']+row['delta_V'])<1e-10, 'error decomposition failed')
        pairs[a+'-'+b] = row
    inter = contrast(pairs['F11-F10'],pairs['F01-F00'])
    for key in ('gain_evidence','retention_gain_pass'):
        inter.pop(key)
    for key in ('delta_E','delta_V'):
        inter[key] = pairs['F11-F10'][key]-pairs['F01-F00'][key]
    pairs['interaction'] = inter
    return pairs


def aggregate(records):
    out = {}
    for task in ('all',*TASKS):
        diag = [d for uid,d in records.items() if task=='all' or GRID[uid][2]==task]
        require(len(diag)==(210 if task=='all' else 30), 'diagnostics missing')
        by_epoch = {}
        for e, group in zip(PROBES,zip(*diag,strict=True),strict=True):
            require(all(x['epoch']==e for x in group), 'misaligned epochs')
            count = sum(x['steps'] for x in group)
            by_epoch[str(e)] = {k:fmean(d['values'][k] for d in group) for k in group[0]['values']}
            by_epoch[str(e)].update(clip_fraction=sum(x['clips'] for x in group)/count if count else None,
                                    steps=count, observations=len(group))
        out[task] = by_epoch
    return out


def verify_predictions():
    jobs = read_json(OUT/'jobs.json')
    reg, signature = registered()
    frozen, seal = sealed(signature,jobs)
    require(charge(jobs)['test_attempts']==210 and
            {p.stem for p in (OUT/'claims').glob('*.json')}==GRID.keys(), 'incomplete TEST')
    gp.current_files(reg['code'])
    gp.current_files(reg['common'])
    require(reg['graph']==stamp(), 'graph identity')
    checked(GRAPH,reg['graph_sha'])
    cohort, source = load_cohort(ROOT)
    require(all(reg['source'][p]==v for p,v in source.items()), 'raw data changed')
    scores, diagnostics = ({a:{} for a in ARMS} for _ in range(2))
    predictions = {}
    for uid,(s,ft,t,f) in GRID.items():
        job = success(jobs,'test-'+uid)
        folder = folder_for(job)
        claim = read_json(OUT/'claims'/(uid+'.json'))
        receipt = read_json(folder/'receipt.json')
        selected = frozen['units'][uid]
        require(claim==receipt['claim'] and claim['key']==job['key'] and claim['pid']==job['pid']
                and claim['uid']==uid and claim['seal']==seal['sha256'] and claim['registration']==signature
                and claim['test_identity']==selected['test_identity'] and job['gpu']==selected['gpu']
                and job['time']>success(jobs,'seal')['end_time'] and
                job['time']<=claim['time']<=receipt['all_predicted']<=receipt['time']<=job['end_time']
                and set(receipt['arms'])==set(ARMS), 'invalid TEST claim or timing')
        for a in ARMS:
            r, item = receipt['arms'][a], selected['arms'][a]
            src = success(jobs,fit_name(uid,a))
            folder0 = folder_for(src)
            rec = read_json(checked(folder0/'receipt.json', item['receipt']))
            require(item['job']==src['key'] and r['model']==rec['weights']==item['sha'] and
                    r['rows']==len(selected['test']), 'frozen model identity')
            checked(folder0/'best.pt',r['model'])
            diagnostics[a][uid] = read_json(checked(folder0/'diagnostic.json',rec['diagnostic']))
            path = checked(folder/(a+'.csv'),r['sha'])
            scores[a][uid] = dict(**prediction_scores(path,cohort[t],f), sha256=r['sha'], epoch=item['epoch'])
            with path.open(newline='') as h:
                records = list(csv.DictReader(h))
            for i,row in zip(cohort[t]['folds'][f]['test'],records,strict=True):
                require((row['arm'],int(row['pt_seed']),int(row['ft_seed']),row['task'],int(row['fold']),
                         int(row['row']),row['normalized_smiles']) ==
                        (a,s,ft,t,f,i,cohort[t]['rows'][i]['normalized_smiles']), 'prediction identity')
            predictions[a,s,ft,t,f] = [float(x['y_pred']) for x in records]
    arms = {}
    for a in ARMS:
        require(sum(x['rows'] for x in scores[a].values())==35250 and
                sum(x['geometry_missing'] for x in scores[a].values())==90, 'formal coverage')
        stats = summarize(scores[a])
        folds = {}
        for t in TASKS:
            for f in FOLDS:
                y = [cohort[t]['rows'][i]['label'] for i in cohort[t]['folds'][f]['test']]
                x = [[predictions[a,s,ft,t,f] for ft in TUNES] for s in SEEDS]
                folds[f'{t}/{f}'] = variance_terms(x,y)
        err = {k:fmean(v[k] for v in folds.values()) for k in next(iter(folds.values()))}
        require(abs(1-stats['mean']-err['loss']) < 1e-10, 'variance identity')
        best = [v['epoch'] for v in scores[a].values()]
        arms[a] = dict(**stats, errors=err, error_folds=folds, diagnostic=aggregate(diagnostics[a]),
                       median_best=median(best), head_best=sum(e<=10 for e in best))
    old = read_json(OLD/'metrics.json')['scores']
    prior = read_json(OLD/'registration.json')['units']
    delta = {k:row['r2']-old['P/'+k]['r2'] for k,row in scores['F00'].items()}
    check = dict(delta=delta, mean=fmean(delta.values()), max_abs=max(map(abs,delta.values())),
                 exact=sum(d==0 for d in delta.values()),
                 matched_epochs=sum(r['epoch']==prior[k]['parent']['epoch'] for k,r in scores['F00'].items()))
    return arms, scores, diagnostics, check, seal, charge(jobs)


def markdown(d):
    lines = ['# ADD256 模态层微调四臂正式 TEST', '',
             '每臂 3 个 PT 根 × 2 个 FT seed × 七任务 × 五折。每格先算各任务五折均值，再等权计算 macro R²。'
             '表中六格平均采用单模型分数。预测均值仅用于误差分解。共享开发评价，独审待进行。','',
             '|臂|六格均值|SD|最小|最大|Δ BASE|性能|分数|稳定|目标|BEST 中位轮|头阶段 BEST 折|',
             '|---|---:|---:|---:|---:|---:|---|---|---|---|---:|---:|']
    for a,x in d['arms'].items():
        vals = [x[k] for k in ('mean','sample_std_across_cells','minimum_cell','maximum_cell','delta_base')]
        gates = [x[k] for k in ('performance_pass','score_pass','stability_pass','target_met')]
        lines.append('|'+a+'|'+''.join(f'{v:.3f}|' for v in vals)+''.join(f'{v}|' for v in gates)
                     +f"{x['median_best']:.1f}|{x['head_best']}|")
    lines += ['', 'F00 同期重训，F10 延后 M 解冻，F01 降低联合阶段 M 学习率，F11 同时采用两项改变。'
              '历史 BASE 只引用归档分数。分数和稳定性按全精度计算。','',
              '|配对|平均 Δ|正向格|PT42|PT142|PT242|留一任务最低|留一根最低|ΔE|ΔV|',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for label,p in d['pairs'].items():
        lines.append(f"|{label}|{p['mean']:+.3f}|{p['positive_cells']}/6|"+
            ''.join(f"{p['pt_mean_across_ft'][str(k)]:+.3f}|" for k in SEEDS)+
            f"{min(p['leave_task_out'].values()):+.3f}|{min(p['leave_pt_out'].values()):+.3f}|"
            f"{p['delta_E']:+.3f}|{p['delta_V']:+.3f}|")
    lines += ['', '交互项为 (F11−F10)−(F01−F00)。E 为共同误差，V 为总波动，两者均按折内 SST 归一。'
              f"主差同期增益证据 {d['pairs']['F11-F00']['gain_evidence']}。", '',
              '|臂|E|V|PT 分量|FT 分量|交互分量|最大 PT SD|最大 PT 极差|最大 FT 极差|最大任务极差|',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for a,x in d['arms'].items():
        vals = [x['errors'][k] for k in ('common','V','first','second','interaction')]
        vals += [x[k] for k in ('pt_sd','pt_range','ft_range')]+[max(x['task_ranges'].values())]
        lines.append('|'+a+'|'+''.join(f'{v:.3f}|' for v in vals))
    lines += ['', '## 各格单模型分数', '', '各任务列为五折均值 ± 样本 SD。','',
              '|臂|PT / FT|macro|'+'|'.join(TASK_LABELS.values())+'|', '|---|---|---:|'+'---:|'*7]
    for a,x in d['arms'].items():
        for key,cell in x['cells'].items():
            lines.append(f"|{a}|{key}|{cell['macro']:.3f}|"+''.join(
                f"{v['mean']:.3f} ± {v['std']:.3f}|" for v in cell['tasks'].values()))
    lines += ['', '## 固定训练小批诊断', '',
              '每折按样本键取前 24 条训练行。位移相对初态，更新量相对上一记录时点。三路列为可用行的平均 1−cos。'
              '裁剪率按区间全部优化步统计。BEST 和末轮可能不同，诊断没有参与选择。', '',
              '|臂|轮|N 位移|M 位移|H 位移|N 更新|M 更新|H 更新|2D|3D|FP|熵|裁剪率|',
              '|---|---:|'+'---:|'*11]
    fields = ('drift_N','drift_M','drift_H','update_N','update_M','update_H','2D','3D','FP','entropy')
    for a,x in d['arms'].items():
        for e in PROBES:
            row = x['diagnostic']['all'][str(e)]
            lines.append(f'|{a}|{e}|'+''.join(f'{row[k]:.3f}|' for k in fields)
                         + (f"{row['clip_fraction']:.3f}|" if e else '—|'))
    r = d['reproduction']
    lines += ['', '## 历史重训核查和论文数值对照', '',
              f"同期 F00 对历史 P 的 210 个折中有 {r['exact']} 个 R² 全精度相等，"
              f"{r['matched_epochs']} 个 BEST 轮次相同，平均差 {r['mean']:+.3f}，最大绝对差 {r['max_abs']:.3f}。"
              '历史 P 未重测，数值差可能来自设备或优化器浮点计算。','',
              '论文取 SOTA_RESULT.md 七项最佳配置包络。项目采用 paper5_outer，PT 42/142/242 与 FT 42/43 全交叉。'
              '论文和项目的样本、划分及 seed 口径未证实等价，仅列数值比较。', '',
              '|任务|F11|F11−F00|论文最佳模型|论文均值 ± SD|F11−论文|',
              '|---|---:|---:|---|---:|---:|']
    for t in TASKS:
        v = d['arms']['F11']['paper']['tasks'][t]
        lines.append(f"|{TASK_LABELS[t]}|{v['project_mean']:.3f}|{d['pairs']['F11-F00']['by_task'][t]:+.3f}|"
                     f"{v['paper_model']}|{v['paper_mean']:.3f} ± {v['paper_std']:.3f}|"
                     f"{v['project_minus_paper']:+.3f}|")
    envelope = d['arms']['F11']['paper']['paper_macro_best_value_envelope']
    lines += ['', f"论文七项包络均值 {envelope:.3f}，F11 相对包络 {d['arms']['F11']['mean']-envelope:+.3f}。"
              '逐折指标、配对、全精度漂移和冻结凭证见同目录 JSON。']
    return '\n'.join(lines)+'\n'


def report():
    arms, scores, diagnostics, check, seal, budget = verify_predictions()
    d = dict(plan=PLAN, utc=iso(), seal=seal, budget=budget, arms=arms, pairs=compare(arms),
             formal_test='COMPLETE', folds=840, rows=141000, validation='COMPLETE',
             reproduction=check, independent_review='PENDING', paper_sha=sha256(ROOT/'SOTA_RESULT.md'),
             performance_pass=arms['F11']['performance_pass'], target_met=arms['F11']['target_met'])
    write(OUT/'metrics.json', scores)
    write(OUT/'diagnostics.json', diagnostics)
    with (OUT/'report.md').open('x') as h:
        h.write(markdown(d))
    write(OUT/'summary.json', d)
    write(OUT/'verified.json', dict(utc=iso(), files={k:sha256(OUT/k) for k in
          ('metrics.json','diagnostics.json','summary.json','report.md','frozen.json','registration.json')}))
    print('Formal verification',d['folds'],d['rows'],d['performance_pass'],d['target_met'])
