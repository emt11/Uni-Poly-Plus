"""Offline recomputation. Prediction files are the only source of new scores."""
import csv
from statistics import fmean

from scripts import contactph_model as model
from scripts.add_response_audit import variance_terms
from scripts.contactph_common import (ARMS,FOLDS,FOLDS_TOTAL,GRID,OUT,PAIRS,PLAN,ROOT,ROWS_TOTAL,SEEDS,
    SOURCE,TASKS,TUNES,checked,iso,read_json,require,sha256,worker_guard,write)
from scripts.order_response_report import contrast, summarize as reference_statistics
from scripts.ph_stability_eval import TASK_LABELS, load_cohort, prediction_scores


def summarize(scores):
    data = reference_statistics(scores)
    # The old protocol had a compound 0.815 gate. Only use its shared statistics.
    del data['score_pass']
    data['target_met'] = data['mean']>.810
    data['over'] = sum(c['macro']>.810 for c in data['cells'].values())
    return data


def comparisons(arms):
    result = {}
    for name in PAIRS:
        a,b = (arms[k] for k in name.split('-'))
        diff = contrast(a,b)
        de = a['errors']['common']-b['errors']['common']
        dv = a['errors']['V']-b['errors']['V']
        require(abs(diff['mean']+de+dv)<1.e-10,'error decomposition '+name)
        result[name] = dict(**diff,delta_E=de,delta_V=dv)
    return result


def mark(flag):
    return '是' if flag else '否'


def markdown(data,features):
    arms,pairs = data['arms'],data['pairs']
    m,p = arms['J'],pairs['J-C']
    lines = ['# CONTACTPH · 七任务正式 TEST','',
        f"主候选 J 的六格单模型平均 macro R² 为 **{m['mean']:.3f}**，{m['over']}/6 格严格超过 0.810。"
        f"相对 C 的增量为 {p['mean']*1000:+.3f} 千分点，{p['positive_cells']}/6 格为正。"
        f"相对同期 B 为 {pairs['J-B']['mean']*1000:+.3f} 千分点，相对历史 D 为 {data['delta_D']*1000:+.3f} 千分点。",
        '',f"绝对目标通过 {mark(m['target_met'])}，指定 BASE 性能通过 {mark(m['performance_pass'])}，"
        f"稳定性通过 {mark(m['stability_pass'])}，主增益证据通过 {mark(p['gain_evidence'])}。"
        '判定均按未舍入数值。终态以 status.json 和独立核对回执为准，执行者以外的正式验收单列。','',
        '共 210 个拟合作业和 210 个正式评价作业。每一折只在封存后评价一次，12 个配方合计 2,520 折、'
        '423,000 行，其中 1,080 行次缺原三维输入。六格按 3 个 PT 根与 2 个 FT 种子交叉，'
        '每格内先求每任务五折均值，七项等权。预测均值仅用于误差分解。','',
        '|配方|42/42|42/43|142/42|142/43|242/42|242/43|均值|格间 SD|Δ BASE|过线格|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,a in arms.items():
        cells = ''.join(f"|{v['macro']:.3f}" for v in a['cells'].values())
        lines.append(f"|{name}{cells}|{a['mean']:.3f}|{a['sample_std_across_cells']:.3f}|"
                     f"{a['delta_base']:+.3f}|{a['over']}/6|")
    lines += ['', '## 每项配对的变化','',
       'B 为 D 的十五核加化学和电子交互。C 用错排取向和共享边像。S 仅恢复取向，H 仅恢复交秩，J 两者均恢复。'
       'L3、L5、L7 仅替换 J 的取样长度，AREA、NORM 为面积和面积加法向。SAME、CROSS 仅换一类尺度的交秩。'
       '改变通道数也会改变组内等权分配。不同机制的增益不能直接相加。','',
       '下表所有变化量按千分点显示。ΔE 为共同误差变化，ΔV 为种子波动变化，二者之和等于 −ΔR²。','',
       '|配对|ΔR²|正向格|PT42|PT142|PT242|去掉 Xc|去一任务最小|去一根最小|ΔE|ΔV|',
       '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for key,d in pairs.items():
        vals = [*d['pt_mean_across_ft'].values(),d['leave_task_out']['xc'],
                min(d['leave_task_out'].values()),min(d['leave_pt_out'].values()),d['delta_E'],d['delta_V']]
        lines.append(f"|{key}|{1000*d['mean']:+.3f}|{d['positive_cells']}/6|"+
                     ''.join(f'{1000*x:+.3f}|' for x in vals))
    lines += ['', '|配对|'+ '|'.join(TASK_LABELS.values())+'|','|---|'+'---:|'*7]
    for key,d in pairs.items():
        lines.append('|'+key+'|'+''.join(f"{1000*d['by_task'][t]:+.3f}|" for t in TASKS))
    lines += ['', '## 链长和跨构象诊断','',
              f"3,646 次七聚体构建中，{features['counts']['available']:,} 个具有可用表面，"
              f"{features['counts']['charged']:,} 个具有可用电荷。MMFF94 状态 0 共 "
              f"{features['mmff'].get('0',0):,} 个，状态 1 共 {features['mmff'].get('1',0):,} 个。"
              '同一几何的重原子嵌套片段沿相同姿势比较。非中央指中央单元以外的任意单元。'
              '未收敛构象保留标志，几何探测不表示热平衡、真实结晶或结合能。','',
              '|长度|姿势|中央先碰|非中央先碰|仅非中央|中央有效|未命中|较长片段提前首碰|面积均值|法向均值|',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for key,r in features['lengths'].items():
        lines.append(f"|{key}|{r['first_hit']+r['no_contact']}|{r['central_first']}|{r['endpoint_first']}|"
                     f"{r['endpoint_only']}|{r['effective']}|{r['no_contact']}|{r.get('earlier_hits_vs_shorter','—')}|"
                     f"{r['area_mean']*1000:.3f}‰|{r['normal_mean']*1000:.3f}‰|")
    lines += ['','|长度|有效姿势数平均绝对变化|面积平均绝对变化|法向平均绝对变化|电荷符号差平均绝对变化|',
              '|---|---:|---:|---:|---:|']
    for name,x in features['changes'].items():
        lines.append(f"|{name}|{x['effective']['mean_abs']:.3f}|"+
                     ''.join(f"{1000*x[k]['mean_abs']:.3f}‰|" for k in ('area_mean','normal_mean','charge_mean')))
    lines += ['','两段变化均按相同结构配对。即使第二段变小，有限长度和单构象仍不能证明渐近收敛。','',
              '|PH 范围|比较数|两侧初始非空|同时消失|交秩超过共享像|多出维数|',
              '|---|---:|---:|---:|---:|---:|']
    for scope,title in (('full','全体'),('ph','中央六类合计')):
        for k,word in (('same','同尺度'),('cross','跨尺度')):
            r = features[scope][k]
            lines.append(f"|{title} {word}|{r['comparisons']}|{r['source_both_nonzero']}|"
                         f"{r['both_fully_dead']}|{r['beyond_shared']}|{r['extra_dimensions']}|")
    lines += ['', '比较单位为构象对和尺度对，中央分组还乘以六个元素对组。各子空间可能相交，维数之和不等同于独立环总数。'
              '该量衡量同调像的交维数，未对环作一一指认。','', '## 与论文的数值对照','',
              '|任务|J|论文最佳均值 ± SD|模型|J−论文|','|---|---:|---:|---|---:|']
    for t in TASKS:
        r = m['paper']['tasks'][t]
        lines.append(f"|{TASK_LABELS[t]}|{r['project_mean']:.3f}|{r['paper_mean']:.3f} ± {r['paper_std']:.3f}|"
                     f"{r['paper_model']}|{r['project_minus_paper']:+.3f}|")
    lines += ['',f"论文七项最佳配置的包络为 {m['paper']['paper_macro_best_value_envelope']:.3f}。"
              '项目按 paper5_outer 原始 5,875 行，共 15 条缺 3D。'
              '[论文表 S1](https://arxiv.org/pdf/2605.26833#page=35) 的 Egc 和 Xc 为 4,124、430 行，项目为 3,380、432 行。'
              '[下游代码](https://github.com/yasharthy/Periodic-TDL/blob/f3ba6dff6f0d065accdd235dfba160324714f30b/code/5_downstream.py)'
              ' 默认训练 seed 17，折内划分 random_state 42。论文实际种子和最终折成员未证实等价。'
              '本项目父模型和残差回归器使用相同折内训练行，残差可能偏小。七任务属于共享开发评价。','',
              '## 每格五折均值 ± 样本标准差','',
              '|臂|PT/FT|macro|'+ '|'.join(TASK_LABELS.values())+'|','|---|---|---:|'+'---:|'*7]
    for a,v in arms.items():
        for key,cell in v['cells'].items():
            lines.append(f"|{a}|{key}|{cell['macro']:.3f}|"+''.join(
                f"{x['mean']:.3f} ± {x['std']:.3f}|" for x in cell['tasks'].values()))
    return '\n'.join(lines)+'\n'


def recompute():
    reg,sha = model.registered()
    features,fea = model.inventory()
    frozen,seal = model.frozen_registry(reg,sha,fea)
    cohort,source = load_cohort(ROOT)
    require(all(reg['source'][p]==v for p,v in source.items()),'source drift')
    scores,predictions = {a:{} for a in ARMS},{}
    for uid,(s,ft,t,f) in GRID.items():
        info = reg['units'][uid]
        rec = model.audit_unit('test',uid,info,sha,fea,seal)
        entry = frozen['units'][uid]
        checked(OUT/'solve'/uid/'centers.pt',entry['centers'])
        for a in ARMS:
            receipt = rec['arms'][a]
            require(receipt['model']==entry['sha'][a], 'unfrozen weights')
            checked(OUT/'solve'/uid/a/'best.pt',receipt['model'])
            path = checked(OUT/'test'/uid/a/'predictions.csv',receipt['sha'])
            scores[a][uid] = dict(**prediction_scores(path,cohort[t],f),sha256=receipt['sha'])
            with path.open(newline='') as h:
                records = list(csv.DictReader(h))
            for i,r in zip(cohort[t]['folds'][f]['test'],records,strict=True):
                require((r['arm'],int(r['pt_seed']),int(r['ft_seed']),r['task'],int(r['fold']),int(r['row']),
                         r['normalized_smiles'])==(a,s,ft,t,f,i,cohort[t]['rows'][i]['normalized_smiles']),
                        'formal identity')
            predictions[a,s,ft,t,f] = [float(r['y_pred']) for r in records]
    arms = {}
    for a in ARMS:
        require(sum(x['rows'] for x in scores[a].values())==35250 and
                sum(x['geometry_missing'] for x in scores[a].values())==90, 'coverage '+a)
        folds = {}
        for task in TASKS:
            for f in FOLDS:
                truth = [cohort[task]['rows'][i]['label'] for i in cohort[task]['folds'][f]['test']]
                x = [[predictions[a,s,ft,task,f] for ft in TUNES] for s in SEEDS]
                folds[f'{task}/{f}'] = variance_terms(x,truth)
        err = {k:fmean(v[k] for v in folds.values()) for k in next(iter(folds.values()))}
        arms[a] = dict(**summarize(scores[a]),errors=err,error_folds=folds)
        require(abs(1-arms[a]['mean']-err['loss'])<1.e-10, 'SST identity')
    main = arms['J']
    historical = read_json(checked(SOURCE/'summary.json',reg['parent_report']))['arms']['D']
    pairs = comparisons(arms)
    write(OUT/'metrics.json',scores)
    data = dict(plan=PLAN,utc=iso(),seal=seal,features=fea,arms=arms,pairs=pairs,
                delta_D=main['mean']-historical['macro'],formal_test='COMPLETE',folds=FOLDS_TOTAL,
                rows=ROWS_TOTAL,performance_pass=main['performance_pass'],target_met=main['target_met'],
                stability_pass=main['stability_pass'],main_gain=pairs['J-C']['gain_evidence'],
                metrics=sha256(OUT/'metrics.json'),paper_sha=sha256(ROOT/'SOTA_RESULT.md'),
                independent_review='PENDING')
    with (OUT/'report.md').open('x') as h:
        h.write(markdown(data,features))
    write(OUT/'summary.json',data)
    print(iso(),'recomputed',FOLDS_TOTAL,ROWS_TOTAL,flush=True)


if __name__=='__main__':
    worker_guard()
    recompute()
