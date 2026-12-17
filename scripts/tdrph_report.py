"""Offline recomputation. Prediction files are the only source of new scores."""
import csv
from statistics import fmean
from itertools import combinations
import numpy as np

from scripts import tdrph_model as model
from scripts.add_response_audit import variance_terms
from scripts.tdrph_common import (ARMS,MAIN,CONTROL,FACTORIAL,FACTORS,CONTACT,CONTACT_SHA,FOLDS,FOLDS_TOTAL,GRID,OUT,PAIRS,PLAN,ROOT,ROWS_TOTAL,SEEDS,
    SOURCE,TASKS,TUNES,checked,iso,read_json,require,sha256,worker_guard,write)
from scripts.order_response_report import contrast
from scripts.contactph_report import summarize,mark
from scripts.ph_stability_eval import TASK_LABELS, load_cohort, prediction_scores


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


def differences(values,axes):
    grid = np.array(values,dtype=np.float64).reshape((2,)*4)
    for axis in sorted(axes,reverse=True):
        grid = grid.take(1,axis=axis)-grid.take(0,axis=axis)
    return float(np.mean(grid))


def factorial(arms):
    effects = {}
    cells = arms[MAIN]['cells'].keys()
    for n in range(1,5):
        for axes in combinations(range(4),n):
            code = ''.join(FACTORS[i] for i in axes)
            cell = {k:differences([arms[a]['cells'][k]['macro'] for a in FACTORIAL],axes) for k in cells}
            per_task = {task:fmean(differences([arms[a]['cells'][k]['tasks'][task]['mean']
                                  for a in FACTORIAL],axes) for k in cells) for task in TASKS}
            effects[code] = dict(mean=fmean(cell.values()),cells=cell,by_task=per_task,
                                 no_xc=fmean(x for k,x in per_task.items() if k!='xc'))
            require(abs(fmean(per_task.values())-effects[code]['mean'])<1.e-12,'factorial task identity')
    return effects


def markdown(data,features):
    arms,pairs = data['arms'],data['pairs']
    m,p = arms[MAIN],pairs[MAIN+'-'+CONTROL]
    lines = ['# TDRPH · 四方向联合正式 TEST','',
        f"F1111 的六格单模型平均 macro R² 为 **{m['mean']:.3f}**，{m['over']}/6 格严格超过 0.810。"
        f"相对主对照 F0000 为 {1000*p['mean']:+.3f} 千分点，{p['positive_cells']}/6 格为正。"
        f"相对潜变量对照 K 为 {1000*pairs['F1111-K']['mean']:+.3f} 千分点，"
        f"相对历史 D 为 {1000*data['delta_D']:+.3f} 千分点。",'',
        f"绝对目标通过 {mark(m['target_met'])}，项目性能通过 {mark(m['performance_pass'])}，"
        f"稳定性通过 {mark(m['stability_pass'])}，主增益证据通过 {mark(p['gain_evidence'])}。"
        '判定使用完整精度。独立程序的核对和最终独审单列。','',
        '210 组拟合与 210 组正式 TEST，每组 30 个单模型。完整冻结后每臂每折一次，'
        '共 6,300 臂折、1,057,500 行，含 2,700 个原三维输入缺失行次。每个格先取各任务五折均值，'
        '再取七任务等权平均，最后对六个预训练与微调种子组合等权。没有对不同模型的预测做集成。','',
        'F 的四位依次为遮蔽树包含消息 T、周期分支化学对应 W、跨构象相对同调像交秩 H、'
        '姿势与取向对应 S。0 依次表示均值广播、边际配对、共享边像秩、错排取向。'
        '候选与对照共享同折 ADD256 和电子、化学交互。图上统计由固定规则生成，回归系数由折内数据拟合。','',
        '|配方|42/42|42/43|142/42|142/43|242/42|242/43|均值|格间 SD|Δ BASE|过线格|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,a in arms.items():
        cells = ''.join(f"|{v['macro']:.3f}" for v in a['cells'].values())
        lines.append(f"|{name}{cells}|{a['mean']:.3f}|{a['sample_std_across_cells']:.3f}|"
                     f"{a['delta_base']:+.3f}|{a['over']}/6|")
    lines += ['', '## 四项主效应和交互','',
        '下表按千分点显示。对选中的因素取开启减关闭的差，多个因素依次作差，未选择的因素取所有组合的均值。'
        '六格共享数据且有共同预训练来源，正向格数不表示独立重复的显著性。','',
        '|方向|均值|42/42|42/43|142/42|142/43|242/42|242/43|去 Xc|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for code,r in data['effects'].items():
        lines.append(f'|{code}|'+''.join(f'{v*1000:+.3f}|' for v in (r['mean'],*r['cells'].values(),r['no_xc'])))
    lines += ['','## 每项配对的变化','',
        'TO、TB、TD、TR 依次为普通统计、独立条形码、对角分裂和全秩表。TQ 为电荷错排，TX 为等面积块错位。'
        'WP 为普通路径，HV 和 HJ 为逐视图及再加接触重叠。SZ、SC、SA、SN 为大小、加曲率、加面积距离及再加法向。'
        '增减输入块时会重新均分相应方向的核权重，额外对照仅解释该组合。','',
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
    n = features['structures']
    lines += ['','## 无标签分辨能力与局限','',
        f"3,646 个有 C0 的键中，{n['reference']:,} 个有可用参考面，{n['visible']:,} 个有可见面，"
        f"{n['hidden_patch']:,} 个出现整块消失。对角分裂、跨层分裂与跨层持续分别出现在 "
        f"{n['diagonal_split']:,}、{n['cross_split']:,} 和 {n['cross_persistent']:,} 个键。"
        f"包含与广播描述可辨的有 {n['routing']:,} 个。顶点诱导子图离散化会影响窄桥，切边长为边界代理。",'',
        f"在 3,654 个键中，{n['constant_tau']:,} 个贯通时间恒定。加入沿过滤的分支历史后，"
        f"其中 {n['constant_but_distinct']:,} 个具有可辨的化学对应，全体可辨 {n['branch_distinct']:,} 个。"
        '换切、翻转、双写和三写只检查整数位移图上的分支特征。','',
        '|变化|结构数|分裂有无翻转|至少一格秩变化|平均变化格数|平均秩绝对变化之和|',
        '|---|---:|---:|---:|---:|---:|']
    labels = dict(refine='网格加密',rotate='整体旋转',probe='探针变化',seam='保留接缝',swapped='电荷错排',shifted='空间错位')
    for key,d in features['changes'].items():
        lines.append(f"|{labels[key]}|{d['n']}|{d['split_changed']}|{d['rank_changed']}|"
                     f"{d['mean_changed_cells']:.3f}|{d['mean_l1']:.3f}|")
    for key,c in features['controls'].items():
        lines += ['',f"{labels['swapped' if key=='exchange' else 'shifted']}的改变面积占比均值为 "
                  f"{100*c['changed_area_fraction']:.3f}%，平均梯度变化为 "
                  f"{1000*c['edge_gradient_mean_delta']:+.3f} × 10⁻³ e/Å²，场分位最大偏移的均值为 "
                  f"{1000*c['max_weighted_quantile_delta']:.3f} × 10⁻³ e/Å。"]
    prior = read_json(checked(CONTACT/'features.json',CONTACT_SHA))
    lines += ['','跨构象量复用 3,646 个键，中央元素分组的交秩超出共享边像的比较数为 '
              f"同尺度 {prior['ph']['same']['beyond_shared']:,}、跨尺度 {prior['ph']['cross']['beyond_shared']:,}。"
              f"跨尺度两侧同时消失 {prior['ph']['cross']['both_fully_dead']:,} 次，"
              f"分母为双方原本非零的 {prior['ph']['cross']['source_both_nonzero']:,} 次。",'',
              '3,523 个可用七聚体中 3,496 个达到 MMFF94 步数上限，另 123 个嵌入失败的键保留行并用缺失掩码。'
              '同中段刚性排斥不能证明真实堆积、结合能或热力学收敛。'
              '各长度仅非中央接触占比为 '+ '、'.join(
                  f"{length} 单元 {100*x['endpoint_only']/(x['first_hit']+x['no_contact']):.3f}%"
                  for length,x in prior['lengths'].items())+'。','', '## 与论文的数值对照','',
              '|任务|F1111|论文最佳均值 ± SD|模型|F1111−论文|','|---|---:|---:|---|---:|']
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
    main = arms[MAIN]
    historical = read_json(checked(SOURCE/'summary.json',reg['parent_report']))['arms']['D']
    pairs = comparisons(arms)
    write(OUT/'metrics.json',scores)
    data = dict(plan=PLAN,utc=iso(),seal=seal,features=fea,arms=arms,pairs=pairs,effects=factorial(arms),
                delta_D=main['mean']-historical['macro'],formal_test='COMPLETE',folds=FOLDS_TOTAL,
                rows=ROWS_TOTAL,performance_pass=main['performance_pass'],target_met=main['target_met'],
                stability_pass=main['stability_pass'],main_gain=pairs[MAIN+'-'+CONTROL]['gain_evidence'],
                metrics=sha256(OUT/'metrics.json'),paper_sha=sha256(ROOT/'SOTA_RESULT.md'),
                independent_review='PENDING')
    with (OUT/'report.md').open('x') as h:
        h.write(markdown(data,features))
    write(OUT/'summary.json',data)
    print(iso(),'recomputed',FOLDS_TOTAL,ROWS_TOTAL,flush=True)


if __name__=='__main__':
    worker_guard()
    recompute()
