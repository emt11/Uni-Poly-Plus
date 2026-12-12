"""Tabulate verified SPSN results. No model import or inference is needed."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import mean
import sys

ARMS = ('BASE','R1','R2','R3','R4','A1','A2','A3','A4','A5')
TASKS = ('Eea','Egb','Egc','Ei','EPS','Nc','Xc')
SEEDS = (42,142,242)


def fmt(x):
    return '—' if x is None else f'{x:.3f}'


def diff(x):
    return f'{x:+.3f}'


def table(rows, labels, values):
    rows.extend(['','|'+'|'.join(labels)+'|','|---|'+'---:|'*(len(labels)-1)])
    for line in values:
        if len(line)!=len(labels):
            raise ValueError(line)
        rows.append('|'+'|'.join(map(str,line))+'|')


def read(p):
    return json.loads(p.read_text())


def write(p, lines):
    with p.open('x') as h:
        h.write('\n'.join(lines).strip()+'\n')


def build(out):
    result = read(out/'verified.json')
    ledger = read(out/'jobs.json')
    reg = read(out/'registration.json')
    base = reg['historical_base']
    arms = result['summary']
    if not result['verified'] or (out/'verify.exit').read_text().strip()!='0' or set(arms)!=set(ARMS):
        raise ValueError('verified, complete formal results required')
    with (out/'verified_folds.csv').open() as f:
        raw = {(x['arm'],int(x['root']),x['task'],int(x['fold'])):x for x in csv.DictReader(f)}
    if len(raw)!=1050:
        raise ValueError('incomplete fold inventory')
    def task(a,t,metric,seeds=SEEDS):
        return mean(float(raw[a,s,t.lower(),i][metric]) for s in seeds for i in range(5))
    for a,x in arms.items():
        if abs(mean(task(a,t,'r2') for t in TASKS)-x['mean'])>1.e-12:
            raise ValueError('CSV and summary differ '+a)
    lines = ['# SPSN 全量正式结果','',
             '每臂 3 根 × 7 任务 × 5 折。每个数据集先平均五折的 R²，七个任务等权，三根独立算分后等权。'
             '原单位 RMSE 和 MAE 同样按折等权。根为 42、142、242，折内随机种子为根加折号 0 到 4。'
             'SD 为三根的样本标准差。最差与极差只描述这三条训练轨迹。','',
             '历史 BASE 的完整精度为 `0.804675462276949`。同期 BASE 使用相同根、折和从零训练的 PT。'
             'A0 预先指定为 R3，只有一套结果。Δ同期和 Δ历史分别减去两个对照。'
             '原始表见[全部 1,050 折](spsn_folds.csv)和[未舍入汇总](spsn_summary.json)。']
    table(lines,('臂','42','142','242','均值','SD','最差','极差','Δ同期','Δ历史'),
          [(a,*map(fmt,x['roots']),fmt(x['mean']),fmt(x['sd']),fmt(x['worst']),fmt(x['spread']),
            diff(x['mean']-arms['BASE']['mean']),diff(x['mean']-base)) for a in ARMS for x in [arms[a]]])
    lines += ['', '## 逐任务 R² 与跨根标准差']
    table(lines,('臂',*TASKS),
          [(a,*[fmt(v)+' ± '+fmt(s) for v,s in zip(arms[a]['task'],arms[a]['task_sd'],strict=True)])
           for a in ARMS])
    lines += ['', '## 训练与评估成本','',
              '每行覆盖 105 个成功拟合和 105 个正式评估。时间为各子进程耗时相加，含初始化和等待。'
              '多卡并发时不能作为总墙钟时间。各臂的失败开销在主报告中另计。']
    table(lines,('臂','训练参数','FT 更新','FT 进程小时','TEST 进程小时','首轮损失','末轮损失','最大梯度范数'),
          [(a,x['parameters'],sum(u['updates'] for u in reg['units'].values() if u['arm']==a),
            fmt(x['fit_worker_hours']),fmt(x['test_worker_hours']),fmt(x['first_loss']),
            fmt(x['final_loss']),fmt(x['max_gradient'])) for a in ARMS for x in [arms[a]]])
    lines += ['', 'BASE 参数取 joint 阶段实际优化组之和。其 FT 实现有非有限梯度拦截，未留存数值梯度范数。'
              '其损失含原模型特定目标，数值可为负。其余臂是标准化目标的 MSE，梯度为单步裁剪前最大范数。'
              '首末损失先在每折训练中按 batch 平均，再按折和根等权。不要跨不同损失函数比较高低。',
              '', '### 同期 BASE 的独立预训练']
    table(lines,('根','PT 参数量','进程小时','最大梯度范数'),
          [(s,x['parameters'],fmt(x['seconds']/3600),fmt(x['max_gradient']))
           for s,x in result['parent_pt'].items()])
    lines += ['', '## 空间尺度和 PH 残差','',
              '仅对有几何的行计算每折表示余弦及 PH 更新范数与几何向量范数的比值，再等权汇总 105 折。'
              'α 为 A5 的可训练标量。它的符号可由后续表示吸收，范数比也不能替代正式消融。']
    table(lines,('臂','2.5 与 3.5 Å','2.5 与 4.5 Å','3.5 与 4.5 Å','PH / 几何','α'),
          [(a,*map(fmt,d['scale_cosine']),fmt(d.get('ph_to_geometry_norm')),fmt(d.get('alpha')))
           for a in ARMS if a.startswith('A') for d in [arms[a]['diagnostics']]])
    lines += ['', '## 缺失几何的原始行','',
              'Egb 7 行、Egc 8 行，共 45 次预测。逐任务将该任务缺失行的 3 条轨迹汇总后计算原单位误差。'
              '保留全部行作为原正式评价分母。']
    table(lines,('臂','Egb MAE','Egb RMSE','Egc MAE','Egc RMSE'),
          [(a,*[fmt(arms[a]['missing'][t][k]) for t in ('egb','egc') for k in ('mae','rmse')]) for a in ARMS])
    lines += ['', '## 逐任务与逐根成绩']
    table(lines,('臂','根','任务','R²','RMSE','MAE'),
          [(a,s,t,*[fmt(task(a,t,m,[s])) for m in ('r2','rmse','mae')])
           for a in ARMS for s in SEEDS for t in TASKS])
    folder = out/'tables'
    folder.mkdir()
    write(folder/'RESULTS.md',lines)
    pairs = dict(result['pairs'])
    pairs['H-BASE'] = result['relative_H_minus_BASE']
    lines = ['## 同根同折配对','',
             '差值为前者减后者，正值表示前者 R² 更高。提高折数按每个任务折的三个根平均差判断。'
             '提高任务数再对折等权。末列直接计数全部 105 个任务、折、根组合。'
             '训练集高度重叠，根之间共用测试行。这些次数用于描述方向，不能当作 105 个独立重复。']
    table(lines,('配对','42','142','242','均值','SD','最差','正根 / 3','正任务 / 7','正折 / 35','正组合 / 105'),
          [(k,*map(diff,v['roots']),diff(v['mean']),fmt(v['sd']),diff(v['worst']),
            v['positive_roots'],v['positive_tasks'],v['positive_folds'],v['positive_root_folds'])
           for k,v in pairs.items()])
    lines += ['', '### 各任务平均差']
    table(lines,('配对',*TASKS),[(k,*map(diff,v['task'])) for k,v in pairs.items()])
    lines += ['', '正负零保留未舍入方向。跨周期 H−BASE 使用相同三条 BASE PT 和任务折。'
              'H 另含结构、电子和预训练接触输入，使用单一高斯过程，训练和预算均不同，不能单独归因。'
              'H 的机制对照为 [H−G](RELATIVE_RESULTS.md)。']
    write(folder/'pairs.md',lines)
    stamp = lambda x:datetime.fromtimestamp(x,timezone.utc).isoformat(timespec='microseconds')
    timeline = {'last_fit':max(v['end'] for k,v in ledger.items() if k.startswith('ft/')),
                'freeze':result['cutoff'],'first_test':min(v['start'] for k,v in ledger.items() if k.startswith('test/')),
                'last_test':max(v['end'] for k,v in ledger.items() if k.startswith('test/'))}
    if sorted(timeline.values())!=list(timeline.values()):
        raise ValueError('invalid timeline')
    print(json.dumps({k:stamp(v) for k,v in timeline.items()}))


if __name__=='__main__':
    build(Path(sys.argv[1]))
