"""Summarize prespecified paired seven-task formal results for later combination experiments."""
import argparse
from collections import Counter
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from scripts.opt_base_retrain import ROOT, SPLITS, TASKS, require_completed_screen
from scripts.opt_closeout import CAMPAIGN, ORDER, folder
from scripts.opt_combo_matrix import POSITIVE_GAIN_THRESHOLD
from scripts.run_ua3d_base_ptmid_r1 import read, write
from src.training.glt_dual_runtime import require_tmux
from src.training.ua3m_paperfuse import summary

# Reference for the whole registered treatment, with the two explicit primary
# comparisons against UNIFORM from the item 09 and 19 registrations.
PRECURSORS = {
    'native': ROOT/'results/ua3d_native_path_20261123/r1',
    'arap': ROOT/'results/ua3d_native_arap_20261123/r1',
}
COMPARISONS = {
    'native': ('C','A'), 'arap': ('R','M'), '01': ('DEGREE','C'), '02': ('COMPOSE','C'), '03': ('FRAG_MSG','BASE'),
    '04': ('MEAN_STD','BASE'), '05': ('PERIODIC_COUNT','DUMMY_BITS'), '06': ('MATCH','BASE'),
    '07': ('GROUP_FULL','SCALAR'), '08': ('BOND_CHEM','BASE'), '09': ('ATTEND','UNIFORM'),
    '10': ('VECTOR','BASE'), '11': ('CR','A'), '12': ('4H_PT','2H_PT'), '13': ('RECUT','SAME'),
    '14': ('FRAGMENT','IID'), '15': ('FACT128','JOINT256'), '16': ('RESTORE','ZERO'),
    '17': ('WINDOW1008','MICRO168'), '18': ('FP_AUX','STANDARD'), '19': ('WEIGHTED','UNIFORM'),
    '20': ('DEPTH','BASE_UNIFORM'), '21': ('QV8','FULL'), '22': ('COSINE','CONST'),
    '23': ('PSEUDO_HUBER','MSE'), '24': ('EMA','RAW'), '25': ('DISTILL','FULL'),
    '26': ('ADD256','WIDE512'), '27': ('SPECTRAL','A'), '28': ('RAWFP','A'),
}


def record_screen(screen_root, artifact, receipt):
    if not artifact.is_file() or read(artifact)['incomparable']:
        raise ValueError('successful screen receipt disagrees with its artifact')
    write(screen_root/'completed.json', dict(deltas=str(artifact), receipt=str(receipt)))


def run_after_screen(*, retry=False):
    """Publish the successful artifact and real receipt together, preserving prior attempts."""
    first_log = ROOT/'logs/ua3d_optimization_20261124/stack_screen/r1'
    first_log.mkdir(parents=True, exist_ok=True)
    screen_root = CAMPAIGN/'stack_screen'
    with (first_log/'aggregate.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        revision = 1
        while True:
            name = f'aggregate{revision}'
            log = first_log.parent/f'r{revision}'
            artifact = screen_root/f'r{revision}/deltas.json'
            receipt = log/f'{name}.exit'
            if receipt.is_file():
                code = int(receipt.read_text())
                if code == 0:
                    record_screen(screen_root, artifact, receipt)
                    return 0
                if not retry:
                    return code
            elif not (log/f'{name}.command.json').exists() and not (log/f'{name}.log').exists():
                break
            elif not retry:
                print('Unfinished stacking aggregation. See its log and command.', flush=True)
                return None
            revision += 1
        log.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, '-u', '-m', 'scripts.opt_stack_screen', '--revision', str(revision)]
        with (log/f'{name}.log').open('x') as stream:
            write(log/f'{name}.command.json', dict(command=command, cwd=str(ROOT), start=time.time(), gpu=None))
            result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False)
        write(receipt, result.returncode)
        if result.returncode == 0:
            record_screen(screen_root, artifact, receipt)
        return result.returncode


def pair_evidence(arms, frozen_units, a, b):
    paired = {}
    for task in TASKS:
        split = read(SPLITS/f'{task}.json')
        differences = []
        seen = Counter()
        for fold in range(5):
            left, right = (frozen_units[f'{arm}/{task}/{fold}'] for arm in (a, b))
            for field in ('indices', 'keys', 'smiles', 'scaler'):
                if left[field] != right[field]:
                    raise ValueError(f'{a}-{b} {task}/{fold}: different {field}')
            if left['indices'] != sorted(split['folds'][fold]['test_indices']):
                raise ValueError(f'{a}-{b} {task}/{fold}: outer fold mismatch')
            if left['available'] != right['available']:
                raise ValueError(f'{a}-{b} {task}/{fold}: different availability')
            seen.update(left['indices'])
            x, y = (arms[arm]['tasks'][task]['folds'][fold] for arm in (a, b))
            differences.append(x-y)
        if seen != Counter(range(split['sample_count'])):
            raise ValueError(f'{a}-{b} incomplete outer TEST row coverage for {task}')
        paired[task] = differences
    full = summary(paired)
    delta = arms[a]['macro'] - arms[b]['macro']
    if not math.isclose(full['macro'], delta, rel_tol=0., abs_tol=2e-15):
        raise ValueError(f'{a}-{b} macro disagrees with paired folds')
    return dict(candidate=a, control=b, macro_difference=delta, positive=delta > POSITIVE_GAIN_THRESHOLD, paired=full)


def study(item):
    root = PRECURSORS[item] if item in PRECURSORS else folder(item)
    report = read(root/'results.json')
    frozen = read(root/'frozen.json')
    if item in PRECURSORS:
        attach_native_availability(root, frozen, geometry=item=='arap')
    a, b = COMPARISONS[item]
    if (read(root/'audit.json')['exit'] != 0 or report['primary'] != a or
            frozen['plan'] != report['plan'] or frozen['primary'] != a):
        raise ValueError(f'formal identity or audit: {item}')
    pairs = {}
    previous_cycle = {}
    if item == 'arap':
        native_a = read(PRECURSORS['native']/'results.json')['formal']['A']
        if report['native_A'] != native_a:
            raise ValueError('multi-conformer archive uses a different prior-cycle A')
    for label, archived in report['contrasts'].items():
        candidate, control = label.split('-')
        if item == 'arap' and control == 'A':
            difference = report['formal'][candidate]['macro'] - native_a['macro']
            if not math.isclose(difference, archived, rel_tol=0., abs_tol=2e-15):
                raise ValueError(f'prior-cycle contrast differs from the archive: {label}')
            previous_cycle[label] = difference
            continue
        result = pair_evidence(report['formal'], frozen['units'], candidate, control)
        if not math.isclose(archived, result['macro_difference'], rel_tol=0., abs_tol=2e-15):
            raise ValueError(f'contrast disagrees with original formal record: {item}/{label}')
        pairs[label] = result
    main = pairs[f'{a}-{b}']
    record = dict(complete_formal=True, plan=report['plan'], result=str(root/'results.json'),
                  candidate=a, control=b, delta_macro=main['macro_difference'], positive=main['positive'],
                  registered_pairs=pairs)
    if item == 'arap':
        active_rows = {arm: sum(sum(unit['extra_available']) for key, unit in frozen['units'].items()
                                if key.split('/')[0]==arm) for arm in report['formal']}
        if (active_rows != report['active_rows'] or set(pairs) != {'R-M','M-S','R-S'} or
                set(previous_cycle) != {'S-A','M-A','R-A'}):
            raise ValueError('multi-conformer coverage or comparison set differs from the archive')
        record.update(active_rows=active_rows, previous_cycle_A=previous_cycle)
    if item == '11':
        # CR-C and R-A share the same frozen cohort. Compute per-fold interaction before aggregation.
        interaction = {}
        for task in TASKS:
            x, y = (pairs[k]['paired']['tasks'][task]['folds'] for k in ('CR-C','R-A'))
            interaction[task] = (np.asarray(x)-np.asarray(y)).tolist()
        record['factorial_interaction'] = summary(interaction)
    return record


def attach_native_availability(root, frozen, *, geometry=False):
    # Both early freezes predate the availability field. Read the row masks
    # emitted by the actual formal inference worker.
    jobs = read(root/'jobs.json')['test']
    for key, unit in frozen['units'].items():
        job = jobs[key]
        if job['exit'] != 0 or job['start'] <= frozen['time']:
            raise ValueError(f'native-path formal chronology: {key}')
        with np.load(Path(job['folder'])/'predictions.npz', allow_pickle=False) as p:
            mask = p['availability']
            if (p['indices'].tolist() != unit['indices'] or p['sample_keys'].tolist() != unit['keys'] or
                    p['smiles'].tolist() != unit['smiles'] or mask.dtype != np.bool_ or
                    mask.shape != (len(unit['indices']),3) or not mask[:,[0,2]].all()):
                raise ValueError(f'native-path saved row or mask identity: {key}')
            unit['available'] = mask[:,1].tolist()
            if geometry:
                active, counts = p['extra_available'], p['conformer_count']
                if (active.dtype != np.bool_ or active.shape != mask[:,1].shape or
                        counts.shape != active.shape or not np.issubdtype(counts.dtype, np.integer) or
                        not np.array_equal(active, mask[:,1] & (counts>=2))):
                    raise ValueError(f'multi-conformer input mask: {key}')
                unit.update(extra_available=active.tolist(), conformer_count=counts.tolist())
    if geometry:
        for key, unit in frozen['units'].items():
            control = frozen['units']['M/'+key.split('/',1)[1]]
            if any(unit[k] != control[k] for k in ('extra_available','conformer_count')):
                raise ValueError(f'multi-conformer inputs differ across arms: {key}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-known', action='store_true')
    parser.add_argument('--retry-screen', action='store_true',
                        help='After fixing a failed aggregation, preserve it and use the next revision')
    parser.add_argument('--revision', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.revision is not None and args.revision < 1:
        parser.error('revision must be positive')
    require_tmux()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('stacking evidence aggregation uses CPU only')
    if set(COMPARISONS) != {*PRECURSORS, *ORDER}:
        raise ValueError('28 studies and both registered precursor experiments required')
    if args.check_known:
        for k in (*PRECURSORS,'01','06'):
            r = study(k)
            print(json.dumps(dict(item=k, candidate=r['candidate'], control=r['control'],
                                  delta_macro=r['delta_macro'], pairs=len(r['registered_pairs']))))
        return
    require_completed_screen()
    if args.revision is None:
        code = run_after_screen(retry=args.retry_screen)
        raise SystemExit(1 if code is None else code)
    records = {}
    for item in (*PRECURSORS, *sorted(ORDER)):
        try:
            records[item] = study(item)
        except (KeyError, ValueError, FileNotFoundError, IndexError) as error:
            records[item] = dict(complete_formal=False, reason=str(error))
    target = CAMPAIGN/'stack_screen'/f'r{args.revision}'
    stage = target.with_suffix('.pending')
    if target.exists():
        raise FileExistsError(target)
    stage.mkdir(parents=True, exist_ok=False)
    positive = [i for i,r in records.items() if r.get('positive')]
    incomplete = [i for i,r in records.items() if not r['complete_formal']]
    increments = [dict(item=i, candidate=p['candidate'], parent=p['control'], delta=p['macro_difference'])
                  for i, r in records.items() for p in r.get('registered_pairs', {}).values() if p['positive']]
    write(stage/'deltas.json', dict(items=records, time=time.time(), positive_main_comparisons=positive,
          positive_registered_pairs=increments, incomparable=incomplete, shared_development_test=True, selection_bias=True,
          external_generalization_verified=False, independent_review='PENDING'))
    lines = ['# 组合实验的分项证据', '', '下表采用已登记的同期对照。Δmacro R² 由七个任务各自五折的正式均值等权计算。'
             f'整项和成分的正增益均要求未舍入的 Δmacro R² 严格大于 {POSITIVE_GAIN_THRESHOLD:g}。'
             '前置实验包括原生有序路径和多构象局部形变。', '',
             '|项|候选|同期对照|Δmacro R²|正增益|', '|---|---|---|---:|---|']
    for item, rec in records.items():
        if rec['complete_formal']:
            lines.append(f"|{item}|{rec['candidate']}|{rec['control']}|{rec['delta_macro']:+.3f}|"
                         f"{'是' if rec['positive'] else '否'}|")
        else:
            lines.append(f"|{item}|未完成/不可比较|{rec['reason']}|—|—|")
    lines.extend(['', '前置多构象实验以 R−M 衡量同一组构象上方向形变相对于径向形变的增量。'
                  '其对早期 A 的跨周期差单列，第 11 项另有同一周期的 R−A。',
                  '', '各同期配对的 35 折差值、成分增益以及第 11 项的交互量见 [完整精度账本](deltas.json)。'
                  '筛查使用了共享开发 TEST。组合须在实测 BASE 的同一协议下另行登记并训练，跨数据集泛化待验证。'])
    (stage/'report.md').write_text('\n'.join(lines)+'\n')
    stage.rename(target)
    print(json.dumps(dict(directory=str(target), incomparable=incomplete, positive=positive)))
    if incomplete:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
