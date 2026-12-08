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
from scripts.path_degree_fold import ARMS, CACHE, DOWN, OUT, PLAN, ROOT, SPLITS, TASKS, config
from scripts.periodic_opt_device import environment, gpu
from scripts.run_ua3d_base_ptmid_r1 import read, write
from src.dataset.ua2d_a020_fp_fusion import source_rows
from src.training.ua2d_a020_fp_fusion import transform
from src.training.ua2d_p10k_nofp_align import metrics
from src.training.ua3m_paperfuse import summary

LOG = ROOT / 'logs/ua3d_path_degree_20261124/r1'
UNITS = tuple(itertools.product(ARMS, TASKS, range(5)))
PAIRS = [('CONST', 'C'), ('DEGREE', 'CONST'), ('DEGREE', 'C')]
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
                or best['config'] != config(arm,task,fold)
                or not all((folder / p).is_file() for p in ('best.pt','terminal.pt'))):
            raise ValueError(f'incomplete trained model at freeze: {key}')
        rows = sorted(split['test_indices'])
        source = {entry['row']: entry for entry in identities[task]}
        result[key] = dict(best=str(folder / 'best.pt'), config=best['config'], epoch=best['epoch'],
                           scaler=best['scaler'], indices=rows, keys=[source[i]['key'] for i in rows],
                           available=[source[i]['available'] for i in rows],
                           smiles=[source[i]['smiles'] for i in rows])
    write(OUT / 'frozen.json', dict(plan=PLAN, time=time.time(), primary='DEGREE', units=result))


def accounting(jobs, *, track_stress=False):
    totals = {}
    for phase in ('fit','test'):
        counters = Counter()
        fields = ('attempted','completed','epochs','train_rows','validation_rows','test_rows')
        if track_stress and phase == 'test':
            counters['stress_rows'] = 0
            fields += ('stress_rows',)
        for job in jobs['attempts']:
            if job['phase'] != phase:
                continue
            counters['starts'] += 1
            counters['retries'] += job['attempt'] > 1
            counters['failed'] += job.get('exit') not in (0,None)
            path = Path(job['folder']) / 'consumption.json'
            if path.exists():
                state = read(path)
                for field in fields:
                    counters[field] += state.get(field,0)
        totals[phase] = dict(counters, successful=len(jobs[phase]))
    return dict(pt_updates=0, **totals)


def audit():
    jobs = read(OUT / 'jobs.json')
    frozen = read(OUT / 'frozen.json')
    if (frozen['plan'] != PLAN or frozen['primary'] != 'DEGREE'
            or len(frozen['units']) != 105 or len(jobs['fit']) != 105 or len(jobs['test']) != 105):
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
                        or fit_job['exit'] or test_job['exit'] or unit['config'] != config(arm,task,fold)):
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
                reference = by_size['C'][task][group]
                for metric in ('rmse','mae'):
                    value[f'{metric}_minus_C'] = value[metric]-reference[metric] if value['n'] else None
    paired = {}
    for a,b in PAIRS:
        delta = {task: (np.asarray(formal[a]['tasks'][task]['folds'])
                        - formal[b]['tasks'][task]['folds']).tolist() for task in TASKS}
        paired[f'{a}-{b}'] = summary(delta)
    from scripts.path_degree_check import attention_after_freeze
    attention_after_freeze()
    primary = formal['DEGREE']['macro']
    write(OUT / 'results.json',dict(plan=PLAN, formal=formal, primary='DEGREE', historical_base=REFERENCE,
          target_met=primary>=TARGET, performance_pass=primary>=THRESHOLD, independent_review='PENDING',
          contrasts={f'{a}-{b}':formal[a]['macro']-formal[b]['macro'] for a,b in PAIRS},
          fold_paired_r2=paired, metrics=by_metric, size_groups=by_size, budget=accounting(jobs)))
    report = [f'# {PLAN} / r1', '', '原 paper5_outer 七任务五折，FT seed 42，共享开发正式 TEST。主候选 DEGREE。',
              '', '|任务|同期 C|CONST|DEGREE mean±std|论文最佳 mean±std|论文模型|DEGREE−论文|',
              '|---|---:|---:|---:|---:|---|---:|']
    for task in TASKS:
        c,k,d = [formal[arm]['tasks'][task] for arm in ARMS]
        mean,std = PAPER[task]
        model = 'Periodic-TDL (+Chem, +RC)' if task in ('egb','egc') else 'Periodic-TDL'
        report.append(f"|{task}|{c['mean']:.3f}|{k['mean']:.3f}|{d['mean']:.3f}±{d['std']:.3f}|"
                      f"{mean:.3f}±{std:.3f}|{model}|{d['mean']-mean:+.3f}|")
    report += ['', '|臂|正式 macro R²|Δ历史 F|', '|---|---:|---:|']
    for arm in ARMS:
        value = formal[arm]['macro']
        report.append(f'|{arm}|{value:.3f}|{value-REFERENCE:+.3f}|')
    report += ['',f'主候选原值 {primary!r}，target_met={primary>=TARGET}，performance_pass={primary>=THRESHOLD}。',
               '论文逐任务最佳配置、样本与训练种子口径见 [参考表](../../../SOTA_RESULT.md)。',
               '独立审查 PENDING。完整精度配对差、原单位 RMSE/MAE、结构大小分层和预算见 [results.json](results.json)。']
    (OUT / 'report.md').write_text('\n'.join(report)+'\n')


def dispatch(jobs, phase, arm, task, fold):
    key = f'{arm}/{task}/{fold}'
    previous = [job for job in jobs['attempts'] if job['phase']==phase and job['key']==key]
    repeat_count = sum(job['phase']==phase and job['attempt']>1 for job in jobs['attempts'])
    if any(job.get('exit') is None for job in jobs['attempts']):
        raise ValueError('unresolved previous attempt')
    if previous and repeat_count >= 3:
        raise ValueError(f'{phase} retry budget exhausted')
    attempt = len(previous)+1
    folder = OUT / phase / arm / task / f'fold{fold}' / f'attempt{attempt}'
    log = LOG / f'{phase}_{arm}_{task}_{fold}_a{attempt}.log'
    cmd = [sys.executable,'-m','scripts.path_degree_fold',phase,arm,task,str(fold),str(folder)]
    if folder.exists() or log.exists():
        raise FileExistsError(f'output already exists: {folder}, {log}')
    while gpu()['free'] < 10*2**30:
        write(OUT/'status.json',dict(status='WAIT_GPU2',phase=phase,key=key,time=time.time()))
        time.sleep(30)
    entry = dict(phase=phase,key=key,attempt=attempt,folder=str(folder),log=str(log),command=cmd,
                 cwd=str(ROOT),start=time.time())
    jobs['attempts'].append(entry)
    write(OUT/'jobs.json',jobs)
    write(OUT/'status.json',dict(status='RUNNING',phase=phase,key=key,start=entry['start'],
                                 fit_done=len(jobs['fit']),test_done=len(jobs['test'])))
    with log.open('x') as out:
        code = subprocess.call(cmd,stdout=out,stderr=subprocess.STDOUT,cwd=ROOT,env=environment(True))
    entry.update(exit=code,end=time.time())
    if code==0:
        jobs[phase][key]=entry
    write(OUT/'jobs.json',jobs)
    write(OUT/'budget.json',accounting(jobs))
    if code:
        write(OUT/'status.json',dict(status='STOPPED_UNIT',unit=entry,fit_done=len(jobs['fit']),test_done=len(jobs['test'])))
        raise SystemExit(code)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    LOG.mkdir(parents=True,exist_ok=True)
    with (OUT/'writer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not os.environ.get('TMUX'):
            raise RuntimeError('start the controller in the Uni-Poly tmux session')
        if (OUT/'audit.json').exists() or (OUT/'audit_started.json').exists():
            raise RuntimeError('final audit already attempted')
        meta = read(CACHE/'metadata.json')
        if (meta['restored_for'], meta['status'], meta['decoded_rows'], meta['geometry_available'],
                meta['geometry_missing'], meta['new_coordinates'], meta['fp_bytes_matched_rows']) != (
                PLAN, 'COMPLETE', 5875, 5860, 15, 0, 5875):
            raise ValueError('restored source metadata mismatch')
        if read(OUT/'interface.json').get('passed') is not True:
            raise ValueError('production interface preflight incomplete')
        if not (CACHE/'graphs.lmdb/data.mdb').is_file() or not (CACHE/'rows.json').is_file():
            raise FileNotFoundError(CACHE)
        snapshot = OUT/'source_snapshot'/f'controller_{time.time_ns()}'
        snapshot.mkdir(parents=True)
        for name in ('path_degree_model','path_degree_fold','run_path_degree','prepare_path_degree','path_degree_check','native_path_model'):
            shutil.copy2(ROOT/'scripts'/f'{name}.py',snapshot/f'{name}.py')
        shutil.copy2(ROOT/'CURRENT_PLAN.md',snapshot/'CURRENT_PLAN.md')
        jobs = read(OUT/'jobs.json') if (OUT/'jobs.json').exists() else dict(fit={},test={},attempts=[])
        if (OUT/'frozen.json').exists():
            frozen = read(OUT/'frozen.json')
            expected = {f'{arm}/{task}/{fold}' for arm,task,fold in UNITS}
            if set(jobs['fit']) != expected or set(frozen['units']) != expected or frozen['primary'] != 'DEGREE' or frozen['plan'] != PLAN:
                raise ValueError('existing frozen inventory mismatch')
        elif jobs['test'] or any(j['phase']=='test' for j in jobs['attempts']):
            raise ValueError('formal attempt without global freeze')
        for phase in ('fit','test'):
            if phase=='test' and not (OUT/'frozen.json').exists():
                freeze(jobs)
            for arm,task,fold in UNITS:
                if f'{arm}/{task}/{fold}' not in jobs[phase]:
                    dispatch(jobs,phase,arm,task,fold)
        write(OUT/'audit_started.json',dict(time=time.time(),phase='after last registered formal TEST'))
        with (LOG/'final_audit.log').open('x') as out:
            code = subprocess.call([sys.executable,'-m','scripts.run_path_degree','audit'],cwd=ROOT,
                                   env=environment(False),stdout=out,stderr=subprocess.STDOUT)
        write(OUT/'audit.json',dict(exit=code,time=time.time()))
        write(OUT/'status.json',dict(status='AUDIT_FAILED' if code else 'FORMAL_COMPLETE_REVIEW_PENDING',
                                     fit_done=len(jobs['fit']),test_done=len(jobs['test']),audit_exit=code))
        if code:
            raise SystemExit(code)


if __name__ == '__main__':
    if sys.argv[1:]==['audit']:
        audit()
    elif not sys.argv[1:]:
        main()
    else:
        raise SystemExit('expected no arguments or audit')
