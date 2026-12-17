"""Freeze the full registered inventory and audit its out-of-fold predictions."""
from collections import Counter
import itertools
from pathlib import Path
import time

import numpy as np

from scripts.base_physhead_eval import PAPER
from scripts.native_path_model import relations
from scripts.opt_registry import (ARMS, CACHE, DOWN, OUT, PLAN, ROOT, SPLITS, TASKS, config, CONTROL,
                                  PRIMARY, PAIRS, LOG, ITEM, SCRATCH_ADD256, ADD256_RESTORE, accounting)
from scripts.periodic_opt_device import attempt_gpu, environment, gpu
from scripts.run_ua3d_base_ptmid_r1 import read, write
from src.dataset.ua2d_a020_fp_fusion import source_rows
from src.training.ua2d_a020_fp_fusion import transform
from src.training.ua2d_p10k_nofp_align import metrics
from src.training.ua3m_paperfuse import summary

UNITS = tuple(itertools.product(ARMS, TASKS, range(5)))

REFERENCE = 0.804675462276949
TARGET = 0.805
THRESHOLD = 0.814675462276949


def trajectory(arm,task,fold):
    return f"{'RAW' if ITEM=='24' else arm}/{task}/{fold}"


def freeze(jobs):
    identities = read(CACHE / 'rows.json')
    result = {}
    for arm, task, fold in UNITS:
        key = f'{arm}/{task}/{fold}'
        job = jobs['fit'][trajectory(arm,task,fold)]
        folder = Path(job['folder'])
        state = read(folder / 'consumption.json')
        if ITEM=='24' and arm=='EMA':
            folder=folder/'EMA'
        best = read(folder / 'best.json')
        split = read(SPLITS / f'{task}.json')['folds'][fold]
        epochs=0 if ITEM in ('27','28') and arm=='A' else 70
        expected_steps = epochs * ((len(split['train_indices']) + 23) // 24)
        if (job['exit'] or not state['complete'] or state['epochs'] != epochs
                or state['completed'] != state['attempted'] or state['completed'] != expected_steps
                or best['config'] != config(arm,task,fold,physical_gpu=attempt_gpu(job))
                or not all((folder / p).is_file() for p in ('best.pt','terminal.pt'))):
            raise ValueError(f'incomplete trained model at freeze: {key}')
        rows = sorted(split['test_indices'])
        source = {entry['row']: entry for entry in identities[task]}
        result[key] = dict(best=str(folder / 'best.pt'), config=best['config'], epoch=best['epoch'],
                           scaler=best['scaler'], indices=rows, keys=[source[i]['key'] for i in rows],
                           available=[source[i]['available'] for i in rows],
                           smiles=[source[i]['smiles'] for i in rows])
    write(OUT / 'frozen.json', dict(plan=PLAN, time=time.time(), primary=PRIMARY, units=result))


def scratch_atom_counts(frozen):
    from src.dataset.graph_data import build_periodic_multimer_mol

    smiles = {chem for unit in frozen['units'].values() for chem in unit['smiles']}
    # The archived relation table recorded this same repeat-unit atom count.
    return {chem: build_periodic_multimer_mol(chem, 3, close_periodic=False)[1]['base_atom_count']
            for chem in sorted(smiles)}


def audit():
    jobs = read(OUT / 'jobs.json')
    frozen = read(OUT / 'frozen.json')
    if (frozen['plan'] != PLAN or frozen['primary'] != PRIMARY
            or len(frozen['units']) != len(UNITS) or len(jobs['fit']) != len({trajectory(*u) for u in UNITS}) or len(jobs['test']) != len(UNITS)):
        raise ValueError('incomplete formal inventory')
    atom_counts = (scratch_atom_counts(frozen) if SCRATCH_ADD256 or ADD256_RESTORE
                   else {chem: record[0] for chem, record in relations().items()})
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
                unit, fit_job, test_job = frozen['units'][key], jobs['fit'][trajectory(arm,task,fold)], jobs['test'][key]
                folder = Path(test_job['folder'])
                if (fit_job['end'] > frozen['time'] or test_job['start'] <= frozen['time']
                        or fit_job['exit'] or test_job['exit']
                        or unit['config'] != config(arm,task,fold,physical_gpu=attempt_gpu(fit_job))):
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
                        n = atom_counts[chem]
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
        updates=0 if ITEM in ('27','28') and arm=='A' else 56000
        if (successful_updates, missing_geometry, tested) != (updates,15,5875):
            raise ValueError(f'successful budget or missing geometry: {arm}')
        formal[arm] = summary(scores['r2'])
        by_metric[arm] = {metric:summary(values)['tasks'] for metric,values in scores.items()}
    for arm in ARMS:
        for task in TASKS:
            for group, value in by_size[arm][task].items():
                reference = by_size[CONTROL][task][group]
                for metric in ('rmse','mae'):
                    value[f'{metric}_minus_control'] = value[metric]-reference[metric] if value['n'] else None
    paired = {}
    for a,b in PAIRS:
        delta = {task: (np.asarray(formal[a]['tasks'][task]['folds'])
                        - formal[b]['tasks'][task]['folds']).tolist() for task in TASKS}
        paired[f'{a}-{b}'] = summary(delta)
    if ITEM in ('27','28'):
        from scripts.opt_residual_audit import audit as audit_readouts
        audit_readouts(jobs)
    if ITEM=='26':
        from scripts.opt_compact import audit_cost
        audit_cost(formal,jobs,SPLITS,OUT)
    if ITEM=='25':
        from scripts.opt_missing_audit import audit as audit_stress
        audit_stress(jobs)
    if ITEM=='24':
        from scripts.opt_ema import audit_estimators
        audit_estimators(jobs,OUT)
    if ITEM in ('22','23'):
        from scripts.opt_loss_audit import audit as audit_losses
        audit_losses(jobs,frozen)
    if ITEM=='21':
        from scripts.opt_rank import audit_groups
        audit_groups(formal,SPLITS,OUT)
    if ITEM=='20':
        audit_depth(jobs)
    if ITEM=='02':
        audit_unseen_paths(jobs)
    if ITEM=='07':
        audit_gate(jobs)
    if ITEM in ('09','11'):
        audit_active_conformers(jobs)
    if ITEM=='11':
        paired['CR-C-R+A']=summary({task:(
                np.array(formal['CR']['tasks'][task]['folds'])-np.array(formal['C']['tasks'][task]['folds'])
                -np.array(formal['R']['tasks'][task]['folds'])+np.array(formal['A']['tasks'][task]['folds'])
            ).tolist() for task in TASKS})
        direct=(formal['CR']['macro']-formal['C']['macro'])-(formal['R']['macro']-formal['A']['macro'])
        write(OUT/'interaction.json',dict(formula='(CR-C)-(R-A)',macro=direct,fold_paired=paired['CR-C-R+A']))
    primary = formal[PRIMARY]['macro']
    scratch = {}
    if SCRATCH_ADD256 or ADD256_RESTORE:
        from scripts.opt_add256_scratch import ORIGINAL, GPU2_REFERENCE, FOUR_CARD_REFERENCE
        anchors = dict(original=read(ORIGINAL/'results.json')['formal']['ADD256']['macro'],
                       gpu2_prior=read(GPU2_REFERENCE)['formal']['A']['r2']['macro'],
                       four_card_10k=read(FOUR_CARD_REFERENCE)['formal']['S10000']['r2']['macro'])
        scratch.update(target_met=primary>=0.802, near_target_met=primary>=0.800,
                       gap_to_0_802=0.802-primary, reference_macro=anchors,
                       delta_to_reference={name:primary-value for name,value in anchors.items()})
    if ADD256_RESTORE:
        paired_gain = primary - formal[CONTROL]['macro']
        scratch.update(paired_gain=paired_gain, paired_gain_pass=paired_gain > .003,
                       seed_confirmation_eligible=primary >= .800 and paired_gain > .003)
    write(OUT / 'results.json',dict(plan=PLAN, formal=formal, primary=PRIMARY, historical_base=REFERENCE,
          **({'target_met':primary>=TARGET} | scratch), performance_pass=primary>=THRESHOLD,
          independent_review='PENDING', contrasts={f'{a}-{b}':formal[a]['macro']-formal[b]['macro'] for a,b in PAIRS},
          fold_paired_r2=paired, metrics=by_metric, size_groups=by_size, budget=accounting(jobs)))

    source_note=('冻结第 06 项同期 A 的逐折 BEST，并拟合独立残差头。' if ITEM in ('27','28') else
                 '各臂预训练来源与训练预算见登记及 PT 冻结记录。' if (OUT/'pt_frozen.json').is_file() else 'MID50。')
    revision, comparison_name, comparison_value = 'r1', 'Δ同期控制', formal[CONTROL]['macro']
    paper_link = '../../../../SOTA_RESULT.md'
    detail = '完整逐折配对差、RMSE/MAE、结构大小分组及累计消费见 [正式数据](results.json)。'
    if SCRATCH_ADD256:
        source_note = '从原未训练 step0 开始，物理 GPU2 串行执行四个逻辑副本的微批梯度与原顺序归并。'
        revision, comparison_name, comparison_value = 'r1-gpu2', 'Δ历史 ADD256', scratch['reference_macro']['original']
        paper_link = '../../../SOTA_RESULT.md'
        detail = '逐折指标、RMSE/MAE、结构大小分组和累计消费见 [正式数据](results.json)。'
    if ADD256_RESTORE:
        source_note = '两臂从同一未训练 step0 开始预训练，ZERO 和 RESTORE 的键长与键角恢复权重分别为 0 和 0.05。'
        revision, comparison_name = OUT.name, 'Δ同期 ZERO'
        paper_link = '../../../SOTA_RESULT.md'
    base_name = 'Δ指定 BASE' if SCRATCH_ADD256 or ADD256_RESTORE else 'Δ历史 F'
    report = [f'# {PLAN} / {revision}', '', source_note+'固定 FT seed 42，七任务 paper5_outer 共享开发 TEST。', '',
              f'|臂|正式 macro R²|{comparison_name}|{base_name}|', '|---|---:|---:|---:|']
    for arm in ARMS:
        value = formal[arm]['macro']
        report.append(f"|{arm}|{value:.3f}|{value-comparison_value:+.3f}|{value-REFERENCE:+.3f}|")
    report += ['', '|任务|'+'|'.join(ARMS)+'|论文最佳 mean±std|对应模型|主候选−论文|',
               '|---|'+'---:|'*len(ARMS)+'---:|---|---:|']
    for task in TASKS:
        values = [formal[arm]['tasks'][task] for arm in ARMS]
        mean, std = PAPER[task]
        paper_model = 'Periodic-TDL (+Chem, +RC)' if task in ('egb','egc') else 'Periodic-TDL'
        report.append('|'+task+'|'+ '|'.join(f"{v['mean']:.3f}±{v['std']:.3f}" for v in values)
                      +f"|{mean:.3f}±{std:.3f}|{paper_model}|{formal[PRIMARY]['tasks'][task]['mean']-mean:+.3f}|")
    target = scratch.get('target_met', primary>=TARGET)
    report += ['', f'主候选 {PRIMARY} 原值 {primary!r}，target_met={target}，performance_pass={primary>=THRESHOLD}。',
               f'独立审查 PENDING。论文逐任务最佳配置、样本与训练种子口径见 [参考表]({paper_link})。',
               detail]
    if SCRATCH_ADD256 or ADD256_RESTORE:
        report += ['', '接近目标按预登记未舍入 ≥0.800 判定，严格目标 ≥0.802。',
                   f"near_target_met={scratch['near_target_met']}，距离 0.802 为 {scratch['gap_to_0_802']:.3f}。",
                   '跨周期参考为历史共享开发 TEST。完整精度数值差见 results.json。']
    if ADD256_RESTORE:
        report += [f"RESTORE−ZERO={scratch['paired_gain']:+.3f}，paired_gain_pass={scratch['paired_gain_pass']}，"
                   f"seed_confirmation_eligible={scratch['seed_confirmation_eligible']}。"]
    if ITEM=='11':
        report+=['',f"四格交互 (CR−C)−(R−A) = {direct:+.3f}；完整精度及七任务全部逐折结果见 [交互数据](interaction.json)。"]
    (OUT/'report.md').write_text('\n'.join(report)+'\n')


def audit_active_conformers(jobs):
    from scripts.native_arap_model import structure_features
    tables={}
    for arm in ARMS:
        n_active=0
        tables[arm]={}
        for task in TASKS:
            samples=[[],[]]
            for fold in range(5):
                folder=Path(jobs['test'][f'{arm}/{task}/{fold}']['folder'])
                with np.load(folder/'predictions.npz',allow_pickle=False) as p:
                    counts=np.asarray([structure_features()[s][1] for s in p['smiles']])
                    mask=(counts>=2)&p['availability'][:,1]
                    if not np.array_equal(counts,p['conformer_count']) or not np.array_equal(mask,p['extra_available']):
                        raise ValueError('G2 formal eligibility changed')
                    n_active+=int(mask.sum())
                    errors=p['y_pred'].astype(np.float64)-p['y_true']
                    for active in (0,1):
                        samples[active].extend(errors[mask==bool(active)])
            tables[arm][task]={}
            for name,values in zip(('inactive','active'),samples):
                scores=np.asarray(values)
                tables[arm][task][name]=dict(rows=len(values),rmse=float(np.sqrt(np.mean(scores**2))) if values else None,
                                            mae=float(np.abs(scores).mean()) if values else None)
        if n_active!=5853:
            raise ValueError('frozen conformer activation count')
    write(OUT/'conformer_strata.json',tables)


def audit_depth(jobs):
    import json
    from collections import defaultdict
    result={}
    for arm in ARMS:
        by_task={}
        for task in TASKS:
            folds=defaultdict(list)
            for fold in range(5):
                unit=Path(jobs['fit'][f'{arm}/{task}/{fold}']['folder'])
                entries=[json.loads(line) for line in (unit/'layer_diagnostics.jsonl').read_text().splitlines()]
                if [entry['epoch'] for entry in entries]!=list(range(11,71)):
                    raise ValueError('incomplete depth epoch diagnostics')
                for entry in entries:
                    if set(entry['layers'])!={f'{branch}_{d}' for branch in ('2d','3d') for d in range(7)}:
                        raise ValueError('depth diagnostic coverage')
                    for data in entry['layers'].values():
                        if not all(np.isfinite([data['lr'],data['relative_movement'],data['gradient_norm']])):
                            raise ValueError('nonfinite layer diagnostics')
                for layer,data in entries[-1]['layers'].items():
                    folds[layer].append(data['relative_movement'])
            by_task[task]={layer:dict(folds=vals,mean=float(np.mean(vals)),std=float(np.std(vals,ddof=1)))
                           for layer,vals in folds.items()}
        result[arm]=by_task
    write(OUT/'depth_summary.json',result)


def audit_unseen_paths(jobs):
    import pickle
    with (OUT/'structure_sequence_counts.pkl').open('rb') as stream:
        structures=pickle.load(stream)
    with (OUT/'train_profiles.pkl').open('rb') as stream:
        profiles=pickle.load(stream)
    output={}
    for task in TASKS:
        task_result={}
        by_arm={}
        for arm in ARMS:
            residuals={'seen':[], 'contains_unseen':[]}
            for fold in range(5):
                prof=profiles[f'{task}/{fold}']
                split=read(SPLITS/f'{task}.json')['folds'][fold]
                if split['train_indices']!=prof['train_rows']:
                    raise ValueError('collision profile split')
                folder=Path(jobs['test'][f'{arm}/{task}/{fold}']['folder'])
                with np.load(folder/'predictions.npz',allow_pickle=False) as pred:
                    for smiles,truth,value in zip(pred['smiles'],pred['y_true'],pred['y_pred']):
                        key='contains_unseen' if any(i not in prof['sequences'] for i in structures[smiles]) else 'seen'
                        residuals[key].append(float(value)-float(truth))
            by_arm[arm]={}
            for key,errs in residuals.items():
                arr=np.asarray(errs)
                by_arm[arm][key]=dict(n=len(errs),rmse=float(np.sqrt(np.mean(arr**2))) if errs else None,
                                      mae=float(np.abs(arr).mean()) if errs else None)
        for arm,group in by_arm.items():
            for key,met in group.items():
                ref=by_arm[CONTROL][key]
                if met['n']!=ref['n']:
                    raise ValueError('unseen stratum row count')
                met['rmse_minus_C']=met['rmse']-ref['rmse'] if met['n'] else None
                met['mae_minus_C']=met['mae']-ref['mae'] if met['n'] else None
        output[task]=by_arm
    write(OUT/'unseen_combinations.json',output)


def audit_gate(jobs):
    report={}
    for arm in ARMS:
        report[arm]={}
        for task in TASKS:
            total=0
            missing=0
            mean=np.zeros((8,3))
            ranges=np.zeros(3)
            dominant=np.zeros(8)
            for fold in range(5):
                folder=Path(jobs['test'][f'{arm}/{task}/{fold}']['folder'])
                stat=read(folder/'gate_groups.json')
                n=stat['rows']
                with np.load(folder/'predictions.npz',allow_pickle=False) as pred:
                    if n!=len(pred['indices']) or stat['missing_3d']!=int((~pred['availability'][:,1]).sum()):
                        raise ValueError('gate coverage mismatch')
                total+=n
                missing+=stat['missing_3d']
                mean+=n*np.asarray(stat['mean_weights'])
                ranges+=n*np.asarray(stat['mean_group_range_by_modality'])
                dominant+=np.asarray(stat['fp_dominant_rows_per_group'])
            mean/=total
            if not np.allclose(mean.sum(1),1,atol=1e-6) or (arm!='GROUP_FULL' and ranges.any()):
                raise ValueError('gate normalization or broadcast behavior')
            report[arm][task]=dict(rows=total,missing_3d=missing,mean_weights=mean.tolist(),
                                  mean_group_ranges=(ranges/total).tolist(),fp_dominant_rates=(dominant/total).tolist())
    write(OUT/'gate_summary.json',report)


if __name__ == '__main__':
    audit()
