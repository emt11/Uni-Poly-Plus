"""Review historical evidence, diagnose validation failure modes, and audit formal TEST."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import math
import subprocess
import sys
import time

import numpy as np
from rdkit import Chem

from scripts.base_optimization_r1_analysis import (
    checked_exit, history, job, paired, parent_inventory, resource_totals, trained_units, verify_r0,
)
from scripts.base_optimization_r1_fold import MatchedBase, optimizer_ft, pack_read, scheduler_for
from scripts.base_optimization_r1_protocol import DOWN, PARENT, TASKS, sha, write
from scripts.task_adaptive_ft_r1_protocol import (
    BASE, CACHE, CFG, CODE, FOLDS, LOG, OUT, PLAN, PRIOR, PRIOR_LOG, REGISTRY, SEARCH, SPLITS,
    commit, devices, execution_commits, fold_key, read, specs,
)
from scripts.periodic_opt_device import UUIDS
from src.dataset.ua2d_a020_fp_fusion import source_rows
from src.training.ua2d_a020_fp_fusion import transform
from src.training.ua3m_paperfuse import summary

METRICS = ('r2', 'rmse', 'mae')


@lru_cache(maxsize=None)
def split(task):
    return read(SPLITS/f'{task}.json')


@lru_cache(maxsize=None)
def source(task, indices):
    ordered = sorted(indices)
    keys, labels, smiles = source_rows(task, ordered, DOWN, SPLITS)
    slots = np.searchsorted(ordered, indices)
    return keys[slots], labels[slots], np.asarray(smiles)[slots]


def recompute(y, pred):
    y, pred = np.asarray(y, dtype=np.float64), np.asarray(pred, dtype=np.float64)
    if y.shape != pred.shape or y.ndim != 1 or not np.isfinite(y).all() or not np.isfinite(pred).all():
        raise ValueError('nonfinite or malformed prediction')
    residual = pred-y
    sse = np.dot(residual, residual)
    centered = y-y.mean()
    total = np.dot(centered, centered)
    return dict(r2=float(1-sse/total) if total else float(sse == 0),
                rmse=float(math.sqrt(sse/len(y))), mae=float(np.abs(residual).mean()))


def match_scores(actual, expected):
    if set(actual) != set(expected) or any(
            not math.isclose(actual[m], expected[m], rel_tol=1e-12, abs_tol=1e-12) for m in actual):
        raise ValueError(f'prediction metrics mismatch: {actual} != {expected}')


def check_predictions(path, task, indices, scaler, sealed=None):
    keys, labels, smiles = source(task, tuple(indices))
    truth = transform(transform(labels, scaler).astype(np.float32), scaler, True)
    with np.load(path, allow_pickle=False) as arr:
        if not (np.array_equal(arr['indices'], indices) and np.array_equal(arr['sample_keys'], keys)
                and np.array_equal(arr['y_true'], truth)):
            raise ValueError(f'prediction row, key or label identity: {path}')
        if sealed is not None:
            expected = [(True, available, True) for available in sealed['available']]
            if not (arr['smiles'].tolist() == smiles.tolist() == sealed['smiles']
                    and keys.tolist() == sealed['keys'] and np.array_equal(arr['availability'], expected)
                    and str(arr['best_sha256']) == sealed['sha256'] and int(arr['epoch']) == sealed['epoch']):
                raise ValueError(f'frozen TEST signature differs: {path}')
        return recompute(truth, arr['y_pred']), arr['y_pred'].copy()


def formal_unit(root, logs, arm, task, fold, sealed, parent, frozen, *, expected_recipe=True):
    from scripts.task_adaptive_ft_r1_protocol import config

    key = fold_key(task, fold)
    path = root/'test'/arm/task/f'fold{fold}'
    permitted = devices() if expected_recipe else (2,)
    receipt, state = job('test', arm, task, fold, out=root, log=logs, devices=permitted)
    indices = sorted(split(task)['folds'][fold]['test_indices'])
    if (indices != sealed['indices'] or not frozen < receipt['start']
            or state['test_rows'] != len(indices) or state['attempted_updates'] or state['completed_updates']
            or state['device']['uuid'] != receipt['gpu_uuid']):
        raise ValueError(f'TEST chronology, GPU, cohort or updates: {arm}/{key}')
    if sha(sealed['best']) != sealed['sha256']:
        raise ValueError(f'TEST BEST SHA mismatch: {arm}/{key}')
    pack = pack_read(sealed['best'])
    if (pack['config'], pack['scaler'], pack['epoch'], pack['estimator']) != (
            sealed['checkpoint_config'], parent['scaler'], sealed['epoch'], 'BEST'):
        raise ValueError(f'TEST BEST provenance: {arm}/{key}')
    if expected_recipe:
        spec = sealed['test_spec']
        actual = read(path/'config.json')
        fit_origin = pack['config']['execution_commit']
        if (actual != config(spec, task, fold) or receipt['execution_commit'] != actual['execution_commit']
                or fit_origin not in execution_commits()
                or pack['config'] != {**actual, 'execution_commit': fit_origin}):
            raise ValueError(f'TEST configuration or original parent identity: {arm}/{key}')
    pred = path/'predictions.npz'
    recalculated, _ = check_predictions(pred, task, indices, parent['scaler'], sealed)
    official = read(path/'metrics.json')
    match_scores(recalculated, official)
    return dict(metrics=official, prediction=str(pred), prediction_sha256=sha(pred), best=sealed['best'],
                sha256=sealed['sha256'], epoch=sealed['epoch'], rows=len(indices),
                missing_3d=sealed['available'].count(False), indices=indices, true_exit=receipt['exit'])


def task_scores(folds):
    return {m: dict(folds=[v['metrics'][m] for v in folds],
                    mean=float(np.mean([v['metrics'][m] for v in folds])),
                    std=float(np.std([v['metrics'][m] for v in folds], ddof=1))) for m in METRICS}


def full_scores(entries):
    per_metric = {m: {} for m in METRICS}
    for task in TASKS:
        folds = [entries[fold_key(task, f)] for f in range(5)]
        seen = Counter(i for v in folds for i in v['indices'])
        if seen != Counter(range(split(task)['sample_count'])):
            raise ValueError(f'incomplete outer folds: {task}')
        for m, values in task_scores(folds).items():
            per_metric[m][task] = values['folds']
    rows = sum(v['rows'] for v in entries.values())
    missing = sum(v['missing_3d'] for v in entries.values())
    if (len(entries), rows, missing) != (35, 5875, 15):
        raise ValueError('unexpected formal evaluation coverage')
    return dict(metrics={m: summary(per_metric[m]) for m in METRICS}, test_rows=rows,
                missing_3d=missing, fold_count=len(entries),
                best_epoch={k: v['epoch'] for k, v in entries.items()})


def interface():
    if (CFG['physical_gpu'], CFG['gpu_uuid'], CFG['ft_test_slots'], CFG['new_pt_updates']) != (
            BASE['physical_gpu'], BASE['gpu_uuid'], BASE['max_fold_slots'], 0):
        raise ValueError('GPU2-only contract differs from registered dispatch')
    configs = [v for task in SEARCH for v in specs(task).values()]
    if len(configs) != 11 or sum((len(arms)-1)*5 for arms in SEARCH.values()) != 40:
        raise ValueError('unexpected search matrix')
    for entry in configs:
        fit = entry['fit']
        model = MatchedBase(fit)
        for stage in ('head', 'joint'):
            optimizer, groups = optimizer_ft(model, stage, fit)
            scheduler = scheduler_for(stage, optimizer, fit)
            model.train()
            if (any(g['weight_decay'] != fit['weight_decay'] for g in optimizer.param_groups)
                    or model.fp_encoder.training or model.encoder3d.training
                    or not all(g['parameters'] for g in groups) or not scheduler.get_last_lr()):
                raise ValueError('parameter policy differs in task-adaptive interface')
    baseline, other = ('EI-A', 'EI-B')
    from scripts.task_adaptive_ft_r1_protocol import choose
    control = {str(f): dict(val={'r2': .5}) for f in range(5)}
    tie = {str(f): dict(val={'r2': .5}) for f in range(5)}
    win = {str(f): dict(val={'r2': .51 if f < 3 else .5}) for f in range(5)}
    assert choose('ei', {baseline: control, other: tie})[0] == baseline
    assert choose('ei', {baseline: control, other: win})[0] == other
    print('PASS: 11 recipes, 40 search folds, optimizer, scheduler, freeze policy, selection tie and majority')


def distribution(values):
    return dict(zip(('min','p05','p25','median','p75','p95','max'),
                    map(float, np.quantile(values, (0, .05, .25, .5, .75, .95, 1)))))


@lru_cache(maxsize=None)
def structure(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return dict(parsed=False)
    atoms = mol.GetAtoms()
    return dict(parsed=True, heavy_atoms=mol.GetNumHeavyAtoms(), rings=mol.GetRingInfo().NumRings(),
                hetero_atoms=sum(a.GetAtomicNum() not in (0, 1, 6) for a in atoms),
                aromatic_atoms=sum(a.GetIsAromatic() for a in atoms),
                formal_charge=Chem.GetFormalCharge(mol),
                polymer_attachment_sites=sum(a.GetAtomicNum() == 0 for a in atoms))


def error_cases(task, indices, labels, predictions, selected):
    keys, raw, smiles = source(task, tuple(indices))
    return [dict(row=int(indices[i]), sample_key=str(keys[i]), smiles=str(smiles[i]),
                 target=float(labels[i]), raw_target=float(raw[i]), prediction=float(predictions[i]),
                 signed_residual=float(predictions[i]-labels[i]),
                 cached_3d=bool(read_cache()[task][indices[i]]['available']),
                 structure=structure(str(smiles[i]))) for i in selected]


@lru_cache(maxsize=1)
def read_cache():
    return read(CACHE/'rows.json')


def diagnostic(task, fold, unit, parent):
    parts = split(task)['folds'][fold]
    scaler = parent['scaler']
    batches = {}
    for subset, artifact in [('train', 'train_prediction'), ('validation', 'validation_prediction')]:
        ids = parts[subset+'_indices']
        scores, pred = check_predictions(unit[artifact], task, ids, scaler)
        expected = unit['val'] if subset == 'validation' else unit['train_at_best']
        match_scores(scores, expected)
        _, raw, _ = source(task, tuple(ids))
        y = transform(transform(raw, scaler).astype(np.float32), scaler, True)
        errors = pred-y
        top = np.argsort(-np.abs(errors), kind='stable')[:3]
        batches[subset] = dict(rows=len(y), metrics=expected, raw_target=distribution(raw),
            prediction=distribution(pred), signed_bias=float(errors.mean()),
            residual_quantiles=distribution(errors), high_residual=error_cases(task, ids, y, pred, top))
    rows = history(unit['history'], unit['train_epochs'])
    stages = {}
    for name in ('head', 'joint'):
        group = [v for v in rows if v['stage']==name]
        best = min(group, key=lambda v: v['validation']['rmse'])
        stages[name] = dict(start=group[0]['validation']['rmse'], end=group[-1]['validation']['rmse'],
                            best=best['validation']['rmse'], best_epoch=best['epoch'])
    return dict(epoch=unit['epoch'], best_stage=rows[unit['epoch']-1]['stage'],
        train_validation_gap=unit['val']['rmse']-unit['train_at_best']['rmse'],
        stages=stages, partitions=batches, history=[dict(epoch=h['epoch'], stage=h['stage'],
           train_composite_loss=h['mean_train_loss'], validation=h['validation']) for h in rows])


def eps_history(formal):
    task, fold = 'eps', 2
    key = fold_key(task, fold)
    rr = formal['R0'][key]
    with np.load(rr['prediction'], allow_pickle=False) as arr:
        ref, y = arr['y_pred'], arr['y_true']
    indices = rr['indices']
    cases = {}
    for arm in ('S42', 'S43', 'S44'):
        row = formal[arm][key]
        with np.load(row['prediction'], allow_pickle=False) as arr:
            pred = arr['y_pred']
        incremental = (pred-y)**2-(ref-y)**2
        worst = np.argsort(-incremental, kind='stable')[:3]
        observations = error_cases(task, indices, y, pred, worst)
        for detail, i in zip(observations, worst, strict=True):
            detail.update(r0_prediction=float(ref[i]), extra_squared_error=float(incremental[i]))
        cases[arm] = dict(metrics=row['metrics'], delta_r2=row['metrics']['r2']-rr['metrics']['r2'],
                         net_extra_squared_error=float(incremental.sum()), top_worsened=observations)
    return dict(purpose='historical TEST error attribution only', r0=rr['metrics'], seeds=cases,
                earlier_surface_study=str(PRIOR.parent.parent/'ua3d_surface_topo_20261209/r1/EPS_fold2_diagnostic.json'))


def preflight():
    previous = read(PRIOR/'git_delivery.json')
    if (subprocess.check_output(['git','merge-base','HEAD','origin/dev'], cwd=CODE, text=True).strip()
            != CFG['starting_dev'] or previous['execution_commit'] != CFG['previous_execution']
            or previous['final_commit'] != CFG['previous_report']):
        raise ValueError('historical Git receipt or starting dev mismatch')
    parents, pt = parent_inventory()
    control = verify_r0(parents)
    old_registry = read(PRIOR/'registry.json')
    if parents != old_registry['parents'] or pt != old_registry['upstream_pt']:
        raise ValueError('BASE differs from preceding experiment')
    checked_exit(PRIOR_LOG/'workflow.exit')
    checked_exit(PRIOR_LOG/'audit.exit')
    old = read(PRIOR/'frozen.json')
    results = read(PRIOR/'results.json')
    phase_files = ('regularization_analysis', 'convergence_analysis', 'seed_stability', 'paired_comparison')
    prior_files = {name: sha(PRIOR/f'{name}.json') for name in phase_files}
    if old['execution_commit'] != results['execution_commit'] or old['execution_commit'] != CFG['previous_execution']:
        raise ValueError('historical execution SHA mismatch')
    formal, curves = {}, {}
    for arm, units in old['units'].items():
        formal[arm], curves[arm] = {}, {}
        if set(units) != set(parents):
            raise ValueError('historical fold inventory mismatch')
        for task, fold in FOLDS:
            key = fold_key(task, fold)
            unit = units[key]
            if arm == 'R0' and any(unit[k] != control[key][k] for k in
                    ('best', 'sha256', 'epoch', 'checkpoint_config', 'history', 'validation_prediction')):
                raise ValueError('could not verify previous R0 identity')
            trail = history(unit['history'], unit['train_epochs'])
            best = min(trail, key=lambda h: h['validation']['rmse'])
            if (len(Path(unit['history']).read_text().splitlines()), best['epoch'], best['validation']) != (
                    unit['train_epochs'], unit['epoch'], unit['val']):
                raise ValueError('historical curve or BEST epoch changed')
            for h in trail:
                if not all(math.isfinite(v) for v in (*h['validation'].values(), h['mean_train_loss'])):
                    raise ValueError('historical nonfinite training curve')
            formal[arm][key] = formal_unit(PRIOR, PRIOR_LOG, arm, task, fold, unit,
                                           parents[key], old['time'], expected_recipe=False)
            curves[arm][key] = dict(history=unit['history'], sha256=sha(unit['history']),
                best_epoch=best['epoch'], stage=best['stage'], validation_at_start=trail[0]['validation'],
                validation_at_best=best['validation'], validation_at_end=trail[-1]['validation'],
                train_loss=[h['mean_train_loss'] for h in trail],
                validation_rmse=[h['validation']['rmse'] for h in trail])
        if full_scores(formal[arm])['metrics'] != results['formal'][arm]['metrics']:
            raise ValueError('historical published aggregate differs from predictions')
    old_r0 = full_scores(formal['R0'])
    if old_r0['metrics']['r2']['macro'] != BASE['historical_control_macro']:
        raise ValueError('registered R0 macro mismatch')
    for key, unit in control.items():
        unit.update(formal=formal['R0'][key], validation_sha256=sha(unit['validation_prediction']),
                    history_sha256=sha(unit['history']))
    all_xc = tuple(range(split('xc')['sample_count']))
    _, labels, _ = source('xc', all_xc)
    write(OUT/'historical_review.json', dict(previous_formal=results['formal'], historical_files=prior_files,
        curve_history=curves, eps_fold2=eps_history(formal), xc_target=distribution(labels),
        xc_previous_folds={arm: {k: v for k, v in fol.items() if k.startswith('xc/')}
                           for arm, fol in formal.items()}, checked_previous_predictions=23500,
        r0_reuse_verified=True))
    write(REGISTRY, dict(plan=PLAN, execution_commit=commit(), authorization=CFG, base_recipe=BASE['base_fit'],
        parents=parents, parent_bundle_sha256=sha(PARENT/'frozen.json'), upstream_pt=pt,
        r0_units=control, r0_macro=old_r0['metrics']['r2']['macro'],
        cohort=dict(folds=35, rows=5875, missing_3d=15), config_sha256=sha(CODE/'configs/ua3d_task_adaptive_ft_r1.json')))
    print('PASS: 35 parent BEST, 35 R0 BEST, 140 preceding TEST predictions sets, 23,500 prior records')


def fitted(arm, folds):
    units = trained_units(arm, folds=folds, out=OUT, log=LOG, devices=devices())
    for key, unit in units.items():
        directory = Path(unit['best']).parent
        if len(Path(unit['history']).read_text().splitlines()) != unit['train_epochs']:
            raise ValueError('new FT history length differs from task recipe')
        unit.update(train_prediction=str(directory/'train_best.npz'),
                    validation_sha256=sha(unit['validation_prediction']), history_sha256=sha(unit['history']),
                    train_prediction_sha256=sha(directory/'train_best.npz'), config_sha256=sha(directory/'config.json'))
    return units


def audit():
    registry, frozen = read(REGISTRY), read(OUT/'frozen.json')
    if (frozen['plan'], frozen['execution_commit'], set(frozen['final_map'])) != (
            PLAN, commit(), {'R0','S42','S43','S44'}):
        raise ValueError('formal freeze identity')
    cache = read_cache()
    computed = {}
    for arm, units in frozen['units'].items():
        computed[arm] = {}
        for key, unit in units.items():
            task, fold = key.split('/')
            fold = int(fold)
            parent = registry['parents'][key]
            if sha(parent['path']) != parent['sha256'] or unit['available'] != [
                    cache[task][i]['available'] for i in unit['indices']]:
                raise ValueError('BASE input provenance changed before CPU audit')
            if unit['reused']:
                previous = read(PRIOR/'frozen.json')
                prior = previous['units']['R0'][key]
                record = formal_unit(PRIOR, PRIOR_LOG, 'R0', task, fold, prior, parent, previous['time'],
                                     expected_recipe=False)
                if record != registry['r0_units'][key]['formal'] or unit['sha256'] != prior['sha256']:
                    raise ValueError('R0 checkpoint or predictions changed since preflight')
            else:
                record = formal_unit(OUT, LOG, arm, task, fold, unit, parent, frozen['time'])
                ft, trade = job('fit', arm, task, fold, out=OUT, log=LOG, devices=devices())
                fit = unit['test_spec']['fit']
                ids = split(task)['folds'][fold]
                steps = math.ceil(len(ids['train_indices'])/fit['batch'])*fit['epochs']
                if (trade['completed_updates'], trade['attempted_updates'], trade['train_eval_rows'],
                    trade['device']['uuid']) != (steps, steps, len(ids['train_indices']), ft['gpu_uuid']) or (
                        ft['execution_commit'] != unit['checkpoint_config']['execution_commit']
                        or ft['end'] >= frozen['time']):
                    raise ValueError('training receipt changed or budget incomplete')
                for artifact, digest in [('history', 'history_sha256'), ('validation_prediction','validation_sha256'),
                                         ('train_prediction','train_prediction_sha256')]:
                    if sha(unit[artifact]) != unit[digest]:
                        raise ValueError(f'training artifact changed: {artifact} {arm}/{key}')
            computed[arm][key] = record

    formal = {group: full_scores({key: computed[arm][key] for key, arm in mapping.items()})
              for group, mapping in frozen['final_map'].items()}
    paired_final = {f'{a}-{b}': {m: paired(formal[a]['metrics'][m], formal[b]['metrics'][m], m)
                     for m in METRICS} for a,b in (('S42','R0'),('S43','R0'),('S44','R0'),('S43','S42'),('S44','S42'))}
    parent = read(PARENT/'results.json')['formal']
    for name, result in formal.items():
        paired_final[f'{name}-BASE'] = {m: paired(result['metrics'][m], parent[m], m) for m in METRICS}
    specialized = {}
    for task, arms in SEARCH.items():
        reference = [computed['R0'][fold_key(task, f)] for f in range(5)]
        specialized[task] = {}
        for index, arm in enumerate(arms):
            folds = [computed[arm][fold_key(task, f)] for f in range(5)] if index else reference
            delta = {m: [a['metrics'][m]-b['metrics'][m] for a, b in zip(folds, reference, strict=True)]
                     for m in METRICS}
            specialized[task][arm] = dict(metrics=task_scores(folds), paired_delta=delta,
                delta_mean_r2=float(np.mean(delta['r2'])), improved_folds=sum(v > 0 for v in delta['r2']))
    macros = [formal[f'S{s}']['metrics']['r2']['macro'] for s in CFG['root_seeds']]
    seed_rows = dict(macros=dict(zip(CFG['root_seeds'], macros, strict=True)),
        mean=float(np.mean(macros)), sample_std=float(np.std(macros,ddof=1)), range=float(np.ptp(macros)),
        per_task={task: dict(mean=float(np.mean([formal[f'S{s}']['metrics']['r2']['tasks'][task]['mean']
                    for s in CFG['root_seeds']])), sample_std=float(np.std([
                    formal[f'S{s}']['metrics']['r2']['tasks'][task]['mean'] for s in CFG['root_seeds']],ddof=1)))
                  for task in TASKS})
    resources = resource_totals(OUT)
    current_tests = [u for arm, values in computed.items() if arm != 'R0' for u in values.values()]
    if (len(current_tests), resources['fit']['folds'], resources['test']['folds']) != (110,110,110):
        raise ValueError('new test or training inventory differs from registered 40 + 70')
    target = CFG['absolute_target']
    gains = [v-formal['R0']['metrics']['r2']['macro'] for v in macros]
    result = dict(plan=PLAN, execution_commit=commit(), performance_target=target, parent_macro=BASE['parent_macro'],
        r0_macro=BASE['historical_control_macro'], execution_commits=list(execution_commits()),
        physical_gpus=list(devices()), formal=formal, specialized_formal=specialized,
        task_configs=frozen['task_configs'], resources=resources, seeds=seed_rows,
        target_met=macros[0]>=target, all_seeds_target_met=min(macros)>=target,
        stable_positive_vs_r0=min(gains)>0, performance_pass=gains[0]>=.010,
        independent_review='PENDING', shared_development_test=True, pt_updates=0, retries=0)
    write(OUT/'formal_prediction_inventory.json', computed)
    write(OUT/'paired_comparison.json', dict(formal=paired_final, task_candidates=specialized))
    write(OUT/'seed_stability.json', seed_rows)
    write(OUT/'results.json', result)
    write(OUT/'audit.json', dict(status='PASS', time=time.time(), fold_count=35, records=5875, missing_3d=15,
        formal_groups=4, formal_assignment_rows=23500, physical_test_folds=110,
        physical_test_rows=sum(x['rows'] for x in current_tests), r0_reused_folds=35,
        newly_trained_folds=110, new_ft_test_exits=[0], all_predictions_recomputed=True,
        parent_and_best_sha256_verified=True, gpu_uuids={
            str(card): UUIDS[str(card)] for card in devices()}, independent_review='PENDING'))


if __name__ == '__main__':
    {'interface': interface, 'preflight': preflight, 'audit': audit}[sys.argv[1]]()
