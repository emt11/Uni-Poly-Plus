"""Register matched controls, freeze all arms, and recompute formal predictions on CPU."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
import math
import sys
import time

import numpy as np

from scripts.base_joint_r2_fold import fitted_target
from scripts.base_joint_r2_protocol import (
    CACHE, CFG, CONFIG, CONTROL_REPLAY, DOWN, FOLDS, GPUS, GROUPS, HOME, LEGACY, LOG, OUT, PAIRS,
    PLAN, SEEDS, SPLITS, TASKS, commit, fold_key, jobs, matrix, read, recipe, sha, unit_dir, write,
)
from scripts.base_optimization_r1_analysis import checked_exit, history, job, parent_inventory, resource_totals, verify_r0
from scripts.base_optimization_r1_fold import pack_read
from src.dataset.ua2d_a020_fp_fusion import source_rows
from src.training.ua2d_a020_fp_fusion import transform


@lru_cache(maxsize=None)
def split(task,fold):
    return read(SPLITS/f'{task}.json')['folds'][fold]


@lru_cache(maxsize=None)
def sources(task,indices):
    sorted_ids = sorted(indices)
    keys,labels,smiles = source_rows(task,sorted_ids,DOWN,SPLITS)
    slots = np.searchsorted(sorted_ids,indices)
    return keys[slots],labels[slots],np.asarray(smiles)[slots]


def metrics(y,p):
    if y.ndim!=1 or y.shape!=p.shape or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError('invalid prediction values')
    err = np.asarray(p-y,dtype=np.float64)
    sse = err@err
    center = y-y.mean()
    variance = center@center
    return dict(r2=float(1-sse/variance) if variance else float(sse==0),
                rmse=math.sqrt(sse/len(y)),mae=float(abs(err).mean()))


def verify_values(pred,task,sealed,*,log=False):
    ids = sealed['indices']
    keys,y,smiles = sources(task,tuple(ids))
    scaler = sealed['scaler']
    target = y if log else transform(transform(y,scaler).astype(np.float32),scaler,True)
    expected = [(True,a,True) for a in sealed['available']]
    with np.load(pred,allow_pickle=False) as p:
        if (list(p['indices'])!=ids or not np.array_equal(p['sample_keys'],keys)
                or not np.array_equal(p['smiles'],smiles) or not np.array_equal(p['availability'],expected)
                or not np.array_equal(p['y_true'],target) or str(p['best_sha256'])!=sealed['sha256']
                or int(p['epoch'])!=sealed['epoch']):
            raise ValueError(f'formal prediction identity differs: {pred}')
        return metrics(target,p['y_pred']),y,p['y_pred'].copy()


def assert_metrics(got,want):
    if set(got)!=set(want) or any(not math.isclose(got[k],want[k],rel_tol=1e-12,abs_tol=1e-12) for k in got):
        raise ValueError(f'independent metric mismatch {got} / {want}')


def register():
    parents,pt = parent_inventory()
    digest = sha256(json.dumps({k:v['sha256'] for k,v in parents.items()},sort_keys=True,
                               separators=(',',':')).encode()).hexdigest()
    if pt['sha256']!=CFG['pt_sha256'] or digest!=CFG['parent_sha256']:
        raise ValueError('registered parent SHA mismatch')
    prior = verify_r0(parents)
    replay = read(CONTROL_REPLAY/'frozen.json')
    old_log = HOME/'logs'/CONTROL_REPLAY.relative_to(HOME/'results')
    checked_exit(old_log/'audit.exit')
    rows = read(CACHE/'rows.json')
    surface = read(LEGACY/'rows.json')
    evidence = {}
    observed = Counter()
    targets = {}
    for task,fold in FOLDS:
        key = fold_key(task,fold)
        if not all(s['key']==r['key'] and s['row']==r['row'] and s['available']==r['available']
                   and s['smiles']==r['smiles'] and bool(s['sid'])==r['available']
                   for s,r in zip(surface[task],rows[task],strict=True)):
            raise ValueError('surface BASE cohort changed')
        archived = replay['units']['R0'][key]
        control = prior[key]
        if any(archived[k]!=control[k] for k in ('best','sha256','epoch','checkpoint_config','history')):
            raise ValueError('R0 replay references different BEST')
        directory = CONTROL_REPLAY/'test/R0'/task/f'fold{fold}'
        receipt,state = job('test','R0',task,fold,out=CONTROL_REPLAY,log=old_log)
        if receipt['start']<=replay['time'] or state['test_rows']!=len(archived['indices']):
            raise ValueError('R0 prediction chronology')
        unit = {**archived,'scaler':parents[key]['scaler']}
        path = directory/'predictions.npz'
        values,_,_ = verify_values(path,task,unit)
        official = read(directory/'metrics.json')
        assert_metrics(values,official)
        evidence[key] = {**unit,'prediction':str(path),'prediction_sha256':sha(path),'metrics':official}
        observed['rows'] += len(unit['indices'])
        observed['absent_3d'] += unit['available'].count(False)
        train = split(task,fold)['train_indices']
        _, raw, _ = sources(task,tuple(train))
        for objective in ['standard']+({'eps':['tail_mse'],'xc':['log1p']}.get(task,[])):
            scaler,params = fitted_target(raw,np.arange(len(raw)),parents[key]['scaler'],objective)
            targets[f'{objective}/{task}/{fold}'] = dict(scaler=scaler,params=params,train_rows=len(raw))
    if observed!={'rows':5875,'absent_3d':15}:
        raise ValueError('R0 cohort must cover all 5875 rows, including original 15 missing 3D')
    score = np.mean([np.mean([evidence[fold_key(task,f)]['metrics']['r2'] for f in range(5)]) for task in TASKS])
    if score!=CFG['seed42_r0_macro']:
        raise ValueError('R0 macro changed')
    work = jobs()
    if len(set(work))!=len(work) or len(work)!=CFG['physical_ft']:
        raise ValueError('physical execution matrix mismatch')
    registry = dict(plan=PLAN, execution_commit=commit(),config_sha256=sha(CONFIG),
        parent_bundle_sha256=digest,upstream_pt=pt,parents=parents,reused_r0_seed42=evidence,
        physical_jobs=work,matrix=matrix(),formal_pairs=PAIRS,targets=targets,
        surface_scalers=read(OUT/'surface_scalers.json'),cohort=dict(observed))
    write(OUT/'registry.json',registry)
    for name in {name for name,_,_ in work}:
        write(OUT/'configurations'/f'{name}.json',{
            fold_key(t,f):recipe(name,t,f,registry) for n,t,f in work if n==name})
    print('PASS: frozen parent 35, reused R0 35, formal predictions and identity, assignments 445',flush=True)


def freeze():
    registry = read(OUT/'registry.json')
    rows = read(CACHE/'rows.json')
    units = {'R0-seed42':registry['reused_r0_seed42']}
    for name,task,fold in registry['physical_jobs']:
        receipt,state = job('fit',name,task,fold,out=OUT,log=LOG,devices=GPUS)
        part = split(task,fold)
        train,val,test = (part[f'{k}_indices'] for k in ('train','validation','test'))
        steps = math.ceil(len(train)/24)*70
        if (state['epochs'],state['attempted_updates'],state['completed_updates'],state['train_rows'],
                state['validation_rows'],state['device']['uuid'],receipt['execution_commit']) != (
                70,steps,steps,len(train)*70,len(val)*70,receipt['gpu_uuid'],registry['execution_commit']):
            raise ValueError(f'FT accounting or execution identity {name}/{task}/{fold}')
        path = unit_dir('fit',name,task,fold)
        trail = history(path/'history.jsonl',70)
        expected = min(trail,key=lambda v:v['validation']['rmse'])
        meta = read(path/'best.json')
        spec = recipe(name,task,fold,registry)
        target = registry['targets'][f"{spec['objective']}/{task}/{fold}"]
        if (meta['epoch'],meta['validation'],meta['config'],meta['scaler'],meta['objective_params'])!=(
                expected['epoch'],expected['validation'],spec,target['scaler'],target['params']):
            raise ValueError('BEST selection/protocol changed')
        keys,raw,_ = sources(task,tuple(val))
        y = raw if spec['objective']=='log1p' else transform(
            transform(raw,meta['scaler']).astype(np.float32),meta['scaler'],True)
        with np.load(path/'validation_best.npz',allow_pickle=False) as p:
            if (p['indices'].tolist()!=val or not np.array_equal(p['sample_keys'],keys)
                    or not np.array_equal(p['y_true'],y) or int(p['epoch'])!=meta['epoch']):
                raise ValueError('validation identity mismatch')
            assert_metrics(metrics(y,p['y_pred']),meta['validation'])
        ids = sorted(test)
        expected_rows = [rows[task][i] for i in ids]
        units.setdefault(name,{})[fold_key(task,fold)] = dict(
            best=str(path/'best.pt'),sha256=sha(path/'best.pt'),epoch=meta['epoch'],scaler=meta['scaler'],
            objective_params=meta['objective_params'],config=spec,
            validation_sha256=sha(path/'validation_best.npz'), history_sha256=sha(path/'history.jsonl'),
            indices=ids,keys=[v['key'] for v in expected_rows],smiles=[v['smiles'] for v in expected_rows],
            available=[v['available'] for v in expected_rows])
    write(OUT/'frozen.json',dict(plan=PLAN,time=time.time(),execution_commit=commit(),units=units,matrix=registry['matrix']))


def summarize(entries):
    result = {}
    for metric in ('r2','rmse','mae'):
        scores = {}
        for t in TASKS:
            v = [entries[fold_key(t,f)]['metrics'][metric] for f in range(5)]
            scores[t] = dict(folds=v,mean=float(np.mean(v)),std=float(np.std(v,ddof=1)))
        result[metric] = dict(tasks=scores,macro=float(np.mean([v['mean'] for v in scores.values()])))
    return result


def specialized(task,arm,seed,entries,raw_results,registry):
    output = []
    for fold in range(5):
        key = fold_key(task,fold)
        name = registry['matrix'][arm][str(seed)][key]
        observed = entries[key]
        labels,pred = raw_results[(name,key)]
        error = pred-labels
        d = dict(fold=fold,epoch=observed['epoch'],metrics=observed['metrics'],raw_signed_bias=float(error.mean()),
                target_range=[float(labels.min()),float(labels.max())],prediction_range=[float(pred.min()),float(pred.max())])
        if task=='eps':
            params = registry['targets'][f'tail_mse/{task}/{fold}']['params']
            tail = labels>params['q90']
            d.update(train_q90=params['q90'],train_high_rows=params['high_train_rows'],test_high_rows=int(sum(tail)),
                     high_rmse=float(np.sqrt(np.mean(error[tail]**2))) if tail.any() else None,
                     high_mae=float(np.mean(abs(error[tail]))) if tail.any() else None,
                     high_bias=float(np.mean(error[tail])) if tail.any() else None)
        worst = np.argsort(-abs(error))[:3]
        d['worst'] = [dict(row=int(observed['indices'][i]),raw_label=float(labels[i]),prediction=float(pred[i]),
                           signed_error=float(error[i])) for i in worst]
        output.append(d)
    return output


def audit():
    registry,frozen = read(OUT/'registry.json'),read(OUT/'frozen.json')
    if frozen['matrix']!=matrix() or frozen['execution_commit']!=commit():
        raise ValueError('freeze mapping or commit changed')
    evidence,raw_results = {},{}
    for key,unit in frozen['units']['R0-seed42'].items():
        task = key.split('/')[0]
        if sha(unit['best'])!=unit['sha256'] or sha(unit['prediction'])!=unit['prediction_sha256']:
            raise ValueError('historical control content changed')
        values,y,p = verify_values(unit['prediction'],task,unit)
        assert_metrics(values,unit['metrics'])
        raw_results['R0-seed42',key] = y,p
        evidence.setdefault('R0-seed42',{})[key] = unit
    for name,task,fold in registry['physical_jobs']:
        key = fold_key(task,fold)
        receipt,state = job('test',name,task,fold,out=OUT,log=LOG,devices=GPUS)
        sealed = frozen['units'][name][key]
        pack = pack_read(sealed['best'])
        if (pack['config']!=sealed['config'] or pack['scaler']!=sealed['scaler']
                or pack['epoch']!=sealed['epoch'] or sha(sealed['best'])!=sealed['sha256']
                or state['completed_updates'] or state['test_rows']!=len(sealed['indices'])
                or receipt['start']<=frozen['time'] or receipt['execution_commit']!=frozen['execution_commit']
                or state['device']['uuid']!=receipt['gpu_uuid']):
            raise ValueError('formal TEST weight, accounting or chronology mismatch')
        target = unit_dir('test',name,task,fold)
        path = target/'predictions.npz'
        values,y,p = verify_values(path,task,sealed,log=sealed['config']['objective']=='log1p')
        official = read(target/'metrics.json')
        assert_metrics(values,official)
        evidence.setdefault(name,{})[key] = {**sealed,'prediction':str(path),'prediction_sha256':sha(path),
                                              'metrics':official}
        raw_results[name,key] = y,p
    result,eps,xc = {},{},{}
    for arm in GROUPS:
        result[arm],eps[arm],xc[arm] = {},{},{}
        for seed in SEEDS:
            physical = frozen['matrix'][arm][str(seed)]
            entries = {key:evidence[name][key] for key,name in physical.items()}
            if (len(entries),sum(len(v['indices']) for v in entries.values()),
                sum(v['available'].count(False) for v in entries.values()))!=(35,5875,15):
                raise ValueError('incomplete assembled cohort')
            for task in TASKS:
                actual = Counter(i for f in range(5) for i in entries[fold_key(task,f)]['indices'])
                if actual!=Counter(range(read(SPLITS/f'{task}.json')['sample_count'])):
                    raise ValueError('outer TEST coverage/duplicate')
            result[arm][str(seed)] = summarize(entries)
            eps[arm][str(seed)] = specialized('eps',arm,seed,entries,raw_results,registry)
            xc[arm][str(seed)] = specialized('xc',arm,seed,entries,raw_results,registry)
    pairs,seeds = {},{}
    for arm in GROUPS:
        scores = [result[arm][str(s)]['r2']['macro'] for s in SEEDS]
        seeds[arm] = dict(folds=scores,mean=float(np.mean(scores)),sample_std=float(np.std(scores,ddof=1)))
    for a,b in PAIRS:
        detail = {}
        for seed in map(str,SEEDS):
            by_metric = {}
            for metric in ('r2','rmse','mae'):
                x,y = result[a][seed][metric],result[b][seed][metric]
                deltas = {t:[u-v for u,v in zip(x['tasks'][t]['folds'],y['tasks'][t]['folds'],strict=True)] for t in TASKS}
                n = sum(sum(d>0 if metric=='r2' else d<0 for d in row) for row in deltas.values())
                by_metric[metric] = dict(delta_macro=x['macro']-y['macro'],by_task=deltas,improved_folds=n)
            detail[seed] = by_metric
        pairs[f'{a}-{b}'] = dict(seeds=detail, mean_delta=float(np.mean(
            [v['r2']['delta_macro'] for v in detail.values()])))
    interaction = {str(s): (result['S2-TASKLOSS'][str(s)]['r2']['macro']-result['S2'][str(s)]['r2']['macro'])
                    -(result['O3'][str(s)]['r2']['macro']-result['R0'][str(s)]['r2']['macro']) for s in SEEDS}
    resources = resource_totals(OUT)
    winner = 'S2-TASKLOSS'
    gates = dict(absolute={str(s):result[winner][str(s)]['r2']['macro']>=CFG['absolute_target'] for s in SEEDS},
                 project={str(s):result[winner][str(s)]['r2']['macro']-CFG['parent_macro']>=CFG['project_delta'] for s in SEEDS},
                 positive_all_seeds=all(v['r2']['delta_macro']>0 for v in pairs[f'{winner}-R0']['seeds'].values()))
    write(OUT/'formal_prediction_inventory.json',evidence)
    write(OUT/'paired_comparison.json',dict(pairs=pairs,interaction_macro=interaction))
    write(OUT/'seed_stability.json',seeds)
    write(OUT/'eps_analysis.json',eps)
    write(OUT/'xc_analysis.json',xc)
    write(OUT/'results.json',dict(formal=result,gates=gates,resources=resources,
                                 original_base_macro=CFG['parent_macro'], historical_r0_seed42=CFG['seed42_r0_macro']))
    write(OUT/'audit.json',dict(status='PASS',independent_scientific_review='PENDING',time=time.time(),
        ft=resources['fit']['folds'],test=resources['test']['folds'],r0_reused=35,rows_per_seed=5875,
        missing_3d_per_seed=15,folds_per_seed=35,logical_formal_groups=len(GROUPS)*len(SEEDS),
        physical_test_rows=resources['test']['test_rows'],pt_updates=0,
        true_worker_exits=[0], frozen_sha256=sha(OUT/'frozen.json')))
    print('PASS: independent CPU metric arithmetic, actual exits, 24 complete group/seed cohorts',flush=True)


if __name__=='__main__':
    {'register':register,'freeze':freeze,'audit':audit}[sys.argv[1]]()
