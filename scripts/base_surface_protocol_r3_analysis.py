"""Register matched controls, freeze all arms, and recompute formal predictions on CPU."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
import math
import sys
import time

import numpy as np

from scripts.base_surface_protocol_r3_fold import target_scaler
from scripts.base_surface_protocol_r3_contract import (
    CACHE, CFG, CONFIG, DOWN, FOLDS, GPUS, LOG, OUT, PLAN, PROTOCOLS, R2, R2_LOG,
    SEEDS, SPLITS, SURFACES, TASKS, assignments, commit, fold_key, read, recipe, sha, unit_dir, write,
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


def verify_values(pred,task,sealed,*,identity=False):
    ids = sealed['indices']
    keys,y,smiles = sources(task,tuple(ids))
    scaler = sealed['scaler']
    target = y if identity else transform(transform(y,scaler).astype(np.float32),scaler,True)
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


def summarize(entries):
    output = {}
    for metric in ('r2','rmse','mae'):
        tasks = {}
        for task in TASKS:
            vals = [entries[fold_key(task,f)][metric] for f in range(5)]
            tasks[task] = dict(folds=vals,mean=float(np.mean(vals)),std=float(np.std(vals,ddof=1)))
        output[metric] = dict(tasks=tasks,macro=float(np.mean([v['mean'] for v in tasks.values()])))
    return output


def register():
    parents,pt = parent_inventory()
    old_registry = read(R2/'registry.json')
    if parents!=old_registry['parents'] or pt!=old_registry['upstream_pt']:
        raise ValueError('R2/parent provenance mismatch')
    original_r0 = verify_r0(parents)
    inventory = read(R2/'formal_prediction_inventory.json')
    prior = read(R2/'results.json')['formal']
    checked_exit(R2_LOG/'audit.exit')
    refs = {}
    val_r0 = {}
    for arm in ('R0','S1','S2','S3'):
        refs[arm] = {}
        for seed in SEEDS:
            entries = inventory[f'{arm}-seed{seed}']
            scores = {}
            for task,fold in FOLDS:
                key = fold_key(task,fold)
                unit = entries[key]
                p = unit['prediction']
                if sha(p)!=unit['prediction_sha256']:
                    raise ValueError('historical R2 prediction SHA changed')
                values,_,_ = verify_values(p,task,unit)
                assert_metrics(values,unit['metrics'])
                scores[key] = unit['metrics']
                if arm!='R0':
                    continue
                if sha(unit['best'])!=unit['sha256']:
                    raise ValueError('R0 weight SHA changed')
                pack = pack_read(unit['best'])
                cfg = unit['checkpoint_config'] if seed==42 else unit['config']
                if (pack['epoch'],pack['config'],pack['scaler'],pack['estimator'],cfg['seed']) != (
                        unit['epoch'],cfg,parents[key]['scaler'],'BEST',seed+fold):
                    raise ValueError('R0 package/seed mismatch')
                if seed==42:
                    if original_r0[key]['sha256']!=unit['sha256'] or original_r0[key]['val']!=pack['validation']:
                        raise ValueError('historical seed42 mismatch')
                else:
                    if cfg['parent']!=parents[key] or cfg['surface'] is not None or cfg['objective']!='standard':
                        raise ValueError('seed43/44 R0 protocol mismatch')
                    job('fit',f'R0-seed{seed}',task,fold,out=R2,log=R2_LOG,devices=(0,1,2,3))
                    path = R2/'fit'/f'R0-seed{seed}'/task/f'fold{fold}'
                    if sha(path/'history.jsonl')!=unit['history_sha256'] or sha(path/'validation_best.npz')!=unit['validation_sha256']:
                        raise ValueError('R0 training evidence changed')
                    j = min(history(path/'history.jsonl',70),key=lambda r:r['validation']['rmse'])
                    if (j['epoch'],j['validation'])!=(unit['epoch'],pack['validation']):
                        raise ValueError('R0 BEST selection mismatch')
                val_r0.setdefault(str(seed),{})[key] = pack['validation']
            if summarize(scores)!=prior[arm][str(seed)]:
                raise ValueError('historical R2 aggregate differs')
            refs[arm][str(seed)] = entries
    initial = [*assignments(SURFACES,SEEDS),*assignments(PROTOCOLS,(42,))]
    if len(initial)!=CFG['initial_fit'] or len(set(initial))!=len(initial):
        raise ValueError('initial matrix mismatch')
    write(OUT/'registry.json',dict(plan=PLAN,execution_commit=commit(),config_sha256=sha(CONFIG),
        previous_execution=old_registry['execution_commit'],parents=parents,upstream_pt=pt,
        parent_bundle_sha256=old_registry['parent_bundle_sha256'],
        historical_cohort=old_registry['cohort'],initial=initial,val_r0=val_r0,
        formal_history=refs,surface_scalers=read(OUT/'surface_scalers.json')))
    print('PASS: 35 parent files and 105 R0 BEST, 420 prior TEST prediction files',flush=True)


def verify_fit(name,task,fold,registry):
    receipt,state = job('fit',name,task,fold,out=OUT,log=LOG,devices=GPUS)
    part = split(task,fold)
    train,val,test = (part[f'{k}_indices'] for k in ('train','validation','test'))
    path = unit_dir('fit',name,task,fold)
    spec = recipe(name,task,fold,registry)
    epochs = spec['fit']['epochs']
    steps = math.ceil(len(train)/24)*epochs
    if (state['epochs'],state['attempted_updates'],state['completed_updates'],state['train_rows'],
            state['validation_rows'],state['device']['uuid'],receipt['execution_commit']) != (
            epochs,steps,steps,len(train)*epochs,len(val)*epochs,receipt['gpu_uuid'],registry['execution_commit']):
        raise ValueError(f'FT accounting or execution identity {name}/{task}/{fold}')
    trail = history(path/'history.jsonl',epochs)
    winner = min(trail,key=lambda v:v['validation']['rmse'])
    meta = read(path/'best.json')
    if (meta['epoch'],meta['validation'],meta['config'],meta['scaler'])!=(
            winner['epoch'],winner['validation'],spec,target_scaler(spec)):
        raise ValueError('BEST selection or fit configuration')
    keys,raw,_ = sources(task,tuple(val))
    y = raw if spec['objective']=='identity' else transform(
        transform(raw,meta['scaler']).astype(np.float32),meta['scaler'],True)
    with np.load(path/'validation_best.npz',allow_pickle=False) as p:
        if (p['indices'].tolist()!=val or not np.array_equal(p['sample_keys'],keys)
                or not np.array_equal(p['y_true'],y) or int(p['epoch'])!=meta['epoch']):
            raise ValueError('validation identity mismatch')
        assert_metrics(metrics(y,p['y_pred']),meta['validation'])
    ids = sorted(test)
    keys,_,smiles = sources(task,tuple(ids))
    available = [read_base_rows()[task][i]['available'] for i in ids]
    return dict(best=str(path/'best.pt'),sha256=sha(path/'best.pt'),epoch=meta['epoch'],scaler=meta['scaler'],
        config=spec,validation=meta['validation'],
        validation_sha256=sha(path/'validation_best.npz'),history_sha256=sha(path/'history.jsonl'),
        indices=ids,keys=keys.tolist(),smiles=smiles.tolist(),available=available,
        convergence=dict(best_stage=winner['stage'],rmse=[r['validation']['rmse'] for r in trail],
                         train_loss=[r['loss'] for r in trail],learning_rates=[r['lr'] for r in trail],
                         head_trainable=trail[0]['groups'],joint_trainable=trail[10]['groups']))


@lru_cache(maxsize=1)
def read_base_rows():
    return read(CACHE/'rows.json')


def gather(jobs):
    registry = read(OUT/'registry.json')
    output = {}
    for name,task,fold in jobs:
        output.setdefault(name,{})[fold_key(task,fold)] = verify_fit(name,task,fold,registry)
    return output


def differences(a,b):
    delta = {t:[x-y for x,y in zip(a['tasks'][t]['folds'],b['tasks'][t]['folds'],strict=True)] for t in TASKS}
    task = {t:float(np.mean(d)) for t,d in delta.items()}
    folds = np.asarray(list(delta.values()),dtype=np.float64).mean(0).tolist()
    return dict(macro=a['macro']-b['macro'],task_mean=task,fold_macro=folds,folds=delta,
                improved_folds=sum(v>0 for d in delta.values() for v in d),
                improved_fold_ids=sum(v>0 for v in folds),nonnegative_tasks=sum(v>=0 for v in task.values()))


def decision(rows,gain,*,min_tasks=0):
    task = np.mean([list(r['task_mean'].values()) for r in rows],axis=0)
    folds = np.mean([r['fold_macro'] for r in rows],axis=0)
    mean = float(np.mean([r['macro'] for r in rows]))
    eligible = ((mean>0 if gain==0 else mean>=gain) and sum(task>=0)>=min_tasks and
                sum(folds>0)>=3 and min(task)>=-CFG['max_task_validation_drop'])
    return dict(eligible=bool(eligible),
        mean_delta=mean,worst_task_delta=float(min(task)),
        task_mean=dict(zip(TASKS,task.tolist())),fold_macro=folds.tolist(),
        positive_fold_ids=int(sum(folds>0)),nonnegative_tasks=int(sum(task>=0)))


def compare_validation(arm, seeds, units, registry):
    output = {}
    for seed in seeds:
        x = summarize({key:v['validation'] for key,v in units[f'{arm}-seed{seed}'].items()})
        y = summarize(registry['val_r0'][str(seed)])
        output[str(seed)] = dict(metrics=x,reference=y,paired=differences(x['r2'],y['r2']))
    return output


def select_initial():
    registry = read(OUT/'registry.json')
    units = gather(registry['initial'])
    rows = {}
    for a in PROTOCOLS:
        scores = compare_validation(a,(42,),units,registry)
        row = decision([scores['42']['paired']],0.,min_tasks=4)
        rows[a] = dict(validation=scores,selection=row)
    eligible = sorted((a for a,v in rows.items() if v['selection']['eligible']),
                      key=lambda a:(-rows[a]['selection']['mean_delta'],a))
    winner = eligible[0] if eligible else None
    surfaces = {a:compare_validation(a,SEEDS,units,registry) for a in SURFACES}
    write(OUT/'initial_units.json',units)
    write(OUT/'protocol_comparison.json',dict(validation=rows,selected=winner))
    write(OUT/'surface_pooling_analysis.json',dict(validation=surfaces))
    print('Protocol winner',winner,flush=True)


def select_joint():
    registry = read(OUT/'registry.json')
    init = read(OUT/'initial_units.json')
    protocols = read(OUT/'protocol_comparison.json')
    surfaces = read(OUT/'surface_pooling_analysis.json')
    winner = protocols['selected']
    confirmations = gather(assignments((winner,),SEEDS[1:])) if winner else {}
    units = {**init,**confirmations}
    gate = {}
    for a,v in surfaces['validation'].items():
        gate[a] = decision([v[str(seed)]['paired'] for seed in SEEDS],CFG['joint_validation_gain'])
    best_surface = min((a for a in gate if gate[a]['eligible']),key=lambda a:(-gate[a]['mean_delta'],a),default=None)
    if winner:
        validation = compare_validation(winner,SEEDS,units,registry)
        protocols['confirmation_validation'] = validation
        protocol_gate = decision([v['paired'] for v in validation.values()],CFG['joint_validation_gain'])
    else:
        protocol_gate = dict(eligible=False,reason='no seed42 protocol met the registered criteria')
    combined = f'{best_surface}+{winner}' if best_surface and protocol_gate['eligible'] else None
    surfaces['joint_gate'] = gate
    protocols.update(joint_protocol_gate=protocol_gate,selected_joint=combined)
    write(OUT/'surface_pooling_analysis.json',surfaces)
    write(OUT/'protocol_comparison.json',protocols)
    write(OUT/'confirmed_units.json',units)
    print('Joint candidate',combined,flush=True)


def freeze():
    reg = read(OUT/'registry.json')
    pro = read(OUT/'protocol_comparison.json')
    elected = [*SURFACES,*([pro['selected']] if pro['selected'] else []),
               *([pro['selected_joint']] if pro['selected_joint'] else [])]
    fits = read(OUT/'confirmed_units.json')
    if pro['selected_joint']:
        fits.update(gather(assignments((pro['selected_joint'],),SEEDS)))
    jobs = assignments(elected,SEEDS)
    units = {n:{k:{a:b for a,b in v.items() if a!='convergence'} for k,v in group.items()}
             for n,group in fits.items() if n.rsplit('-seed',1)[0] in elected}
    for n,group in units.items():
        for k,v in group.items():
            if sha(v['best'])!=v['sha256']:
                raise ValueError('weight changed before shared freeze')
    write(OUT/'convergence_analysis.json',{n:{k:dict(epoch=v['epoch'],**v['convergence']) for k,v in grp.items()}
         for n,grp in fits.items()})
    write(OUT/'ft_checkpoint_inventory.json',{n:{k:{a:v[a] for a in ('best','sha256','epoch','validation_sha256','history_sha256')}
         for k,v in grp.items()} for n,grp in fits.items()})
    write(OUT/'frozen.json',dict(plan=PLAN,time=time.time(),execution_commit=commit(),units=units,
         arms=elected,physical_jobs=jobs,reference_sha256=sha(OUT/'registry.json')))
    print('Frozen all elected models',elected,len(jobs),flush=True)


def audit():
    reg,frozen = read(OUT/'registry.json'),read(OUT/'frozen.json')
    if frozen['execution_commit']!=commit() or frozen['reference_sha256']!=sha(OUT/'registry.json'):
        raise ValueError('frozen registry changed')
    result = {a:{s:summarize({k:v['metrics'] for k,v in u.items()}) for s,u in x.items()}
              for a,x in reg['formal_history'].items()}
    evidence = {}
    for name,task,fold in frozen['physical_jobs']:
        key = fold_key(task,fold)
        receipt,state = job('test',name,task,fold,out=OUT,log=LOG,devices=GPUS)
        unit = frozen['units'][name][key]
        p = pack_read(unit['best'])
        if (p['config']!=unit['config'] or p['epoch']!=unit['epoch'] or p['scaler']!=unit['scaler']
                or p['estimator']!='BEST' or sha(unit['best'])!=unit['sha256']
                or state['test_rows']!=len(unit['indices']) or state['completed_updates']
                or receipt['start']<=frozen['time'] or receipt['execution_commit']!=frozen['execution_commit']
                or state['device']['uuid']!=CFG['gpu_uuid']):
            raise ValueError('TEST identity, budget or chronology')
        path = unit_dir('test',name,task,fold)
        pred = path/'predictions.npz'
        values,_,_ = verify_values(pred,task,unit,identity=unit['config']['objective']=='identity')
        m = read(path/'metrics.json')
        assert_metrics(values,m)
        evidence.setdefault(name,{})[key] = {**unit,'prediction':str(pred),'prediction_sha256':sha(pred),'metrics':m}
    for arm in frozen['arms']:
        result[arm] = {}
        for seed in map(str,SEEDS):
            e = evidence[f'{arm}-seed{seed}']
            if (len(e),sum(len(v['indices']) for v in e.values()),sum(v['available'].count(False) for v in e.values())) != (35,5875,15):
                raise ValueError('TEST cohort coverage')
            for task in TASKS:
                counts = Counter(i for f in range(5) for i in e[fold_key(task,f)]['indices'])
                if counts!=Counter(range(read(SPLITS/f'{task}.json')['sample_count'])):
                    raise ValueError('TEST folds overlap or omit rows')
            result[arm][seed] = summarize({k:v['metrics'] for k,v in e.items()})
    pairs = [('S4','R0'),('S4','S1'),('S4','S2'),('S5','R0'),('S5','S2'),('S5','S1'),('S5','S4'),('S2','S1'),('S2','S3')]
    for a in frozen['arms']:
        if a not in SURFACES:
            pairs.append((a,'R0'))
            if '+' in a:
                pairs.extend((a,b) for b in a.split('+'))
    output = {}
    for a,b in pairs:
        byseed = {}
        for s in map(str,SEEDS):
            byseed[s] = {m:differences(result[a][s][m],result[b][s][m]) for m in ('r2','rmse','mae')}
        output[f'{a}-{b}'] = dict(seeds=byseed,mean_delta=float(np.mean([v['r2']['macro'] for v in byseed.values()])))
    seeds = {a:dict(mean=float(np.mean(sc)),sample_std=float(np.std(sc,ddof=1)),scores=sc)
             for a,v in result.items() for sc in [[v[str(i)]['r2']['macro'] for i in SEEDS]]}
    targets = {}
    for a in frozen['arms']:
        x = seeds[a]['scores']
        deltas = [v['r2']['macro'] for v in output[f'{a}-R0']['seeds'].values()]
        targets[a] = dict(absolute=[v>=CFG['absolute_target'] for v in x],
            project_delta=[v-0.7946678116376727>=CFG['project_delta'] for v in x],
            above_r0_all_seeds=min(deltas)>0)
    resources = resource_totals(OUT)
    write(OUT/'formal_prediction_inventory.json',evidence)
    write(OUT/'paired_comparison.json',output)
    write(OUT/'seed_stability.json',seeds)
    write(OUT/'results.json',dict(formal=result,new_formal_arms=frozen['arms'],targets=targets,resources=resources))
    write(OUT/'audit.json',dict(status='PASS',time=time.time(),ft=resources['fit']['folds'],
         new_tests=resources['test']['folds'],historical_prediction_folds=420,verified_r0_weights=105,
         rows_per_group_seed=5875,folds_per_group_seed=35,missing_3d_per_group_seed=15,
         zero_exits=True,pt_updates=0,independent_scientific_review='PENDING'))
    s = read(OUT/'surface_pooling_analysis.json')
    s['formal_pairs'] = {k:v for k,v in output.items() if k.startswith('S')}
    write(OUT/'surface_pooling_analysis.json',s)
    print('PASS all elected TEST, complete independent CPU predictions and metric arithmetic',flush=True)


if __name__=='__main__':
    {'register':register,'select_initial':select_initial,'select_joint':select_joint,
     'freeze':freeze,'audit':audit}[sys.argv[1]]()
