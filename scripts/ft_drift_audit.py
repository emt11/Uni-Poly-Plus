"""Bind source inputs and prove matched FT completion before the global freeze."""
import json
import math
import time

from scripts import chainmap_audit as prior, chainmap_gp as gp, chainmap_network as network
from scripts.chainmap_common import (CACHE, DOWN, FT, SPLIT, OUT as OLD, LOG as OLD_LOG,
    ROOT, SEEDS, TASKS, PLAN as PRIOR_PLAN, read_json, require, sha256, digest, write, iso)
from scripts.ft_drift_common import (GRID, OUT, ARMS, PLAN, PROBES, SCHEMA, GPU, checked, registered,
    folder_for, placement, protocol, charge, success, fit_name, lockstep)
from scripts.order_response import check_pt_keys, validate_info

GRAPH = FT/'graphs.lmdb/data.mdb'


def stamp():
    st = GRAPH.stat()
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns]


def load_pt(seed, signature, pt):
    path = OLD/f'pretrain/P/{seed}/step10000.pt'
    pack = gp.read_weights(path, signature)
    require((pack['plan'], pack['schema'], pack['arm'], pack['seed'], pack['step'], pack['input_sha256'])
            == (PRIOR_PLAN, 'add-response-add256-pt-r1', 'ADD256', seed, 10000, pt)
            and pack['stream']['counters'] == [60000]*3, 'wrong ADD256 PT source')
    return pack


def prerequisites():
    old, signature = gp.registered()
    jobs = read_json(OLD/'jobs.json')
    prior.good(jobs,'recompute')
    summary = read_json(OLD/'summary.json')
    seal = read_json(OLD/'seal.json')
    frozen = read_json(checked(OLD/'frozen.json', seal['sha256']))
    require((OLD_LOG/'r1-04.controller.exit').read_text().strip() == '0'
            and read_json(OLD/'status.json')['status'] == 'PHASE_COMPLETE' and
            prior.endpoints(jobs) == old['endpoints'] and old['plan'] == summary['plan'] == PRIOR_PLAN
            and old['units'].keys() == frozen['units'].keys() == GRID.keys()
            and seal['registration'] == frozen['registration'] == signature
            and (summary['formal_test'], summary['formal_folds'], summary['predictions']) ==
            ('COMPLETE',1470,246750), 'source ledger incomplete')
    table, splits = prior.verify_splits()
    require(set(table) == set(TASKS) and sum(map(len,table.values())) == 5875 and
            sum(not r['available'] for rows in table.values() for r in rows)==15, 'incomplete rows')
    prep = read_json(OLD/'prepare.json')
    pts = {str(s):old['endpoints'][f'P-{s}'] for s in SEEDS}
    for s in SEEDS:
        network.a.validate_ft_state(load_pt(s, pts[str(s)], prep['pt']))
    files = {str(p.relative_to(ROOT)):sha256(p) for p in (CACHE/'rows.json', FT/'metadata.json',
             FT/'rows.json', OLD/'prepare.json', OLD/'inputs.json', OLD/'registered.json',
             OLD/'summary.json', OLD/'metrics.json', ROOT/'SOTA_RESULT.md')}
    return old, table, splits, dict(old=signature, common=files, keys=check_pt_keys(table),
        graph=stamp(), graph_sha=read_json(FT/'metadata.json')['sha256'], source=old['source'],
        pts=pts, pt=prep['pt'], cache=prep['down'])


def register(job):
    jobs = read_json(OUT/'jobs.json')
    success(jobs,'suite')
    require(not any(j['mode'] in ('fit','test') for j in jobs.values()), 'registration too late')
    old, table, splits, source = prerequisites()
    units = placement(splits)
    for uid, (seed, ft, task, fold) in GRID.items():
        row = old['units'][uid]
        split = splits[f'{task}/{fold}']
        rows = table[task]
        validate_info(uid, row, split, rows, old['endpoints'])
        probe = sorted(split['train'], key=lambda i:rows[i]['key'])[:24]
        require(len(probe)==24 and len({r['key'] for r in rows}) == len(rows), 'training probe identity')
        units[uid].update(seed=seed, ft=ft, task=task, fold=fold, **split, probe=probe,
                          scaler=row['parent']['scaler'], test_keys=row['test_keys'],
                          test_identity=row['test_identity'], identity=digest(rows))
    require([sum(len(r[role]) for r in units.values())*4 for role in ('train','validation','test')]
            == [450864,113136,141000], 'workload mismatch')
    start = read_json(OUT/'control'/job['revision']/'start.json')
    write(OUT/'registration.json', dict(protocol=protocol(), utc=iso(), units=units, **source,
          plan_sha=start['plan_sha'], code={p:v for p,v in start['files'].items()
          if p.startswith(('src/','scripts/'))}))
    write(OUT/'registered.json', dict(time=time.time(), sha256=sha256(OUT/'registration.json')))
    print('Registration complete', len(units), source['keys'])


def bind_inputs(reg, info, uid):
    t = info['task']
    require((info['seed'], info['ft'], t, info['fold']) == GRID[uid] and stamp()==reg['graph'],
            'source identity')
    for p in (DOWN/f'{t}.jsonl', SPLIT/f'{t}.json'):
        checked(p, reg['source'][str(p.relative_to(ROOT))])
    for p in (FT/'metadata.json', FT/'rows.json', CACHE/'rows.json'):
        checked(p, reg['common'][str(p.relative_to(ROOT))])
    rows = read_json(FT/'rows.json')[t]
    require(digest(rows)==info['identity'] and digest([rows[i] for i in info['test']])==info['test_identity']
            and [rows[i]['key'] for i in info['test']]==info['test_keys'], 'row binding')
    return rows


def configuration(info, arm, reg, signature):
    cfg = network.parent_config(info['seed'], info['ft'], info['task'], info['fold'])
    cfg.update(plan=PLAN, arm=arm, recipe='A50', registration=signature, cache=reg['cache'],
               pt_sha=reg['pts'][str(info['seed'])], uuid=GPU[info['gpu']], probe=info['probe'],
               head_M=arm[1]=='0', joint_M_ratio=.1 if arm[2]=='1' else 1.)
    return cfg


def expected_lr(arm, epoch):
    if epoch <= 10:
        v = 3e-5 + (3e-4 - 3e-5)*.5*(1+math.cos(math.pi*(epoch-1)/10))
        return {'H':v} if arm[1]=='1' else {'M':v, 'H':v}
    p = .5*(1+math.cos(math.pi*((epoch-11)%10)/10))
    high = 1e-6 + (.001-1e-6)*p
    return dict(N=1e-6+(.0001-1e-6)*p, M=high*(.1 if arm[2]=='1' else 1.), H=high)


def check_trace(trace, diag, steps, arm):
    require([r['epoch'] for r in trace]==list(range(1,71)) and [r['epoch'] for r in diag]==list(PROBES),
            'incomplete history')
    for r in trace:
        lr = expected_lr(arm,r['epoch'])
        require(r['lr'].keys()==lr.keys() and all(math.isclose(r['lr'][k],v,rel_tol=1e-12)
                for k,v in lr.items()) and 0 <= r['clips'] <= steps//70 and
                all(math.isfinite(x) for x in r['metrics'].values()), 'training trace mismatch')
    last = 0
    for d in diag:
        e = d['epoch']
        require(d['steps']==(e-last)*(steps//70) and d['clips']==sum(r['clips'] for r in trace[last:e])
                and all(math.isfinite(x) for x in d['values'].values()), 'diagnostic mismatch')
        last = e
    require(diag[1]['values']['drift_N']==0. and
            (diag[1]['values']['drift_M']==0.) == (arm[1]=='1'), 'head-stage freeze mismatch')
    return min(trace,key=lambda r:r['metrics']['rmse'])


def check_fit(j, info, reg, signature):
    arm = j['arm']
    folder = folder_for(j)
    meta = read_json(folder/'receipt.json')
    state = read_json(checked(folder/'consumption.json', meta['state']))
    trace = [json.loads(x) for x in checked(folder/'history.jsonl',meta['history']).read_text().splitlines()]
    diag = read_json(checked(folder/'diagnostic.json',meta['diagnostic']))
    best = read_json(checked(folder/'best.json',meta['best']))
    cfg = configuration(info, arm, reg, signature)
    require(read_json(checked(folder/'config.json',meta['config']))==cfg==best['config'] and
            state['status']=='COMPLETE' and state['pid']==meta['pid']==j['pid'] and
            state['key']==j['key'] and state['plan']==PLAN and
            j['time'] <= state['started'] < state['ended'] <= meta['time'] <= j['end_time']
            and state['attempted']==state['completed']==j['steps']==info['steps'] and
            state['epochs']==70 and state['test_rows']==0 and state['probes']==6 and
            state['train_rows']==len(info['train'])*70 and state['validation_rows']==len(info['validation'])*70
            and j['gpu']==info['gpu'] and best['scaler']==info['scaler'], 'FT job or budget mismatch')
    winner = check_trace(trace, diag, info['steps'], arm)
    require(best['schema']==SCHEMA and best['estimator']=='BEST' and best['epoch']==winner['epoch']
            and best['validation']==winner['metrics'], 'not earliest strict minimum')
    path = checked(folder/'best.pt', meta['weights'])
    pack = gp.read_weights(path, meta['weights'])
    del pack['state_dict']
    require(pack==best, 'readback identity')
    matched = dict(initial=meta['initial'], start_rng=meta['start_rng'], probe=diag[0],
                   streams=[(r['order'],r['rng']) for r in trace], gpu=j['gpu'], scaler=info['scaler'])
    return dict(matched=matched, head=digest([trace[:10],diag[:2],meta['head']]),
                epoch=best['epoch'], sha=meta['weights'], job=j['key'], receipt=sha256(folder/'receipt.json'))


def seal_all():
    reg, signature = registered()
    jobs = read_json(OUT/'jobs.json')
    success(jobs, 'register')
    require(not any(j['mode']=='test' for j in jobs.values()) and
            sum(j['mode']=='fit' and j['exit']==0 for j in jobs.values())==840, 'invalid freeze time')
    _, _, _, identity = prerequisites()
    require(all(reg[k]==v for k,v in identity.items()), 'source changed')
    gp.current_files(reg['code'])
    frozen = {}
    for uid, info in reg['units'].items():
        entries = {a:check_fit(success(jobs, fit_name(uid,a)),info,reg,signature) for a in ARMS}
        lockstep(entries)
        match = digest(entries['F00']['matched'])
        for e in entries.values():
            del e['matched']
        frozen[uid] = dict(arms=entries, paired=match, test=info['test'], keys=info['test_keys'],
                           test_identity=info['test_identity'], scaler=info['scaler'], gpu=info['gpu'])
    write(OUT/'frozen.json', dict(plan=PLAN, registration=signature, time=time.time(),
          units=frozen, budget=charge(jobs)))
    sha = sha256(OUT/'frozen.json')
    write(OUT/'seal.json', dict(plan=PLAN, registration=signature, count=840, rows=141000,
          sha256=sha, time=time.time()))
    print('Globally frozen', sha)
