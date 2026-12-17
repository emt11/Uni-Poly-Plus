"""One-shot serial handoff. No workers, retries, scores or device allocation here."""
from collections import Counter
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

from scripts.chainmap_common import (ADMIT, ARMS, CACHE, LOG, OUT, PLAN, ROOT, SEEDS,
    append, headroom, iso, protected, read_json, require, sha256, write)
from scripts.chainmap_stages import unit, units

HERE = OUT/'handoff-02c'
TRAIN = 'r1-02c'
INTERRUPTED = {'r1-02b--'+name for name in (
    'P-242','fit-42-42-egc-3','fit-42-42-egc-4','fit-42-43-egc-0')}
SOLVE = 'r1-03'
TEST = 'r1-04'


def ready():
    protected()
    require(time.time() < ADMIT and not (OUT/'STOP').exists(), 'handoff stopped')


def receipt(path, expected):
    require(path.resolve() == path and sha256(path) == expected, f'changed input {path}')
    return read_json(path)


def completed(status, end, code, rev, phase, jobs):
    require(code == 0 and status == end and not status['active'] and
            (status['plan'],status['revision'],status['stage'],status['status']) ==
            (PLAN,rev,phase,'PHASE_COMPLETE'), 'phase incomplete')
    require(all(v['exit'] is not None for v in jobs.values()), 'unreconciled job')
    errors = sorted(k for k,v in jobs.items() if v['exit'])
    reviewed = {'r1-02--suite-base'}
    if INTERRUPTED.intersection(jobs):
        for key in INTERRUPTED:
            old = jobs.get(key,{})
            retry = jobs.get(key.replace('r1-02b--','r1-02c--'),{})
            require(old.get('exit') == 'UNKNOWN_REBOOT' and old.get('end_is_reconciliation')
                    and old.get('actual_exit') is None and retry.get('exit') == 0
                    and old['name'] == retry['name'] == key.split('--')[1]
                    and old['cmd'] == retry['cmd'] and old['end_time'] < retry['time'],
                    'unresolved interrupted unit '+key)
        reviewed |= INTERRUPTED
    require(errors == sorted(status['failed']) == sorted(reviewed) and
            jobs['r1-02a--suite-base']['exit'] == 0, 'unreviewed failure')
    ok = [v['name'] for v in jobs.values() if v['exit'] == 0]
    require(len(ok) == len(set(ok)) == status['completed'], 'completion inventory')
    return set(ok)


def provenance(jobs, ref):
    audit = {}
    for rev in sorted({k.split('--',1)[0] for k in jobs}):
        base = OUT/'control'/rev
        src = read_json(base/'start.json')
        end = read_json(base/'end.json')
        require(src['plan'] == end['plan'] == PLAN and src['revision'] == end['revision'] == rev and
                src['head'] == ref['head'] and src['pid'] == end['pid'] and
                src['sha'] == sha256(base/'source.zip'), 'source receipt '+rev)
        with zipfile.ZipFile(base/'source.zip') as archive:
            for name,sha in {**src['files'],'CURRENT_PLAN.md':src['plan_sha']}.items():
                require(hashlib.sha256(archive.read(name)).hexdigest() == sha, 'snapshot '+name)
        names = []
        for k,v in jobs.items():
            if not k.startswith(rev+'--'):
                continue
            module = v['cmd'][4]
            require(v['key'] == k and v['cwd'] == str(ROOT) and v['cmd'][0] == src['exec'] and
                    src['utc'] <= v['start'] <= v['end'] <= end['utc'] and
                    (module == 'pytest' or module.replace('.','/')+'.py' in src['files']) and
                    Path(v['log']) == LOG/(k+'.log') and Path(v['log']).is_file(), 'job '+k)
            names.append(k)
        audit[rev] = dict(sha=src['sha'],jobs=len(names),pid=src['pid'])
    return audit


def physical():
    counts = Counter()
    manifests = {}
    for kind,file in [('geometry','features.npz'),('field','raw.npz')]:
        folder = CACHE/kind
        inv = read_json(folder/'manifest.json')
        require(len(inv['entries']) == 3646 and inv['plan'] == PLAN, 'physical inventory')
        manifests[kind] = sha256(folder/'manifest.json')
        for i,(key,item) in enumerate(inv['entries'].items()):
            if i % 128 == 0:
                ready()
                while not headroom():
                    time.sleep(3)
                    ready()
            sub = folder/key
            done = receipt(sub/'done.json',item['receipt'])
            require(key == item['key'] == done['key'] and sha256(sub/file) == done['sha256'], 'physical source')
            if kind == 'field':
                calls = [json.loads(s) for s in (sub/'calls.jsonl').read_text().splitlines()]
                require(done['attempted'] == item['used'] == 7 and
                        [(r['call'],r['event']) for r in calls] ==
                        [(a,b) for a in range(7) for b in ('start','return')], 'field call count')
                counts['field'] += len(calls)//2
                continue
            require(item['used'] == 2 and done['S']['pose_count'] == 96, 'geometry scope')
            counts['poses'] += done['S']['pose_count']
            records = {p:receipt(sub/p,s) for p,s in done['sources'].items()}
            require(records['surface_claim.json']['key'] == key, 'pose claim')
            for n in (1,2):
                row = records[f'slot{n}.json']
                claim = records[f'claim{n}.json']
                require(row['key'] == claim['key'] == key and row['slot'] == claim['slot'] == n, 'slot identity')
                r = row['record']
                valid = r['outcome'] == 'valid'
                attempts = (4*r['selected_round']+r['selected_candidate']+1 if valid
                            else r['ledger']['candidate_attempts'])
                require(1 <= attempts <= 8, 'candidate attempts')
                counts['searches'] += 1
                counts['attempts'] += attempts
                counts[r['outcome']] += 1
        require(counts['searches' if kind == 'geometry' else 'field'] == inv['used'], 'charge mismatch')
    require(counts == dict(poses=350016,searches=7292,attempts=7294,valid=7291,TIMEOUT=1,field=25522),
            'physical budget drift')
    return dict(counts=counts,manifests=manifests)


def freeze_check(grid):
    signed = read_json(OUT/'registered.json')
    reg = receipt(OUT/'registration.json',signed['sha256'])
    seal = read_json(OUT/'seal.json')
    frozen = receipt(OUT/'frozen.json',seal['sha256'])
    require(seal['registration'] == frozen['registration'] == signed['sha256'] and
            seal['plan'] == frozen['plan'] == reg['plan'] == PLAN and
            signed['time'] < frozen['time'] <= seal['time'] and
            set(frozen['units']) == set(reg['units']) == grid and
            (seal['n'],seal['rows']) == (1470,246750), 'freeze inventory')
    for uid,record in frozen['units'].items():
        require(set(record['sha']) == set(ARMS) and
                record['test_keys'] == reg['units'][uid]['test_keys'], 'frozen entries')
    return seal


def check(rev,phase):
    ready()
    with (OUT/'controller.lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        jobs = read_json(OUT/'jobs.json')
        ok = completed(read_json(OUT/'status.json'),read_json(OUT/'control'/rev/'end.json'),
                       int((LOG/(rev+'.controller.exit')).read_text()),rev,phase,jobs)
        ref = read_json(OUT/'control'/TRAIN/'start.json')
        for path,sha in ref['files'].items():
            if path.startswith(('scripts/','src/')):
                require(sha256(ROOT/path) == sha, 'source drift '+path)
        audit = provenance(jobs,ref)
        b = OUT/'recovery-02c'
        incident = receipt(b/'incident.json',jobs[next(iter(INTERRUPTED))]['incident'])
        original = receipt(b/'prior-jobs.json',incident['original_jobs'])
        require(set(incident['work']) == INTERRUPTED and sha256(b/'prior-events.jsonl') == incident['original_events'],
                'interrupted inventory')
        for key in INTERRUPTED:
            folder = OUT/'failures'/key
            evidence = read_json(folder/'receipt.json')
            require(evidence['prior'] == jobs[key] and original[key]['exit'] is None
                    and original[key]['pid'] == jobs[key]['pid'] and jobs[key]['incident'] == sha256(b/'incident.json')
                    and jobs[key]['full_charge'] == incident['work'][key]['charge'], 'interruption ledger')
            for path, digest in evidence['files'].items():
                require(sha256(folder/'partial'/path) == digest, 'changed incident evidence')
        training = read_json(OUT/'training.json')
        grid = {unit(x) for x in units()}
        require(len(grid) == 210 and training['units'] == list(map(list,units())) and
                set(training['jobs']) <= ok and {'fit-'+k for k in grid} <= ok, 'parent inventory')
        report = dict(phase=phase,source=audit,jobs=sha256(OUT/'jobs.json'),utc=iso())
        if phase != 'test':
            require(not (OUT/'formal').exists() and not any(k.startswith('test-') for k in ok),
                    'previous formal attempt')
        if phase == 'train':
            require(not any((OUT/name).exists() for name in
                            ['registration.json','registered.json','kernel_audit.json','solve','frozen.json','seal.json']),
                    'previous partial publication')
            order = receipt(CACHE/'order/manifest.json',training['order'])
            require(order['sha256'] == sha256(CACHE/'order/pt.npz') and
                    all(read_json(OUT/'pretrain/O'/str(s)/'sealed.json')['cache'] == order['sha256']
                        for s in SEEDS), 'O source')
            report.update(order=order['sha256'],physical=physical())
        else:
            require({'solve-'+k for k in grid}|{'register','seal','suite-gp'} <= ok, 'unsolved group')
            report['seal'] = freeze_check(grid)
        if phase == 'test':
            require({'test-'+k for k in grid}|{'recompute'} <= ok and
                    all((OUT/p).is_file() for p in ('summary.json','metrics.json','report.md')), 'report missing')
            report['null_W'] = null_check(grid)
        write(HERE/(rev+'.json'),report)
        print(iso(),phase,'verified',len(ok),flush=True)


def null_check(grid):
    grams = read_json(OUT/'kernel_audit.json')['train_grams']
    result = {}
    for task in ('eea','ei','eps','nc'):
        uids = [u for u in grid if u.split('-')[2] == task]
        maximum = 0.
        rows = 0
        for uid in uids:
            base = OUT/'formal'/uid
            with (base/'C/predictions.csv').open() as c, (base/'W/predictions.csv').open() as w:
                for a,b in zip(csv.DictReader(c),csv.DictReader(w),strict=True):
                    delta = abs(float(a.pop('y_pred'))-float(b.pop('y_pred')))
                    require(a.pop('arm') == 'C' and b.pop('arm') == 'W' and a == b, 'paired rows')
                    maximum = max(maximum,delta)
                    rows += 1
        require(len(uids) == 30 and rows > 0, 'null contrast coverage')
        result[task] = dict(folds=len(uids),rows=rows,max_prediction=maximum,
                            max_kernel=max(grams[f'{task}/{f}']['W']['max_abs'] for f in range(5)))
    return result


def advance(stage,rev):
    ready()
    cmd = [sys.executable,'-B','-u','-m','scripts.chainmap_control',stage,rev]
    log = LOG/(rev+'.controller.log')
    exitfile = LOG/(rev+'.controller.exit')
    require(not exitfile.exists() and not (OUT/'control'/rev).exists(), 'revision exists')
    with log.open('x') as out:
        child = subprocess.Popen(cmd,stdout=out,stderr=subprocess.STDOUT)
        append(HERE/'events.jsonl',dict(utc=iso(),pid=child.pid,cmd=cmd,log=str(log)))
        rc = child.wait()
    with exitfile.open('x') as f:
        print(rc,file=f)
    append(HERE/'events.jsonl',dict(utc=iso(),pid=child.pid,exit=rc,revision=rev))
    require(rc == 0, f'{rev} exited {rc}')
    check(rev,stage)


if __name__ == '__main__':
    ready()
    require(os.environ['CUDA_VISIBLE_DEVICES'] == '', 'CPU only')
    HERE.mkdir()
    write(HERE/'start.json',dict(plan=PLAN,utc=iso(),cwd=str(ROOT),pid=os.getpid(),
          pane=os.environ['TMUX_PANE'],sha=sha256(Path(__file__)),argv=sys.argv,exec=sys.executable))
    require(read_json(OUT/'recovery-02c/reconciled.json')['jobs'] == sha256(OUT/'jobs.json'), 'stale recovery')
    advance('train',TRAIN)
    advance('solve',SOLVE)
    advance('test',TEST)
    write(HERE/'end.json',dict(utc=iso(),result='recomputed',independent_review='PENDING'))
