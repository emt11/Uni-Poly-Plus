"""Immutable contract and accounting for the registered ADD256 2x2 FT study."""
from datetime import datetime
from itertools import product
import math
import os
from pathlib import Path

from scripts.chainmap_common import (ROOT, SEEDS, TUNES, TASKS, FOLDS, GPU as PRIOR_GPU,
    require, read_json, sha256, digest)

PLAN = 'UA3D-ADD256-FTDRIFT-20261216/r1'
NAME = 'ua3d_add256_ftdrift_20261216/r1'
OUT, LOG, RUNTIME = (ROOT / base / NAME for base in ('results', 'logs', 'Data'))
ADMIT, STOP = (datetime.fromisoformat('2026-12-17T'+hm+':00+00:00').timestamp()
               for hm in ('11:30', '12:00'))
GPU = {0: 'GPU-d57d4b9e-0c37-7854-f08b-7bf43759717c',
       1: 'GPU-c5a42592-e8f2-78f6-c1f9-e3da2a0ea4ec', **PRIOR_GPU}
ARMS = ('F00', 'F10', 'F01', 'F11')
PROBES = (0, 10, 11, 20, 40, 70)
GRID = {'-'.join(map(str, p)): p for p in product(SEEDS, TUNES, TASKS, FOLDS)}
SCHEMA = 'add256-ft-drift-r1'


def protocol():
    return dict(plan=PLAN, schema=SCHEMA, arms=list(ARMS), control='F00', primary='F11',
                epochs=70, head=10, batch=24, probes=list(PROBES), fold_count=840,
                train_rows=31560480, validation_rows=7919520, formal_rows=141000, updates=1344000,
                pt=list(SEEDS), ft=list(TUNES), tasks=list(TASKS), folds=list(FOLDS),
                max_attempts=852, max_updates=1420440, admit=ADMIT, stop=STOP, limit_per_card=3,
                historical_base=.804675462276949, performance=.010, gain=.003, score=.815, floor=.810,
                stability=dict(pt_sd=.003, pt_range=.005, ft_range=.005, task_range=.020))


def checked(path, sha):
    require(path.is_file() and not path.is_symlink() and sha256(path) == sha, f'changed file {path}')
    return path


def safe():
    require(Path.cwd() == ROOT and os.environ.get('TMUX') and
            all(p.resolve() == p and not p.is_relative_to(ROOT/'data') for p in (OUT, LOG, RUNTIME)),
            'invalid runtime or symlink')


def placement(splits):
    """Greedy assignment by training steps. All four arms and TEST stay on this card."""
    jobs, load = {}, dict.fromkeys(GPU, 0)
    def cost(k):
        _, _, t, f = GRID[k]
        return 70 * math.ceil(len(splits[f'{t}/{f}']['train']) / 24)
    for uid in sorted(GRID, key=lambda k: -cost(k)):
        i = min(load, key=load.get)
        jobs[uid] = dict(gpu=i, steps=cost(uid))
        load[i] += cost(uid)
    require(sum(load.values())*4 == 1344000 and max(x['steps'] for x in jobs.values()) <= 6370,
            'planned updates')
    return jobs


def charge(jobs):
    fit = [j for j in jobs.values() if j['mode'] == 'fit']
    test = [j['uid'] for j in jobs.values() if j['mode'] == 'test']
    require(len(test) == len(set(test)) <= 210, 'TEST retry prohibited')
    n = sum(j['steps'] for j in fit)
    require(len(fit) <= 852 and n <= 1420440 and all(0 < j['steps'] <= 6370 for j in fit),
            'FT budget exceeded')
    return dict(fit_attempts=len(fit), reserved_updates=n, test_attempts=len(test))


def success(jobs, name):
    found = [j for j in jobs.values() if j['name'] == name and j['exit'] == 0]
    require(len(found) == 1, f'missing or repeated completion {name}')
    job = found[0]
    require(job['time'] < job['end_time'] and job['cwd'] == str(ROOT) and
            Path(job['log']).parent == LOG and job['plan'] == PLAN, 'process identity')
    if job['gpu'] is not None:
        ctx = read_json(OUT/'contexts'/(job['key']+'.json'))
        require(ctx['pid'] == job['pid'] and ctx['slot'] == job['slot'] and
                GPU[job['gpu']] == job['uuid'] == ctx['uuid'] and
                ctx['start_tick'] == job['start_tick'] and ctx['deterministic'], 'context identity')
    return job


def registered():
    rec = read_json(OUT/'registered.json')
    data = read_json(checked(OUT/'registration.json', rec['sha256']))
    require(data['protocol'] == protocol() and data['units'].keys() == GRID.keys(),
            'unregistered experiment')
    # The r1 receipt is immutable. Only logging and this binding changed before the first epoch.
    repair = read_json(OUT/'control/r1/recovery.json')
    require(repair['registration'] == rec['sha256'] and repair['revision']=='r2' and
            set(repair['changes'])=={'scripts/ft_drift_train.py','scripts/ft_drift_common.py'},
            'unqualified repair')
    for name,change in repair['changes'].items():
        require(data['code'][name]==change['before'], 'unknown initial source')
        checked(ROOT/name,change['after'])
        data['code'][name] = change['after']
    return data, rec['sha256']


def verify_freeze(frozen, seal, signature, job):
    require(frozen['plan'] == seal['plan'] == PLAN and
            frozen['registration'] == seal['registration'] == signature and
            frozen['units'].keys() == GRID.keys() and seal['count'] == 840 and seal['rows'] == 141000
            and job['exit'] == 0 and job['name'] == 'seal' and
            job['time'] <= frozen['time'] <= seal['time'] <= job['end_time'] and
            all(set(x['arms']) == set(ARMS) for x in frozen['units'].values()), 'incomplete global seal')


def sealed(signature, jobs):
    seal = read_json(OUT/'seal.json')
    frozen = read_json(checked(OUT/'frozen.json', seal['sha256']))
    verify_freeze(frozen, seal, signature, success(jobs, 'seal'))
    return frozen, seal


def fit_name(uid, a):
    require(uid in GRID and a in ARMS, 'unknown FT arm')
    return f'fit-{uid}-{a}'


def folder_for(job):
    require(job['name'] == (fit_name(job['uid'], job['arm']) if job['mode'] == 'fit'
                            else 'test-'+job['uid']) and job['uid'] in GRID, 'invalid job name')
    return OUT/job['mode']/job['key']


def lockstep(entries):
    require(set(entries) == set(ARMS), 'unmatched arms')
    require(len({digest(e['matched']) for e in entries.values()}) == 1, 'mismatched pairing or RNG')
    for a, b in (('F00', 'F01'), ('F10', 'F11')):
        require(entries[a]['head'] == entries[b]['head'], 'different same-stage results')


def start_tick(pid):
    return int(Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19])
