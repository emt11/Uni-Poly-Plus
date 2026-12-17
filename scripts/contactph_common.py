"""Fixed scope and provenance for the nested-length and typed H1 experiment."""
from datetime import datetime
from itertools import product
import os
from pathlib import Path
import time

from scripts.chainmap_common import (GPU, SEEDS, TUNES, TASKS, FOLDS, ROOT, CACHE as PRIOR,
    OUT as SOURCE, append, digest, headroom, host, iso, read_json, require, sha256, write)

NAME = 'ua3d_contactph_20261217/r1'
PLAN = 'UA3D-CONTACTPH-20261217/r1'
OUT, LOG, CACHE = (ROOT / kind / NAME for kind in ('results', 'logs', 'Data'))
ADMIT, STOP = (datetime.fromisoformat('2026-12-18T00:'+hm+':00+00:00').timestamp() for hm in ('10','35'))
ARMS = ('B','C','S','H','J','L3','L5','L7','AREA','NORM','SAME','CROSS')
PAIRS = ('J-C','J-B','S-C','H-C','J-S','J-H','L3-J','L5-J','L7-J','NORM-AREA','J-NORM',
         'SAME-S','CROSS-S','J-SAME','J-CROSS','C-B')
GRID = {'-'.join(map(str, row)): row for row in product(SEEDS,TUNES,TASKS,FOLDS)}
FOLDS_TOTAL, ROWS_TOTAL = 2520, 423000
LIMIT = 12_000_000_000
POOL = 14
TEST_FILES = tuple('tests/test_contactph_'+part+'.py' for part in ('surface','topology','pipeline'))
DISPOSABLE = (*TEST_FILES,'scripts/contactph_run.py','scripts/contactph_cleanup.py')
SLOT = 'contactph'
PARENT_SHA = '6390bb285c205183b3ad4e3559a4f1d0c7b904103c99f4e435f95eb6bcb3e411'
PRIOR_SUMMARY = 'e0326c38225d796ee1b94f7157df1c94a6999c8509a812690267f537e17c9b39'


def contract():
    return dict(plan=PLAN, arms=list(ARMS), pairs=list(PAIRS), primary='J', control='C',
                seed_pairs=list(map(list,product(SEEDS,TUNES))), folds=FOLDS_TOTAL, rows=ROWS_TOTAL,
                keys=3654, attempts=3646, max_poses=1050048, lengths=[3,5,7], poses_per_length=96,
                parent_multiplier=.5, pilot=512, steps=40, noise=.08, log_sd=1.6, prior=.92/16,
                mixture=[.875,.0625,.0625], target=.810, gain=.003, base=.804675462276949,
                performance=.010, stability=dict(pt_sd=.003, pt_range=.005, ft_range=.005, task_range=.020))


def local():
    require(all(p.resolve() == p and not p.is_relative_to(ROOT/'data') for p in (CACHE,OUT,LOG)),
            'unsafe output path')
    require(os.environ.get('TMUX') and Path.cwd()==ROOT and not os.environ.get('UNI_POLY_SEED_POLICY'),
            'expected primary tmux worktree and registered seeds')


def live():
    require(time.time() < STOP and not (OUT/'STOP').exists(), 'stop or deadline')


def worker_guard():
    local()
    live()
    require(os.environ.get('CONTACTPH_PLAN') == PLAN and
            int(os.environ['CONTACTPH_PID']) == os.getppid(), 'missing controller')


def job(name):
    rec = read_json(OUT/'jobs.json')[name]
    require(rec['name']==name and rec['exit']==0 and rec['time'] < rec['end_time'], 'unfinished '+name)
    return rec


def checked(path, sha):
    require(path.resolve()==path and path.is_file() and sha256(path)==sha, 'input digest '+str(path))
    return path
