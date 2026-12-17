"""Fixed four-factor experiment. Registration predates the preceding run's TEST."""
from datetime import datetime
import os
from pathlib import Path
import time

from scripts.chainmap_common import (GPU, SEEDS, TUNES, TASKS, FOLDS, ROOT, CACHE as PRIOR,
    OUT as SOURCE, append, digest, headroom, host, iso, read_json, require, sha256, write)
from scripts.contactph_common import (PARENT_SHA, PRIOR_SUMMARY, GRID, checked,
    OUT as CONTACT, CACHE as CONTACT_DATA)

NAME = 'ua3d_tdrph_20261217/r1'
PLAN = 'UA3D-TDRPH-20261217/r1'
OUT,LOG,CACHE = (ROOT/k/NAME for k in ('results','logs','Data'))
ADMIT,STOP = (datetime.fromisoformat('2026-12-18T01:'+mm+':00+00:00').timestamp() for mm in ('25','50'))
CONTACT_SHA = 'e961c04b73c4a19e6e5b4f5670a093d65bde5ceb289520dd092db5adaa07ec6b'
PREREG_SHA = 'ebfd72ff49c56cf0e739b875db4732ad2834cc4bb5693d297d2ee357d1d638e1'
ENTRY_SHA = '0f520f00e39344c5fb46027b25c58a42ea1fa8260dde2f4b40c251886dd550c2'
LIMIT = 16_000_000_000
POOL = 14
N_AUDIT = 128
TEST_FILES = tuple('tests/test_tdrph_'+p+'.py' for p in ('mesh','h0','branches','pipeline'))
DISPOSABLE = (*TEST_FILES,'scripts/tdrph_run.py','scripts/tdrph_cleanup.py')
FACTORS = 'TWHS'
FACTORIAL = tuple(f'F{i:04b}' for i in range(16))
SUPPLEMENT = ('K','TO','TB','TD','TR','TQ','TX','WP','HV','HJ','SZ','SC','SA','SN')
ARMS = FACTORIAL+SUPPLEMENT
MAIN,CONTROL = 'F1111','F0000'
EDGES = tuple(f'{FACTORIAL[i|bit]}-{FACTORIAL[i]}' for bit in (8,4,2,1)
              for i in range(16) if not i&bit)
PAIRS = ('F1111-F0000','F1111-K','F0000-K',*EDGES,
         'F0000-TO','TB-TO','TD-TB','TR-TD','F0000-TB','F1000-TR','F1000-TQ','F1000-TX',
         'F0000-WP','F0100-WP','HJ-HV','F0000-HJ','F0010-HJ',
         'SC-SZ','SA-SC','SN-SA','F0001-SN','F0000-SZ')
FOLDS_TOTAL,ROWS_TOTAL = 6300,1057500


def contract():
    return dict(plan=PLAN,primary=MAIN,control=CONTROL,factors=FACTORS,arms=list(ARMS),pairs=list(PAIRS),
                seed_pairs=[[s,ft] for s in SEEDS for ft in TUNES],folds=FOLDS_TOTAL,rows=ROWS_TOTAL,
                keys=3654,geometry=3646,contact_sha=CONTACT_SHA,prereg=PREREG_SHA,
                resolution=.50,probe=1.4,refinement=.35,probe_check=1.35,levels=8,audit_keys=N_AUDIT,
                parent_multiplier=.5,pilot=512,steps=40,noise=.08,log_sd=1.6,prior=.92/16,
                mixture=[.875,.125],target=.810,gain=.003,base=.804675462276949,performance=.010,
                stability=dict(pt_sd=.003,pt_range=.005,ft_range=.005,task_range=.020))


def local():
    require(all(p.resolve()==p and not p.is_relative_to(ROOT/'data') for p in (CACHE,OUT,LOG)),
            'unsafe output path')
    require(os.environ.get('TMUX') and Path.cwd()==ROOT and not os.environ.get('UNI_POLY_SEED_POLICY'),
            'expected primary tmux worktree and registered seeds')


def live():
    require(time.time()<STOP and not (OUT/'STOP').exists(), 'stop or deadline')


def worker_guard():
    local()
    live()
    require(os.environ.get('TDRPH_PLAN')==PLAN and int(os.environ['TDRPH_PID'])==os.getppid(),
            'missing controller')


def job(name):
    rec = read_json(OUT/'jobs.json')[name]
    require(rec['name']==name and rec['exit']==0 and rec['time']<rec['end_time'], 'unfinished '+name)
    return rec


def preregistration():
    entry = read_json(checked(OUT.parent/'preregistration.json',ENTRY_SHA))
    checked(OUT.parent/'preregistered-plan.md',PREREG_SHA)
    require(entry['sha256']==PREREG_SHA and not entry['prior_test_exists'] and
            not entry['prior_frozen'] and entry['previous']['completed']['test']==0
            and entry['plan_time']<=datetime.fromisoformat(entry['utc']).timestamp(),'late registration')
    return entry
