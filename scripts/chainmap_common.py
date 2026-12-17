"""Immutable identity and fail-closed file helpers for UA3D-CHAINMAP."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from datetime import datetime, timezone

from scripts.ph_stability_eval import TASKS, FOLDS, SOURCE, SPLITS, sha256, read_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = 'UA3D-CHAINMAP-20261215/r1'
NAME = 'ua3d_chainmap_20261215/r1'
CACHE, OUT, LOG = (ROOT / kind / NAME for kind in ('Data','results','logs'))
DOWN = ROOT / SOURCE
SPLIT = ROOT / SPLITS
PI = DOWN.parent / 'pi1m_direct_01.staging'
PT = CACHE / 'pt_templates'
FT = CACHE / 'inputs'
SEEDS = (42,142,242)
TUNES = (42,43)
ARMS = ('P','D','C','W','H','S','J')
GPU = {2: 'GPU-31456dd5-a421-142b-644b-7a80f482dfb9', 3: 'GPU-665c4372-2ad2-31f1-7b34-8ec763ef6b38'}
ADMIT, STOP = (datetime.fromisoformat('2026-12-16T22:'+hm+':00+00:00').timestamp() for hm in ('41','56'))


def require(condition, what):
    if not condition:
        raise ValueError(what)


def iso():
    return datetime.now(timezone.utc).isoformat()


def encode(data):
    return json.dumps(data, separators=(',', ':'), sort_keys=True, allow_nan=False, ensure_ascii=False)


def digest(data):
    return hashlib.sha256(encode(data).encode()).hexdigest()


def write(path, value, *, replace=False):
    line = encode(value)+'\n'
    tmp = path.with_name('.'+path.name+f'.{os.getpid()}.pending')
    with tmp.open('x') as handle:
        handle.write(line)
    if replace:
        os.replace(tmp, path)
    else:
        os.link(tmp, path)
        tmp.unlink()


def append(path, record):
    with path.open('a') as handle:
        handle.write(encode(record)+'\n')


def host():
    ram = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                   if line.startswith('MemAvailable:')))*1024
    io = float(Path('/proc/pressure/io').read_text().split('full avg10=')[1].split()[0])
    return dict(time=time.time(),ram=ram,io=io,cpu=os.getloadavg()[0]/len(os.sched_getaffinity(0)),
                disk=shutil.disk_usage(ROOT).free)


def headroom(s=None):
    s = s or host()
    return s['ram'] >= 48*2**30 and s['io'] <= 8 and s['cpu'] <= .75 and s['disk'] >= 120*2**30


def protected():
    for path in (CACHE, OUT, LOG):
        require(path.resolve()==path and not path.is_relative_to(ROOT/'data'), f'unsafe output path {path}')
    require(Path.cwd()==ROOT and os.environ.get('TMUX') and os.environ.get('CHAINMAP_ID')==PLAN,
            'not a registered tmux worker')
    require(time.time()<STOP,'deadline')
