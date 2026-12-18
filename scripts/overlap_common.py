"""Identity, receipts and immutable inputs for the overlap campaign."""
import csv
import hashlib
import os
from scripts.chainmap_common import (CACHE as C, OUT as R, ROOT, DOWN, FT, TASKS,
    read_json as read, write, append, sha256, digest, iso, host, headroom, require)

OUT, DATA, LOG = (ROOT/d/'ua3d_overlap/r1' for d in ('results','Data','logs'))
B, BD = (ROOT/d/'ua3d_contactph_20261217/r1' for d in ('results','Data'))
CONFIG = ROOT/'configs/overlap_r1.json'
CFG = read(CONFIG)
ARMS = CFG['arms']


def checked(path, expected):
    require(path.resolve()==path and sha256(path)==expected, str(path))
    return path


def salted(salt, key):
    return hashlib.sha256((salt+key).encode()).hexdigest()


def table(name, rows, columns=None):
    with (OUT/name).open('x', newline='') as f:
        writer = csv.DictWriter(f,fieldnames=columns or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sources():
    paths=[CONFIG, ROOT/'AGENTS.md', OUT/'protocol.md', OUT/'preflight.json', OUT/'environment.json']
    for d,pattern in [('scripts','*.py'),('src','*.py'),('tests','test_overlap*.py')]:
        paths.extend((ROOT/d).rglob(pattern))
    return {str(p.relative_to(ROOT)):sha256(p) for p in paths}


def registered():
    marker=read(OUT/'registered.json')
    reg=read(checked(OUT/'registration.json',marker['sha256']))
    require(reg['sources']==sources() and reg['config']==CFG,'registered code or configuration changed')
    return reg,marker['sha256']


def guard():
    require(os.getenv('TMUX') and os.getcwd()==str(ROOT) and
            all(p.resolve()==p for p in (OUT,DATA,LOG)) and
            os.environ['OPENBLAS_NUM_THREADS']==os.environ['OMP_NUM_THREADS']=='1','worker environment')
