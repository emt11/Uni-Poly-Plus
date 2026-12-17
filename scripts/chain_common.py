"""Shared identity and paths for the registered chain representation experiment."""
import json
from pathlib import Path
from scripts.ph_stability_eval import TASKS, SOURCE, read_json, sha256

ROOT = Path(__file__).resolve().parents[1]
RUN = 'ua3d_chain_20261212/r1'
OUT, LOG = ROOT/'results'/RUN, ROOT/'logs'/RUN
CACHE = ROOT/'results/ua3d_path_degree_20261124/r1/inputs'
TRIMER = ROOT/'results/ua3d_chainwindow_20261211/trimer_only'
SEEDS = (42, 142, 242, 342)
ARMS = ('P', 'S', 'M', 'D', 'G', 'FM', 'FD')
PARENTS = ('R', 'B42', 'B142', 'B242')
GROUPS = [(a, s) for s in SEEDS for a in ARMS + (PARENTS if s == 42 else ())]
PT = [(a, s) for s in SEEDS for a in ('MASK', 'GEO')]


def write(path, value):
    with path.open('x') as handle:
        json.dump(value, handle, allow_nan=False, indent=1)
        handle.write('\n')


def require(condition, msg):
    if not condition:
        raise ValueError(msg)
