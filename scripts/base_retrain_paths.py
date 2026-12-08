"""Locate BASE workers and evidence for the historical run or an isolated new run."""
from src.training import seed_policy
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = os.environ.get('UNI_BASE_RUN_ID', '')
if RUN_ID and not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', RUN_ID):
    raise ValueError('invalid standalone BASE run identifier')
REL = Path('ua3d_base_standalone_global42' if seed_policy.ordinary() else 'ua3d_base_standalone') / RUN_ID if RUN_ID else Path('ua3d_base_retrain_20261125/r1')
OUT, LOG = ROOT / 'results' / REL, ROOT / 'logs' / REL
