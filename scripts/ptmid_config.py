"""Configuration shared by the serial PTMID launcher, controller, and workers."""
import json
import os
from pathlib import Path


def load_config(root):
    revision = os.environ.get('UA3D_PTMID_REVISION', 'r1')
    if revision not in ('r1', 'r2'):
        raise ValueError('unsupported PTMID revision')
    return json.loads((Path(root)/f'configs/ua3d_base_ptmid_{revision}_gpu0.json').read_text())
