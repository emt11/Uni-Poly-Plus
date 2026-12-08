"""Record a real synthetic-check child exit separately from its seven-case report."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys


def paths(root):
    revision = os.environ.get('UNI_OPT_PT_CHECK_REVISION', 'r1')
    if not re.fullmatch(r'r[1-9][0-9]*', revision):
        raise ValueError('expected a positive receipt revision, such as r1')
    folder = root / 'logs/ua3d_pt_replica_check' / revision
    return folder/'report.json', folder/'check.exit'


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    root = Path(__file__).resolve().parents[1]
    report, receipt = paths(root)
    report.parent.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, '-B', '-u', '-m', 'scripts.check_pt_replicas', str(report)]
    sources = ('scripts/check_pt_replicas.py', 'scripts/opt_pt_replicas.py',
               'scripts/opt_pt_parallel.py', 'scripts/opt_pt_objectives.py',
               'scripts/opt_compact.py', 'src/modules/compact_attention.py')
    evidence = dict(command=command, cwd=str(root), registered_training_updates=0,
                    source_sha256={name: hashlib.sha256((root/name).read_bytes()).hexdigest()
                                   for name in sources})
    with (report.parent/'command.json').open('x') as record:
        json.dump(evidence, record, indent=2)
    with (report.parent/'check.log').open('x') as log:
        result = subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT)
    with receipt.open('x') as f:
        f.write(f'{result.returncode}\n')
    raise SystemExit(result.returncode)
