"""Future replays keep structural and target-bearing audits in separate processes."""
import json
import os
from pathlib import Path
import sys

from scripts import spsn_prepare as prepare


def test_unchanged_structure_rows():
    project = Path(os.environ.get('PROJECT_ROOT', '/root/workspace/Uni-Poly-Plus-master'))
    actual = prepare.structure_rows(project)
    frozen = prepare.read(project/'results/ua3d_spsn_20261211/r1/input_r2/manifest.json')
    assert sum(len(rows) for rows in actual.values()) == 5875
    assert json.loads(json.dumps(actual)) == frozen['tasks']


def test_entrypoint_separation(tmp_path,monkeypatch):
    called = []
    monkeypatch.setattr(prepare,'topology_phase',lambda args:called.append('structure'))
    monkeypatch.setattr(prepare,'task_phase',lambda args:called.append('labels'))
    for mode in ('audit','materialize','tasks'):
        monkeypatch.setattr(sys,'argv',['prepare',mode,'--out',str(tmp_path/mode),
                                        '--project',str(tmp_path)])
        prepare.main()
    assert called == ['structure','structure','labels']
