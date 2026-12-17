"""CPU-only tests for signed scheduler retirement, lease continuity, and r2 registration."""
import fcntl
import shlex
import signal
import subprocess
import sys
import time

import pytest

from scripts import ph_stability_multigpu as multi


def wait_file(path):
    for _ in range(100):
        if path.exists() and path.stat().st_size:
            return
        time.sleep(.02)
    pytest.fail(f'no test receipt: {path}')


@pytest.mark.parametrize(('sig', 'expected'), [(signal.SIGHUP, 129), (signal.SIGTERM, 143)])
def test_verified_pid_retirement_preserves_signed_shell_status(tmp_path, sig, expected):
    pidfile, receipt = tmp_path / 'pid', tmp_path / 'exit'
    child = f"import os,time; from pathlib import Path; Path({str(pidfile)!r}).write_text(str(os.getpid())); time.sleep(15)"
    cmd = shlex.join([sys.executable, '-c', child]) + '; echo $? > ' + shlex.quote(str(receipt))
    shell = subprocess.Popen(['/bin/bash','-c',cmd])
    try:
        wait_file(pidfile)
        p = multi.read_process(int(pidfile.read_text()))
        with pytest.raises(subprocess.CalledProcessError):
            multi.retire_process(dict(p, tick=p['tick']-1), sig, receipt, expected)
        assert multi.read_process(p['pid'])['tick'] == p['tick']
        assert multi.retire_process(p, sig, receipt, expected) == expected
        assert shell.wait(timeout=2) == 0
    finally:
        if shell.poll() is None:
            shell.terminate()
            shell.wait(timeout=3)


def test_shared_lease_transfers_without_unowned_dispatch(tmp_path, monkeypatch):
    path = tmp_path / 'global.lock'
    monkeypatch.setattr(multi.base, 'GPU_LOCK', path)
    ready = tmp_path / 'ready'
    code = ("import fcntl,sys;from pathlib import Path;"
            "handle=Path(sys.argv[1]).open('a');fcntl.flock(handle, fcntl.LOCK_EX);"
            "Path(sys.argv[2]).write_text('1');sys.stdin.read()")
    child = subprocess.Popen([sys.executable, '-c', code, str(path), str(ready)], stdin=subprocess.PIPE)
    try:
        wait_file(ready)
        p = multi.read_process(child.pid)
        assert multi.holds_lease(p, path)
        assert not multi.holds_lease(dict(p,tick=p['tick']-1), path)
        with multi.transfer_lease(p) as (fd, admit):
            assert admit()
            child.communicate(timeout=2)
            for _ in range(100):
                if admit():
                    break
                time.sleep(.01)
            assert admit()
            with path.open('a') as other, pytest.raises(BlockingIOError):
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=3)


def test_production_budget_seed_and_fold_placement():
    cohort, inputs = multi.base.load_cohort(multi.ROOT)
    original = multi.base.read_json(multi.LEGACY / multi.reduced.REGISTRY)
    reg = multi.registration(cohort, inputs)
    for field in ('units','budget','input_sha256','comparison_pairs','started','target_cache'):
        assert original[field] == reg[field]
    assert reg['per_gpu_limits'] == {'pt':2, 'ft_or_test':4}
    assigned = reg['placement']
    for job in reg['units']['test']:
        assert assigned[job['id']] == assigned[job['parent_id']]
        peers = [other for other in reg['units']['ft'] if (other['task'], other['fold'])==(job['task'],job['fold'])]
        assert {assigned[other['id']] for other in peers} == {assigned[job['id']]}
