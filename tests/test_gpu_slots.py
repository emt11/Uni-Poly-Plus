"""CPU-only checks for the shared physical-GPU reservations."""
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.gpu_slots import reserve

GPU = 'GPU-11111111-2222-3333-4444-555555555555'


def test_pt_and_downstream_limits(tmp_path):
    leases = [reserve(tmp_path,GPU,stage) for stage in ('ft','test','base','ft','pt','pt')]
    assert len({s.name for s in leases})==6
    for stage in ('pt','ft','test','base','probe'):
        assert reserve(tmp_path,GPU,stage) is None
    with reserve(tmp_path,GPU[:-1]+'6','pt') as other:
        assert other.name=='pt-0'
    for lease in leases:
        lease.close()
    with reserve(tmp_path,GPU,'probe'):
        assert reserve(tmp_path,GPU,'pt') is None
        assert reserve(tmp_path,GPU,'test') is None
    with pytest.raises(ValueError):
        reserve(tmp_path,'../bad','ft')


def test_worker_keeps_slot_after_controller_close(tmp_path):
    # Run an actual exec without CUDA or project imports. The child retains the
    # duplicated descriptors even if the controller closes both parent handles.
    a,b = (reserve(tmp_path,GPU,'pt') for _ in range(2))
    child = subprocess.Popen([sys.executable,'-I','-B','-c',
                              'import sys;print("ok",flush=True);sys.stdin.read(1)'],
                             pass_fds=a.fds,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    try:
        assert child.stdout.readline().strip()=='ok'
        a.close()
        assert reserve(tmp_path,GPU,'pt') is None
        child.communicate('x',timeout=10)
        assert child.returncode==0
        with reserve(tmp_path,GPU,'pt') as released:
            assert released.name==a.name
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
        b.close()


def test_both_dispatchers_wait_before_creating_job(tmp_path):
    from scripts.run_spsn import Controller
    from scripts.relative_control import Study
    s = Controller.__new__(Controller)
    t = Study.__new__(Study)
    s.project=t.project=tmp_path
    s.reg=t.reg={'cards':{'0':GPU}}
    t.stage='test'
    with reserve(tmp_path,GPU,'probe'):
        assert not s.launch('ft','unstarted',0,{},[],tmp_path)
        assert not t.launch('H',42,0)
    assert not (tmp_path/'jobs').exists()


def test_failed_spawn_releases(tmp_path,monkeypatch):
    from scripts.run_spsn import Controller
    from scripts.relative_control import Study
    for cls in (Controller,Study):
        obj = cls.__new__(cls)
        obj.project=tmp_path
        obj.reg={'cards':{'0':GPU}}
        obj.stage='ft'
        def boom(*args):
            raise OSError('failed launch')
        monkeypatch.setattr(obj,'_launch',boom)
        with pytest.raises(OSError,match='failed launch'):
            if cls is Study:
                obj.launch('G',42,0)
            else:
                obj.launch('test','unit',0,{},[],Path.cwd())
        with reserve(tmp_path,GPU,'probe') as exclusive:
            assert exclusive is not None
