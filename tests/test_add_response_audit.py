"""Synthetic readback and interprocess publication checks. No formal data."""
import json
import numpy as np
import pytest
from scripts.add_response_audit import variance_terms,gates,paired
from scripts.add_response_controller import wait_for_receipt,wait_for_r1_writer
from scripts.add_response_common import OUT


def test_population_variance_components():
    y=np.array([-1.,1.])
    x=y[None,None,:]+np.array([0.,2.])[:,None,None]+np.array([0.,4.])[None,:,None]
    r=variance_terms(x,y)
    assert r==dict(common=9., V=5., first=1.,second=4.,interaction=0.,loss=14.)
    x += np.array([[3.,-3.],[-3.,3.]])[:,:,None]
    assert variance_terms(x,y)['interaction']==9.
    with pytest.raises(ValueError):
        variance_terms(x, np.ones(2))


def test_full_precision_and_missing_grid():
    grid=np.full((4,2),.810)
    tasks=np.full((7,4,2),.810)
    assert not gates(grid,tasks,1.,2.)['target_met']
    grid[:]=.811
    assert gates(grid,tasks,1.,2.)['target_met']
    assert not gates(grid,tasks,1.,2.)['performance_pass']
    grid[:]=.815
    assert gates(grid,tasks,1.,2.)['performance_pass']
    assert not gates(grid,tasks,1.0001,2.)['target_met']
    with pytest.raises(ValueError):
        gates(grid[:3,:],tasks,1.,2.)
    tasks[1,1,1]=np.nan
    with pytest.raises(ValueError):
        gates(grid,tasks,1.,2.)


def test_pairing_requires_correct_source():
    with pytest.raises(ValueError):
        paired({},['a/F/42'],['b/R/42'])


def test_publication_waits_for_writer(monkeypatch,tmp_path):
    p=tmp_path/'s'
    def status(finished, failed):
        p.write_text(json.dumps(dict(pid=123,finished=finished,failed=failed)))
    status([],[])
    monkeypatch.setattr('scripts.add_response_controller.time.sleep',lambda _:status(['q'],[]))
    wait_for_receipt(p,'q',123)
    with pytest.raises(ValueError):
        wait_for_receipt(p,'q',124)
    status([],['q'])
    with pytest.raises(ValueError):
        wait_for_receipt(p,'q',123)


def test_child_barrier_only_at_handoffs(monkeypatch):
    calls=[]
    monkeypatch.setattr('scripts.add_response_controller.wait_for_receipt',
                        lambda path, queue, parent:calls.append(queue))
    wait_for_r1_writer(['add_response_manifest.py','freeze','p123'])
    for phase in ('fit','test'):
        wait_for_r1_writer(['add_response_fold.py',phase,'key',str(OUT/'entries/test_p5/key.json'),'sha','out'])
    assert calls==['fit_p123','freeze_p5']
