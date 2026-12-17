"""CPU contract tests for UA3D-ADD256-FTDRIFT, no training or TEST inference."""
import pytest
import torch

from scripts.chainmap_common import OUT as OLD, read_json
from scripts.chainmap_network import parent_config
from scripts.ft_drift_common import (PLAN, ARMS, GRID, charge, lockstep, placement, verify_freeze)
from scripts.ft_drift_run import capacity
from scripts.ft_drift_train import relative, shifts, vectors
from scripts.ft_drift_audit import expected_lr, check_trace
from scripts.ft_drift_report import compare, summarize, markdown, PROBES
from src.modules.add_response import AddResponse
from src.modules.model_optimization import SingleHead, ft_stage


def test_schedule_and_group_interventions():
    cfg = parent_config(42,42,'egc',0)
    b = AddResponse(cfg)
    w = SingleHead(b)
    assert sum(t.numel() for t in vectors(b).values()) == 12084882
    for arm in ARMS:
        for stage, epochs in [('head',range(1,11)), ('joint',range(11,71))]:
            opt, scheduler = ft_stage(w,arm,stage)
            b.train()
            assert not b.encoder3d.mask_token.requires_grad
            assert b.o8.training == (stage=='joint')
            assert b.fp_encoder.training and b.head[2].p == .5
            assert all(p.requires_grad==(stage=='joint' or arm[1]=='0') for p in b.A2.parameters())
            trained = sum(p.numel() for p in b.parameters() if p.requires_grad)
            assert trained==(12084882 if stage=='joint' else (465436 if arm[1]=='1' else 2106396))
            assert all(g['weight_decay']==.02 for g in opt.param_groups)
            for e in epochs:
                assert {g['name']:g['lr'] for g in opt.param_groups}==pytest.approx(expected_lr(arm,e))
                opt.step()  # all gradients are None
                scheduler.step()


def test_drift_ignores_missing_rows():
    x = torch.ones(2,256)
    y = x.clone()
    y[1] = 0
    v = shifts([x,y,-x], [x,x,x], torch.tensor([[True]*3,[True,False,True]]))
    assert v==pytest.approx({'2D':0.,'3D':0.,'FP':2.},abs=1e-12)
    assert relative(2*x,x)==pytest.approx(1.)
    with pytest.raises(ValueError):
        relative(x,torch.zeros_like(x))


def test_pairing():
    entries = {a:dict(matched={'init':'x','rng':'y'},head=a[1]) for a in ARMS}
    lockstep(entries)
    entries['F01']['head']='bad'
    with pytest.raises(ValueError):
        lockstep(entries)
    entries['F01']['head']='0'
    entries['F10']['matched']['rng']='changed'
    with pytest.raises(ValueError):
        lockstep(entries)


def test_freeze_requires_exited_seal_and_complete_arms():
    units = {k:dict(arms=dict.fromkeys(ARMS,'x')) for k in GRID}
    fr = dict(plan=PLAN, registration='sig', time=2, units=units)
    seal = dict(plan=PLAN, registration='sig', time=3, count=840, rows=141000)
    job = dict(exit=None,name='seal',time=1,end_time=4)
    with pytest.raises(ValueError):
        verify_freeze(fr,seal,'sig',job)
    job['exit']=0
    verify_freeze(fr,seal,'sig',job)
    del units[next(iter(units))]['arms']['F10']
    with pytest.raises(ValueError):
        verify_freeze(fr,seal,'sig',job)


def test_earliest_best_and_head_integrity():
    trace = [dict(epoch=i,lr=expected_lr('F10',i),metrics=dict(rmse=0.2 if i in (4,25) else .5),clips=0)
             for i in range(1,71)]
    diag = [dict(epoch=e,steps=e-p,clips=0,values=dict(drift_N=0,drift_M=0))
            for e,p in zip(PROBES,(0,*PROBES[:-1]),strict=True)]
    assert check_trace(trace,diag,70,'F10')['epoch']==4
    diag[1]['values']['drift_M']=1e-15
    with pytest.raises(ValueError):
        check_trace(trace,diag,70,'F10')


def test_accounting_and_admission():
    jobs = placement(read_json(OLD/'inputs.json')['splits'])
    assert len(jobs)==210 and {v['gpu'] for v in jobs.values()}==set(range(4))
    work = {k+a:dict(mode='fit',steps=v['steps']) for k,v in jobs.items() for a in ARMS}
    assert charge(work)['reserved_updates']==1344000
    work.update({str(i):dict(mode='fit',steps=6370) for i in range(12)})
    assert charge(work)['reserved_updates']==1420440
    with pytest.raises(ValueError):
        charge(dict(**work, extra=dict(mode='fit',steps=1)))
    with pytest.raises(ValueError):
        charge({k:dict(mode='test',uid='42-42-egc-0') for k in range(2)})
    card = dict(apps=[],free=40000,temp=50,util=10)
    assert capacity(card,[]) and not capacity(dict(card,apps=[[101,200]]),[])
    assert not capacity(dict(card,temp=80),[]) and not capacity(dict(card,free=14335),[])


def test_paired_report():
    vals = dict(F00=.805, F10=.808, F01=.810, F11=.817)
    arms = {}
    for a, x in vals.items():
        stats = summarize({k:dict(r2=x) for k in GRID})
        err = dict(common=1-x,V=0.,first=0.,second=0.,interaction=0.)
        group = {str(e):dict.fromkeys(('drift_N','drift_M','drift_H','update_N','update_M','update_H',
                 '2D','3D','FP','entropy','clip_fraction'),.01) for e in PROBES}
        arms[a] = dict(**stats, errors=err, diagnostic={'all':group}, median_best=6, head_best=8)
    pairs = compare(arms)
    assert arms['F11']['target_met'] and not arms['F01']['score_pass']
    assert pairs['F11-F00']['gain_evidence'] and pairs['interaction']['mean']==pytest.approx(.004)
    report = markdown(dict(arms=arms,pairs=pairs,reproduction=dict(exact=1,matched_epochs=2,mean=.0,max_abs=.0)))
    assert '0.817' in report and 'F11-F00' in report
