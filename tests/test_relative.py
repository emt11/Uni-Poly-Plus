"""Focused contracts for the paired topology experiment, without downstream labels."""
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.relative_control import admission,complete_fit,groups,units
from scripts.relative_inputs import graph,merge
from scripts.relative_worker import initial_probe
from scripts.relative_chem import periodic
from scripts.spsn_relative_audit import self_check,independent_dimensions
from src.dataset.relative_contacts import contact_classes
from src.modules.relative import RelativeEncoder,to_device,pool_views,ARMS
from src.training import relative_gp as gp


def square():
    pos = np.array([[0.,0.,0.],[2.,0.,0.],[2.,2.,0.],[0.,2.,0.]])
    return graph([6,6,8,7],[0,1,1,0],np.array([[0,1],[1,2],[2,3]]),position=pos)


def test_covalent_pair_and_long_bond():
    self_check()
    edges = np.array([[0,1,0],[1,2,2]])
    kind = np.array([1,1,0])
    lengths = np.array([2.55,1.5,2.3])
    tri = np.array([[0,1,2]])
    live,dim = contact_classes(lengths,kind,tri)
    assert np.array_equal(dim,independent_dimensions(3,edges,lengths,kind,tri))
    assert live[2,0] and not live[:,1:].any()
    with pytest.raises(ValueError):
        contact_classes(np.array([np.nan,1.,2.]),kind,tri)


def test_representation_is_direction_independent():
    x = periodic('*CCO*')
    y = periodic('*OCC*')
    assert x[0]==y[0] and x[1]==y[1]
    assert np.isfinite(periodic('*C*')[2]).all()


@pytest.mark.parametrize('arm',ARMS)
def test_message_gradient_identity_and_batch(arm):
    a = square()
    one = to_device(merge([a]),'cpu')
    two = to_device(merge([a,a]),'cpu')
    torch.manual_seed(37)
    model = RelativeEncoder(arm)
    assert torch.allclose(model(one).expand(2,-1),model(two),atol=2.e-6)
    f = model(two,torch.tensor([0,3,5]))
    f.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert model.face[0].weight.grad.abs().sum()>0
    if arm=='P':
        assert torch.equal(model(one),model(dict(one,live=torch.zeros_like(one['live']))))
    one['center'][0] = True
    z = model(one).detach()
    one['live'].fill_(False)
    assert (torch.equal(z,model(one)))==(arm in ('T','G'))


def test_probe_and_views():
    dev = torch.device('cpu')
    assert initial_probe(dev)==initial_probe(dev)
    p = pool_views(np.array([[0.,1.],[2.,1.],[10.,2.]]),[2,1])
    assert np.array_equal(p,[[1.,1.,1.,0.],[10.,2.,0.,0.]])
    with pytest.raises(ValueError):
        pool_views(np.ones((3,2)),[1,1])


def fake():
    gen = torch.Generator().manual_seed(42)
    def x(*size):
        return torch.randn(*size,dtype=torch.double,generator=gen)
    d = dict(q=x(9,12),chem=x(9,47),base=x(9,3,12),contact=x(9,544),
             qvalid=torch.tensor([True]*8+[False]),available=torch.ones(9,3,dtype=torch.bool))
    d['available'][-1,1] = False
    for key in ('fp','wl','path'):
        z = x(9,4)
        d[key] = z@z.T/4
    return d


def test_train_only_and_masked():
    d = fake()
    qt,t = torch.arange(7,9),torch.arange(7)
    names,orig,theta = gp.kernels(d,t,t,'H')
    for k in ('q','chem','base','contact'):
        d[k][-1] = 1000.
    _,same,_ = gp.kernels(d,t,t,'H')
    assert torch.equal(orig,same)
    _,q,_ = gp.kernels(d,t,qt,'H')
    for key in ('z3','incidence','variation','profile','gap','physics_linear','physics_radial'):
        assert not q[names.index(key),1].any()
    assert 'gap' not in gp.kernels(d,t,qt,'H0')[0]
    assert 'incidence' not in gp.kernels(d,t,qt,'B')[0]


def test_analytic_gradient_and_frozen_solver():
    d = fake()
    t = torch.arange(7)
    _,k,init = gp.kernels(d,t,t,'H')
    y = torch.arange(7,dtype=k.dtype)
    y = (y-y.mean())/y.std(correction=0)
    theta = init.clone()+.42
    v,g = gp.objective(k,theta,init,y)
    for i in range(len(init)):
        h = torch.zeros_like(theta)
        h[i] = 1.e-5
        num = (gp.objective(k,theta+h,init,y)[0]-gp.objective(k,theta-h,init,y)[0])/2.e-5
        assert torch.allclose(num,g[i],atol=5.e-7)
    a,b = (gp.fit(k,y,init) for _ in range(2))
    assert all(torch.equal(a[key],b[key]) for key in a)
    assert a['history'].shape==(64,2)
    pred,terms = gp.predict(k,a)
    assert torch.isfinite(pred).all() and terms.shape==(len(init)-1,7)
    assert a['alpha'].sum().abs()<1.e-10
    assert torch.isclose(a['mean'],y.mean())


def test_registration_and_admission():
    assert len(groups('pt'))==12 and len(set(units()))==630
    with pytest.raises(ValueError):
        complete_fit(Path('/nonexistent'),{'units':units()},'digest',{})
    host = dict(load=.25,io_full=.1,memory_full=.1,shm_gib=10.,ram_gib=150.)
    card = dict(temp_c=55,free_mib=35000)
    assert admission(True,host,card,4,0,4)==2
    assert admission(True,host,card,4,0,3)==1
    assert admission(True,host,card,6,2,4)==0
    assert admission(False,host,card,0,0,0)==4
    assert admission(False,host,card,2,1,1)==0
    assert admission(False,host,card,2,1,0)==2
    assert admission(True,{**host,'io_full':7.},card,4,0,4)==0
    assert admission(False,host,{**card,'temp_c':79},0,0,0)==0
