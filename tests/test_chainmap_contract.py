"""Synthetic boundaries, without a real fit, TEST forward or single point."""
from types import SimpleNamespace
import os

import numpy as np
import pytest
import torch

from scripts.chainmap_common import (ARMS, GPU, PLAN, SEEDS, TASKS, TUNES, encode, headroom)
from scripts.chainmap_network import a,base,device,parent_config,scaler_from
from scripts.chainmap_order import geometry
from scripts.chainmap_control import charge_limit
from scripts.chainmap_physics import (DIMS, FIELDS, calculator, descriptors,
        prepare_backend, response_tensor, validate)
from src.dataset.ph_stability_targets import geometry_targets
from src.modules.add_response import AddResponse
from src.training.ua2d_a020_fp_fusion import scaler_validate


def test_reject_unregistered_device_or_resources(monkeypatch):
    assert set(GPU)=={2,3} and len(set(GPU.values()))==2
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and not torch.cuda.is_initialized()
    monkeypatch.setattr('scripts.chainmap_network.protected',lambda:None)
    with pytest.raises(ValueError,match='unregistered visibility'):
        device()
    safe=dict(cpu=.75,io=8,disk=120*2**30,ram=48*2**30)
    assert headroom(safe)
    for name,bad in (('cpu',.76),('disk',119*2**30),('io',8.01),('ram',47*2**30)):
        assert not headroom({**safe,name:bad})


def test_registered_add_head_and_strict_parameters():
    assert tuple(base.TASKS)==TASKS and len(ARMS)==7 and len(TUNES)*len(SEEDS)*len(TASKS)*5==210
    seed=SEEDS[-1]
    model,fusion=a.fresh_model(seed)
    pack=dict(plan=PLAN,schema=a.SCHEMA,arm=a.ARM,seed=seed,step=a.UPDATES,
              state_dict=model.state_dict(),ft_fusion_state=fusion)
    a.validate_ft_state(pack)
    cfg=parent_config(seed,43,'egc',2)
    head=base.new_head('egc',2)
    ft=AddResponse(cfg,pack,head)
    assert cfg['head_seed']==head['seed'] and ft.head[2].p==.5 and cfg['seed']==43
    assert not hasattr(ft,'descriptor')
    for name,tensor in a.ft_state(pack).items():
        assert torch.equal(tensor,ft.state_dict()[name])
    assert model.stream_state()['counters']==[0]*3
    assert encode(dict(config=cfg,pt=base.PT,seeds=a.seed_fields(seed),init={
        k:a.tensor_digest(v) for k,v in model.state_dict().items()}))
    with pytest.raises(ValueError,match='wrong PT'):
        AddResponse(cfg,{**pack,'seed':seed+1},head)
    with pytest.raises(ValueError,match='parent ID'):
        parent_config(342,42,'egc',2)


def test_scaler_uses_train_rows_only():
    ds=SimpleNamespace(train=[0,1,3],raw_targets=np.array([3.,5.,1.e8,2.]))
    p=scaler_from(ds)
    assert p==scaler_validate(ds.raw_targets,ds.train,p)
    ds.raw_targets[2]=-1.e10
    assert p==scaler_from(ds)


def test_cumulative_admission_includes_interruptions():
    def ledger(name,n):
        return {str(i):dict(name=name,exit=-15) for i in range(n)}
    charge_limit(ledger('P-42',1),'P-42')
    charge_limit(ledger('fit-x',6),'fit-x')
    for name,n in (('P-42',2),('O-142',2),('fit-x',7),('solve-x',2),('test-x',1)):
        with pytest.raises(ValueError,match='cumulative attempt'):
            charge_limit(ledger(name,n),name)


def test_order_geometry_matches_original_target_with_and_without_hydrogens():
    rng=np.random.default_rng(5)
    xyz=rng.normal(size=(11,3))
    bonds=np.stack([np.arange(10),np.arange(1,11)],axis=1)
    for z in (np.full(11,6),np.asarray([1,6,8,7,6,6,6,6,16,8,1])):
        vals,masks=geometry_targets(xyz,z,bonds)
        y,mask=geometry(xyz,z,bonds)
        np.testing.assert_array_equal(mask,masks['geometry'])
        np.testing.assert_array_equal(y,np.where(mask,vals['geometry'],0).astype('f'))


def test_backend_field_binding_no_scf():
    prepare_backend()
    for f in FIELDS[:2]:
        calc,ptr=calculator(np.array([1,1]),np.array([[0.,0.,0.],[1.4,0.,0.]]),0,f)
        assert (ptr is None)==(not np.any(f))
        if ptr is not None:
            np.testing.assert_array_equal(list(ptr),f.tolist())
    with pytest.raises(ValueError,match='nonfinite'):
        validate({'energy':np.array(np.inf)},2,0)


def test_field_sign_tensor_invariance_and_consistency_mask():
    a=np.array([[5.,.1,.4],[.1,3.,0.],[.4,0.,7.]])
    mu=np.array([.3,.1,-.2])
    fields=FIELDS.copy()
    energy=-8.-fields@mu-.5*np.einsum('ij,jk,ik->i',fields,a,fields)
    dipole=mu+fields@a
    alpha,eig,audit=response_tensor(energy,dipole)
    np.testing.assert_allclose(alpha,a,atol=1.e-10)
    assert audit['curvature']<1.e-6 and audit['skew']<1.e-8 and eig.min()>0
    raw=dict(z=np.array([6,6,6]),xyz=np.diag([1.,2.,3.]),offset=np.arange(-1,2),formal=np.zeros(3))
    raw['0_orb']=np.arange(-4,4,dtype='d')
    raw['0_occ']=np.repeat([2.,0.],4)
    for j in range(7):
        raw[f'{j}_dipole']=dipole[j]
        raw[f'{j}_energy']=energy[j]
        raw[f'{j}_charges']=np.zeros(3)
    x,diagnostics=descriptors(raw,100.)
    assert x['ground'] and x['valid'] and diagnostics['reason']==''
    assert all(x[k].shape==(n,) for k,n in DIMS.items())
    rotation=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    rt=dict(raw,xyz=raw['xyz']@rotation.T)
    for j,v in enumerate(fields):
        rt[f'{j}_dipole']=rotation@mu+rotation@a@rotation.T@v
        rt[f'{j}_energy']=-8.-v@rotation@mu-.5*v@rotation@a@rotation.T@v
    rotated,_=descriptors(rt,100.)
    for k in DIMS:
        np.testing.assert_allclose(x[k],rotated[k],atol=1.e-9)
    raw['1_energy']+=.10
    bad,reason=descriptors(raw,100.)
    assert bad['ground'] and not bad['valid'] and reason['reason']=='field consistency mask'
    missing,_=descriptors(None,100.)
    assert not missing['valid'] and not missing['ground'] and all(not missing[k].any() for k in DIMS)
