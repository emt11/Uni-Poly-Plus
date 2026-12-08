"""Final-only mathematical fixtures and complete saved-matrix audit."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from torch import nn
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
from src.modules import ua3d_pcgr_r1 as m
from src.dataset import ua3d_pcgr_r1 as d

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/ua3d_pcgr_20261111/r1'

def fixture(dtype=torch.float64):
    gen=torch.Generator().manual_seed(20261111)
    pos=torch.tensor([[0.,0.,0.],[1.2,.2,-.1],[-.3,1.1,.4]],dtype=dtype)
    q=torch.randn(512,3,generator=gen,dtype=dtype)+.23
    radii=torch.tensor([1.7,1.55,1.52],dtype=dtype);category=torch.tensor([0,1,2])
    chem=torch.cat((nn.functional.one_hot(category,8).to(dtype),torch.tensor([[0.,0.,.25],[1.,0.,.5],[0.,-.3,.25]],dtype=dtype)),-1)
    tensor=torch.tensor([[[1.,0.,0.],[0.,0.,0.],[0.,0.,0.]],[[.5,.1,0.],[.1,.5,0.],[0.,0.,0.]],[[0.,0.,0.],[0.,.5,0.],[0.,0.,.5]]],dtype=dtype)
    boundary=m.boundary_field(q[None],pos[None],radii[None],category[None],torch.ones(1,3,dtype=torch.bool))[0]
    return dict(pos=pos,q=q,radii=radii,category=category,chem=chem,tensor=tensor,boundary=boundary,
        dstar=torch.linspace(-1,1,512,dtype=dtype),teacher=torch.zeros(512,24,dtype=dtype),
        strata=torch.cat((torch.full((256,),-1),torch.zeros(128),torch.ones(64),torch.full((64,),2))).long(),structure_id='fixture')

@pytest.mark.parametrize('dtype,tolerance',[(torch.float64,1e-8),(torch.float32,1e-5)])
def test_covariance_invariant_fields_readout_and_sdf_gradient(dtype,tolerance):
    torch.manual_seed(20261111)
    g=fixture(dtype);rotation=torch.tensor([[0.,-1.,0.],[.6,0.,-.8],[.8,0.,.6]],dtype=dtype)
    shift=torch.tensor([2.,-3.,.75],dtype=dtype)
    transformed={k:v.clone() if torch.is_tensor(v) else v for k,v in g.items()}
    transformed.update(pos=g['pos']@rotation.T+shift,q=g['q']@rotation.T+shift,tensor=rotation@g['tensor']@rotation.T)
    field=m.Gaussian().to(dtype);mask=torch.ones(1,3,dtype=torch.bool)
    _,cov=field.parameters_at(g['chem'][None],g['radii'][None],g['tensor'][None])
    _,rcov=field.parameters_at(g['chem'][None],g['radii'][None],transformed['tensor'][None])
    assert torch.linalg.eigvalsh(cov).min()>0
    torch.testing.assert_close(rcov,rotation@cov@rotation.T,atol=tolerance,rtol=tolerance)
    a=field(g['q'][None],g['pos'][None],g['radii'][None],g['category'][None],g['chem'][None],g['tensor'][None],mask)
    b=field(transformed['q'][None],transformed['pos'][None],g['radii'][None],g['category'][None],g['chem'][None],transformed['tensor'][None],mask)
    torch.testing.assert_close(a,b,atol=tolerance,rtol=tolerance)
    net=m.PCGR('GSC11').to(dtype)
    with torch.no_grad():net.output.weight.normal_(std=.05);net.output.bias.normal_(std=.01)
    z=[torch.randn(1,256,dtype=dtype) for _ in range(3)]
    before,_=net(z,[g],torch.tensor([True]));after,_=net(z,[transformed],torch.tensor([True]))
    torch.testing.assert_close(before,after,atol=tolerance,rtol=tolerance)
    # Arbitrary-query S input is independent of the learned Gaussian.
    q=g['q'][:5].clone().requires_grad_();rq=(q.detach()@rotation.T+shift).requires_grad_()
    context=net.context(torch.cat(z,-1))[:,None].expand(1,5,-1)
    def sdf(query,position):
        boundary=m.boundary_field(query[None],position[None],g['radii'][None],g['category'][None],mask)
        return net.distance(net.s(torch.cat((boundary,context),-1))).sum()
    va=sdf(q,g['pos']);vb=sdf(rq,transformed['pos'])
    ga=torch.autograd.grad(va,q)[0];gb=torch.autograd.grad(vb,rq)[0]
    torch.testing.assert_close(va,vb,atol=tolerance,rtol=tolerance)
    torch.testing.assert_close(gb,ga@rotation.T,atol=tolerance,rtol=tolerance)

def test_complete_triangle_distance_and_closed_mesh_sign():
    vertices=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    faces=np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]])
    mesh=d.TriangleDistance(np.r_[vertices,vertices+[3.,0.,0.]],np.r_[faces,faces+4])
    points=np.array([[.1,.1,.1],[.25,.25,-.2],[.4,.4,.4],[3.1,.1,.1]])
    np.testing.assert_allclose(mesh.signed(points),[-.1,.2,.2/np.sqrt(3),-.1],atol=1e-8,rtol=1e-8)
    with pytest.raises(ValueError,match='NON_CLOSED'):d.TriangleDistance(vertices,faces[:-1])

class ToyBase(nn.Module):
    def __init__(self):
        super().__init__();self.stage='head';self.A2=nn.Linear(8,256);self.A3=nn.Linear(8,256);self.fp_encoder=nn.Linear(8,256)
        self.Q2=nn.Linear(256,256);self.Q3=nn.Linear(256,256);self.fusion=nn.Linear(768,3);self.head=nn.Linear(256,1)
    def encode_modalities(self,batch):
        return [self.A2(batch.features[0]),self.A3(batch.features[1])*batch.availability[:,1:2],self.fp_encoder(batch.features[2])],None,None
    def fuse(self,z,availability):
        w=torch.softmax(self.fusion(torch.cat(z,-1)).masked_fill(~availability,-torch.inf),-1)
        return sum(v*w[:,i:i+1] for i,v in enumerate(z)),w
    def contrastive_features(self,z):return [self.Q2(z[0]),self.Q3(z[1]),self.Q2(z[2])]

def test_missing_mask_zero_injection_target_isolation_and_optimizer_gradients():
    torch.manual_seed(42);g=fixture(torch.float32)
    batch=SimpleNamespace(features=[torch.randn(3,8) for _ in range(3)],availability=torch.tensor([[1,1,1],[1,0,1],[1,1,1]],dtype=torch.bool),
        geometry=[g,None,copy.deepcopy(g)],identity=['a','b','c'],y=torch.tensor([.2,-.1,.4]))
    model=m.Model(ToyBase(),'GSC11');model.eval()
    pred,_,_=model.predict(batch)
    z,_,_=model.base.encode_modalities(batch);f,_=model.base.fuse(z,batch.availability)
    assert torch.equal(pred,model.base.head(f).view(-1))
    with torch.no_grad():model.pcgr.output.weight.normal_(std=.05)
    a,_,_=model.predict(batch);changed=copy.deepcopy(batch)
    for geo in changed.geometry:
        if geo is not None:geo['teacher'].fill_(100);geo['dstar'].neg_();geo['strata'].fill_(99)
    b,_,_=model.predict(changed);assert torch.equal(a,b)
    injection,_=model.pcgr(z,batch.geometry,batch.availability[:,1]);assert torch.count_nonzero(injection[1])==0
    opt,groups,audit=m.optimizer(model,'head');loss,parts=model.training_loss(batch);loss.backward()
    m.gradient_coverage(model,'head',True)
    for prefix in ('gaussian','density','occupancy','distance'):
        assert any(p.grad is not None and torch.isfinite(p.grad).all() for n,p in model.pcgr.named_parameters() if n.startswith(prefix+'.'))
    assert audit['optimizer_tensors']==sum(len(x['params']) for x in opt.param_groups)
    assert set(parts)=={'mse','align','entropy','LD','LO','LS','LC'}
    # Six balanced non-overlapping production training blocks, fixed validation half.
    blocks=[set(d.query_indices(True,e)[256:]) for e in range(1,7)]
    assert len(set.union(*blocks))==1536 and sum(map(len,blocks))==1536
    assert set(d.query_indices(False)[256:]).isdisjoint(set.union(*blocks))

def test_complete_saved_validation_matrix_and_accounting():
    from scripts.bootstrap_ua3d_pcgr_r1 import read
    from src.training.ua3d_pcgr_r1 import recompute_saved,gates,folder,worker_receipt
    assert (OUT/'final_cpu/started.json').is_file()
    cfg=read(OUT/'config.json');cohort=read(OUT/'inputs/cohort.json');saved=read(OUT/'summary.json')
    assert cohort['records']==5875 and cohort['missing_3d']==15
    assert cohort['roles']==dict(train=18786,validation=4714,test=5875)
    assert read(OUT/'geometry/complete.json')['structures']==3646
    assert len(read(OUT/'geometry/query_manifest.json')['registry'])==3646
    updates=epochs=tr=va=0
    for arm in cfg['arms']:
        for task in cfg['tasks']:
            for fold in range(5):
                p=folder(arm,task,fold);entry=cohort['tasks'][task]['folds'][str(fold)]
                state=read(p/'consumption.json');unit=read(p/'config.json');scaler=read(p/'scaler.json');met=read(p/'metrics.json')
                assert state['status']=='COMPLETE' and state['completed_epochs']==70 and state['epochs_started']==70
                assert state['completed_updates']==state['attempted_updates']==70*math_ceil24(len(entry['roles']['train']))
                assert scaler==entry['scaler'] and scaler['fit']=='train'
                assert unit['ft_seed']==unit['loader_seed']==42 and unit['precision']=='FP32' and unit['batch']==24
                assert read(worker_receipt(arm,task,fold))['exit']==0
                hist=[json.loads(line) for line in (p/'history.jsonl').read_text().splitlines()]
                winner=min(range(70),key=lambda i:hist[i]['validation']['rmse'])+1
                assert winner==met['BEST']['best_epoch']
                with np.load(p/'validation_predictions.npz',allow_pickle=False) as f:
                    assert f['indices'].tolist()==entry['roles']['validation']
                    assert f['formal_TEST']==0 and f['role']=='validation'
                    missing=d.MISSING[task]
                    expected=np.array([row not in missing for row in f['indices']])
                    np.testing.assert_array_equal(f['availability'][:,1],expected)
                    assert np.isfinite(f['y_true']).all() and np.isfinite(f['y_pred']).all()
                assert met['formal_TEST']==0
                updates+=state['attempted_updates'];epochs+=state['epochs_started'];tr+=state['train_presentations'];va+=state['validation_presentations']
    assert (updates,epochs,tr,va)==(336000,14700,7890120,1979880)
    scores,geometry,units=recompute_saved()
    for arm in cfg['arms']:
        assert scores[arm]==saved['scores'][arm]
    assert gates(scores,geometry)==saved['checks'] and len(units)==210
    b=read(OUT/'budget.json');assert b['formal_TEST']==b['freeze']==0 and b['ft_complete']==210
    assert saved['performance_pass'] is None and saved['matched_performance_pass'] is None and saved['FINAL'] is None
    assert saved['independent_review']=='PENDING'
    assert read(OUT/'exits/prepare.json')['exit']==0
    receipt=read(OUT/'execution_manifest.json')['successful_controller_receipt']
    assert read(receipt)['exit']==0
    assert all(x['exit']==0 for x in read(OUT/'exits/geometry_pool.json')['processes'])

def math_ceil24(n):return (n+23)//24
