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
from src.modules import ua3d_pcgr_recovery_r1 as m
from src.dataset import ua3d_pcgr_recovery_r1 as d

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/ua3d_pcgr_recovery_20261111/r1'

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

def test_rebuilt_sources_complete_matrix_and_inherited_budget():
    from scripts.bootstrap_ua3d_pcgr_recovery_r1 import ASSET,CONFIG,LOG,read
    from src.training.ua3d_pcgr_recovery_r1 import folder,recompute_saved,gates,stratified_mean,scaler_validate
    assert (OUT/'final_cpu/started.json').is_file()
    cfg=read(CONFIG);cohort=read(ASSET/'inputs/cohort.json');saved=read(OUT/'summary.json')
    assert cohort['records']==5875 and cohort['missing_3d']==15 and cohort['roles']==dict(train=18786,validation=4714,test=5875)
    assert read(ASSET/'complete.json')['PT_pool']==910756 and read(ASSET/'complete.json')['structures']==3646
    assert read(ASSET/'pt_templates/metadata.json')['records']==910756
    overlap=read(ASSET/'source_registry.json')['pt_downstream_overlap']
    assert overlap['normalized_smiles_checked_before_FT'] and overlap['normalized_smiles_overlap']==len(overlap['normalized_smiles_identities'])
    if overlap['normalized_smiles_report_delayed_after_R0']:
        receipt=read(overlap['normalized_smiles_receipt'])
        assert receipt['pt_pool']==910756 and receipt['pt_pool_changed'] is False and receipt['model_forwards']==receipt['new_cache_builds']==0
    keys=np.load(ASSET/'pt_templates/keys.npy',allow_pickle=False);source_rows=np.load(ASSET/'pt_templates/source_rows.npy',allow_pickle=False)
    assert keys.shape==source_rows.shape==(910756,) and np.all(np.diff(source_rows)>0)
    pt=torch.load(ASSET/'pretrain/P142_REC1/deploy.pt',map_location='cpu',weights_only=False)
    m.validate_pt(pt);assert pt['step']==10000 and pt['stream']['counters']==[60000]*3
    assert pt['scheduler']['optimizer_rebuilt_at5000'] is False
    del pt
    mapping=read(ASSET/'geometry/mapping.json');rows=read(ASSET/'inputs/rows.json')
    assert sum(len(x) for x in rows.values())==5875 and sum(not e['available'] for x in rows.values() for e in x)==15
    count=dict(updates=0,epochs=0,train=0,validation=0);io_checkpoint_verified=False
    for task in cfg['tasks']:
        for fold in range(5):
            entry=cohort['units'][f'{task}/{fold}']
            ds=d.Data(task,fold,ROOT/cfg['structure'],ROOT/cfg['split'],ASSET/'inputs',ASSET/'geometry/structures',mapping,'B0_MATCH')
            try:scaler_validate(ds.raw_targets,ds.train,entry['scaler'])
            finally:ds.close()
            common_order=None
            for arm in cfg['arms']:
                p=folder(arm,task,fold);state=read(p/'consumption.json');unit=read(p/'config.json');met=read(p/'metrics.json')
                assert state['status']=='COMPLETE' and state['completed_epochs']==state['epochs_started']==70
                assert state['attempted_updates']==state['completed_updates']==70*((len(entry['roles']['train'])+23)//24)
                assert unit['ft_seed']==unit['loader_seed']==42 and unit['batch']==24 and unit['precision']=='FP32'
                assert read(p/'scaler.json')==entry['scaler'] and met['formal_TEST']==0 and read(p/'exit.json')['exit']==0
                assert read(p/'geometry_metrics.json')['BEST']==met['BEST']
                if unit.get('checkpoint_io') and not io_checkpoint_verified:
                    artifact=torch.load(p/'best.pt',map_location='cpu',weights_only=False)
                    assert artifact['schema']==m.SCHEMA and artifact['config']==unit and artifact['scaler']==entry['scaler'] and artifact['BEST']==met['BEST']
                    assert artifact['state_dict'] and all(v.dtype==torch.float32 and torch.isfinite(v).all() for v in artifact['state_dict'].values())
                    del artifact;io_checkpoint_verified=True
                hist=[json.loads(x) for x in (p/'history.jsonl').read_text().splitlines()]
                assert len(hist)==70 and [h['stage'] for h in hist]==['head']*10+['joint']*60
                assert min(range(70),key=lambda i:hist[i]['validation']['rmse'])+1==met['BEST']['best_epoch']
                orders=[h['training_original_rows'] for h in hist]
                if common_order is None:common_order=orders
                else:assert orders==common_order
                for h in hist:
                    epoch=h['stage_epoch'];expected=([3e-5+(3e-4-3e-5)*(1+np.cos(np.pi*(epoch-1)/10))/2] if h['stage']=='head'
                        else [1e-6+(lr-1e-6)*(1+np.cos(np.pi*((epoch-1)%10)/10))/2 for lr in (1e-4,1e-3)])
                    np.testing.assert_allclose(h['learning_rates'],expected,rtol=1e-12,atol=1e-15)
                with np.load(p/'validation_predictions.npz',allow_pickle=False) as a:
                    assert a['indices'].tolist()==entry['roles']['validation']
                    assert a['role']=='validation' and a['formal_TEST']==0
                    assert a['best_epoch']==met['BEST']['best_epoch']
                    np.testing.assert_array_equal(a['availability'][:,1],[row not in d.MISSING[task] for row in a['indices']])
                    assert np.isfinite(a['y_true']).all() and np.isfinite(a['y_pred']).all()
                count['updates']+=state['attempted_updates'];count['epochs']+=state['epochs_started'];count['train']+=state['train_presentations'];count['validation']+=state['validation_presentations']
    assert count==dict(updates=336000,epochs=14700,train=7890120,validation=1979880)
    assert io_checkpoint_verified
    scores,geometry,units=recompute_saved();assert scores==saved['scores'] and gates(scores,geometry)==saved['checks'] and len(units)==210
    b=read(OUT/'budget.json');inherited=read(OUT/'authorization/inherited_budget.json')
    assert inherited['ft_starts']==8 and inherited['attempted_updates']==4516
    assert b['ft_complete']==210 and b['ft_starts']>=218 and b['attempted_updates']>=340516
    assert b['pt_completed_updates']>=10000 and b['geometry_attempts']>=7292 and b['geometry_current_complete']==3646
    for key,cap in cfg['limits'].items():assert b.get(key,0)<=cap
    storage=read(OUT/'storage.json');gib=1024**3
    assert storage['total_bytes']<=292*gib and storage['sizes'][str(ASSET)]<=192*gib
    assert storage['sizes'][str(OUT)]+storage['sizes'][str(LOG)]<=96*gib
    components={k:0 for k in ('pt_templates','fp','inputs','surface','geometry','other_assets')}
    for path in ASSET.rglob('*'):
        if path.is_file():
            part=path.relative_to(ASSET).parts[0];components[part if part in components else 'other_assets']+=path.stat().st_size
    for key,value in components.items():assert value<=cfg['storage_gib'][key]*gib
    for line in (OUT/'resources.jsonl').open():
        resource=json.loads(line)
        assert resource['pss_swap_bytes']<=96*gib and resource['MemAvailable']>=32*gib
        assert resource['cgroup_margin'] is None or resource['cgroup_margin']>=8*gib
        for exiting in resource.get('exiting_without_mm',[]):assert exiting['identity']['kernel_flags']&0x00000004
    exception=read(OUT/'authorization/resource_scope_r9.json')
    assert exception['accepted'] is True and exception['observed_R0_total_processes']==11 and exception['original_total_process_cap']==8
    assert saved['R0_resource_contract_pass'] is False and saved['resource_exception']=='ACCEPTED_LIMITED'
    assert b['formal_TEST']==b['freeze']==0 and not (OUT/'formal').exists()
    assert saved['performance_pass'] is saved['matched_performance_pass'] is saved['target_met'] is saved['FINAL'] is None
    assert saved['independent_review']=='PENDING'
    assert read(read(OUT/'controller_complete.json')['receipt'])['exit']==0
    pt_receipts=[read(p) for p in sorted((OUT/'exits').glob('pretrain-*.json'))];assert pt_receipts[-1]['exit']==0
    pt_attempt=read(ASSET/'pretrain/P142_REC1/complete.json')['attempt']
    readers=read(OUT/f'pretrain/attempt{pt_attempt}/reader_exits.json');assert readers['success'] and all(p['exit']==0 for p in readers['processes'])
    prep=[read(p) for p in sorted((OUT/'exits').glob('prepare-*.json'))];assert prep[-1]['exit']==0
    assert all(e['exit']==0 for p in (OUT/'exits').glob('mesh_pool_*.json') for e in read(p)['processes'])
    # Reported geometry quantities use the same equal stratum weighting as losses.
    assert stratified_mean(np.r_[np.ones(128),np.zeros(128)])==pytest.approx(1/3)
