"""CPU-only protocol tests. No historical predictions or TEST labels."""
import copy
import io
import numpy as np
import pytest
import torch
from scripts import repeat_pose_run as run, repeat_pose_gp0 as gp
from scripts.repeat_pose_common import CFG,FT,C,read,write,sha256
from scripts.repeat_pose_inputs import statistics,geometry
from scripts.repeat_pose_fold import stages,save,load,strict_module_state
from src.dataset import repeat_pose as ds
from src.modules.repeat_pose import RepeatPose,recipe,state_sha,AddResponse


def frames():
    tri=np.array([[0.,0,0],[1.,0,0],[0,1.,0]])
    t=np.array([1.,.25,2.])
    out=[]
    for a in (0,np.pi/3,-np.pi/2):
        c,s=np.cos(a),np.sin(a)
        rot=np.array([[c,-s,0],[s,c,0],[0,0,1]])
        out.append([(tri-t)@rot,tri,tri@rot.T+t])
    return np.array(out)[None]


def test_appendix():
    x=frames()
    ref,n,_=statistics(x)
    j,i,a=ref[0]
    np.testing.assert_allclose(j[4:],0,atol=1e-12)
    np.testing.assert_allclose(i[4:],[.374003,.039247,.262892,.002895],atol=5.e-7)
    np.testing.assert_equal(j[:4],i[:4])
    np.testing.assert_equal(j[:4],a[:4])
    assert n[0]==3 and a[4]>.1
    for side in (0,2):
        y=x.copy()
        y[:,:,side]=np.roll(y[:,:,side],1,axis=1)
        o=statistics(y)[0][0]
        np.testing.assert_allclose(o[1],i,atol=1e-12)
        assert o[0,4]>.1
    y=x.copy()
    y[:,:,2]+=1
    assert statistics(y)[0][0,0,5]>0
    rng=np.random.default_rng(20261217)
    err=0.
    for n in (2,3):
        y=rng.normal(size=(100,n,3,3,3))
        q=np.linalg.qr(rng.normal(size=(100,n,1,3,3)))[0]
        rot=y@q+rng.normal(size=(100,n,1,1,3))
        expected=statistics(y)[0]
        got=statistics(rot[:,::-1,::-1])[0]
        err=max(err,float(abs(expected-got).max()))
    fp=float(abs(statistics(x.astype('f'))[0]-ref).max())
    assert err<1.e-8 and fp<1.e-6
    print('FP64 invariance / FP32 roundtrip',err,fp)


def test_geometry():
    raw=frames()[0].reshape(3,9,3)
    ids=[10,17,4]
    edges=np.array([(i,i+j,1) for i in (0,3,6) for j in (1,2)])
    def calc(x,perm=np.arange(9),order=ids):
        return geometry(order,np.array(order)==10,x[:,perm],np.tile(ids,3)[perm],
            np.repeat([-1,0,1],3)[perm],np.column_stack([np.argsort(perm)[edges[:,:2]],edges[:,2]]),
            np.full(9,6),np.zeros(9))
    p,d=calc(raw)
    assert d['triplets']==2 and p['pose_valid'].tolist()==[True,False,False]
    other,_=calc(raw,np.array([6,7,2,5,8,3,4,1,0]),ids[::-1])
    for arm in 'JIA':
        np.testing.assert_allclose(ds.align(ids,other,arm)[0],p['psi_'+arm])
    for n in range(4):
        assert calc(raw[:n])[0]['pose_valid'].any()==(n>=2)
    for delta in [0.,.01]:
        y=raw.copy()
        y[:,1]=y[:,0]+delta*(y[:,2]-y[:,0])
        assert not calc(y)[0]['pose_valid'].any()
    with pytest.raises(ValueError):
        calc(raw*np.nan)


def test_train_only():
    rng=np.random.default_rng(33)
    a={k:rng.normal(size=(50,d)) for k,d in zip(ds.ELECTRONIC,[1,1,1,7,31,1,10])}
    a.update(x=np.ones((50,2)),O=np.ones((50,3)),M=rng.normal(size=(50,44)),
             hasC0=np.arange(50)>0,ground=np.arange(50)>0,valid=np.arange(50)>1)
    latent=rng.normal(size=(50,48))
    tr=[0,1,4,6,9]
    def compute():
        b=ds.subset(a,tr)
        s=dict(ds.fit_common(b),O=ds.pca(latent[tr]))
        x=ds.transform(b,latent[tr],s)
        return x,s
    x,s=compute()
    assert not x[0,32:].any() and not x[1,105:116].any() and s['O']['rank']==4
    for k in ['homo','M']:
        a[k][[2,3,5]]+=100
    latent[2:4]=0
    y,t=compute()
    np.testing.assert_array_equal(x,y)
    for k in s:
        for name in s[k]:
            np.testing.assert_array_equal(s[k][name],t[k][name])
    a['valid'][:]=False
    assert compute()[1]['valid']['n']==0
    a['valid'][0]=True
    with pytest.raises(ValueError):
        compute()


def test_neural(tmp_path):
    from src.dataset.ua3d_pcgr_recovery_r1 import InputCache
    cache=InputCache(FT)
    xs=[]
    # Only unlabelled graph fixtures. Synthetic rows, targets, context and pose.
    try:
        for i,r in enumerate(read(C/'rows.json')['eea'][:3]):
            g=cache.get('eea',i,r['key'],r['smiles'])
            n=len(g['two_d'].mips_x)
            if i==0:
                g.update(available=False,three_d=None)
            p={'psi_'+k:np.zeros((n,8)) for k in 'JIA'}
            p.update(canonical_id=np.arange(n),pose_valid=np.full(n,bool(i)),key=r['key'])
            xs.append(dict(graph=g,pose=p,available=bool(i),ids=list(range(n)),ctx=np.ones(118,'f'),
                id=('eea',i*4,r['key'],r['smiles'])))
    finally:
        cache.close()
    extra=dict(xs[1],id=('eea',33,*xs[1]['id'][2:]))
    b=ds.pack(xs+[extra],'J',[.1,.2,.3,.4]).to('cpu')
    assert b.keys[1]!=b.keys[3] and b.identity[1]==b.identity[3]
    assert [len(b.keys) for b in ds.batches(xs*9,[0]*27,'J',42)]==[24,3]
    for arm in CFG['neural_arms']:
        cfg=recipe(arm,42,'eea',0)
        torch.manual_seed(20)
        model=RepeatPose(cfg)
        if arm=='N0':
            h=state_sha(model)
        assert h==state_sha(model) and model.head[2].p==(.3 if arm=='J30' else .5)
    cfg=recipe('J',42,'eea',0)
    torch.manual_seed(20)
    old=AddResponse(cfg).eval()
    torch.manual_seed(20)
    net=RepeatPose(cfg).eval()
    torch.testing.assert_close(old.predict(b)[0],net.predict(b)[0],atol=1e-5,rtol=1e-5)
    missing=ds.pack(xs[:1],'J')
    assert missing.y is None and torch.isfinite(net.predict(missing)[0]).all()
    opt,sch=stages(net,'head')
    assert sch.get_last_lr()==[.0003] and not next(net.o8.parameters()).requires_grad
    for i in range(2):
        opt.zero_grad(set_to_none=True)
        loss,parts=net.training_loss(b)
        torch.testing.assert_close(loss.detach(),parts['mse']+.08*parts['align']-.08*parts['entropy'])
        loss.backward()
        assert net.head[0].weight.grad[:,256:].abs().sum()>0
        assert bool(net.Wg.weight.grad.abs().sum()>0)==bool(i)
        opt.step()
    opt,sch=stages(net,'joint')
    assert sch.get_last_lr()==[.0001,.001] and not net.encoder3d.mask_token.requires_grad
    path=tmp_path/'dry.pt'
    h=save(path,net.state_dict())
    strict_module_state(model,load(path,h))
    torch.testing.assert_close(net.eval().predict(b)[0],model.eval().predict(b)[0])
    print('synthetic state bytes',path.stat().st_size,'parameters',net.original+38816)
    assert min([7,42],key=lambda _:0)==7


def test_g0():
    torch.manual_seed(1)
    n=13
    mask=torch.arange(n)!=2
    a={k:torch.rand(n,5,dtype=torch.double) for k in ('O','M','sorted','comp','density','backbone',*ds.ELECTRONIC)}
    for k in ('gram','fp'):
        v=torch.rand(n,5,dtype=torch.double)
        a[k]=v@v.T
    a.update(ground=mask,valid=mask)
    z=torch.rand(n,7)
    train=torch.arange(10)
    base,x,centers=gp.bank(a,z,train,train)
    dummy={k:torch.rand(n,3,2,5) for k in ('area','normal','charge')}
    dummy.update({k:torch.rand(n,2,5) for k in ('same','cross')})
    dummy.update(has_charge=mask,has_surface=mask,has_ph=mask,sorted=a['sorted'],valid=mask)
    ref,_=gp.kernel.interventions(dummy,base,train,train)
    torch.testing.assert_close(ref['B'],x,atol=0,rtol=0)
    assert not x[2].any()
    model=gp.kernel.fit(base,x,train,torch.arange(10,dtype=torch.double))
    def predict(ix):
        b,m,_=gp.bank(a,z,train,ix,centers)
        return gp.kernel.predict(model,b,m)
    torch.testing.assert_close(predict(torch.tensor([10])),predict(torch.arange(10,13))[:1])


def test_control(tmp_path):
    u=run.uid('G0',42,None,'eea',0)
    with pytest.raises(ValueError):
        run.uid('G0',42,43,'eea',0)
    rec=dict(registration='abc')
    with run.exclusive(tmp_path/'owner'),pytest.raises(BlockingIOError):
        with run.exclusive(tmp_path/'owner'):
            pass
    leases=[run.reserve(tmp_path,CFG['gpu']['2'],'ft') for _ in range(4)]
    assert run.reserve(tmp_path,CFG['gpu']['2'],'test') is None
    for x in leases:
        x.close()
    with pytest.raises(ValueError):
        run.complete([u],{},'fit')
    d=run.claim(tmp_path,u,'fit',rec)
    with pytest.raises(ValueError):
        run.recover(tmp_path,'fit',[u],{})
    write(d/'receipt.json',rec)
    job=dict(exit=0,receipt=sha256(d/'receipt.json'),stage='fit')
    assert not run.recover(tmp_path,'fit',[u],{u:job})
    with pytest.raises(ValueError):
        run.recover(tmp_path,'fit',[u],{u:dict(job,exit=1)})
    write(tmp_path/'frozen.json',dict(**rec,units={u:{}}))
    write(tmp_path/'seal.json',dict(**rec,exit=0,sha=sha256(tmp_path/'frozen.json')))
    with pytest.raises(ValueError):
        run.claim(tmp_path,u,'fit',rec)
    run.claim(tmp_path,u,'test',rec)
    with pytest.raises(FileExistsError):
        run.claim(tmp_path,u,'test',rec)
    (tmp_path/'frozen.json').write_text('bad')
    with pytest.raises(ValueError):
        run.claim(tmp_path,u,'test',rec)
