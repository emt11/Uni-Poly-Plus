"""CPU only. Synthetic rows, logits, targets and clocks, without training data."""
import math
import time

import numpy as np
import pytest
import torch

from scripts import order_response as run
from scripts import order_response_kernel as k
from scripts import order_response_report as report
from scripts.order_response_preflight import inputs_for_check
from scripts.order_response_run import Dispatcher, deadline
from scripts.response_axis import sequences
from src.modules.compact_attention import CompactFT
from src.modules.glt_dual import SourceAttention512
from src.modules.model_optimization import (
    SingleHead, WideAdditive, BondObjective, electronic_columns, ft_stage, set_operator)
from src.modules.ua3m_paperfuse import property_head


def fixture():
    gen = torch.Generator().manual_seed(53)
    def matrix(d):
        return torch.randn(17, d, generator=gen, dtype=torch.float64)
    a = {key:matrix(4) for key in ('O','M','sorted','backbone','comp','density')}
    a.update({key:matrix(d) for key,d in dict(homo=1,lumo=1,gap=1,frontier=7,charge=31,
                                             response=1,tensor=10).items()})
    a.update(fp=torch.eye(17), gram=torch.eye(17), valid=torch.arange(17)>1, ground=torch.arange(17)>0)
    return a, matrix(6), torch.arange(13), torch.arange(13,17)


def test_sequence_order_recut_reversal_and_equal():
    rows = [dict(smiles=m) for m in ('*C*', '*CCO*', '*COC*', '*OCC*')]
    s, r = (torch.from_numpy(np.stack(v)) for v in zip(*(sequences(x['smiles']) for x in rows)))
    assert torch.equal(s, k.sorted_vectors(rows,r))
    assert torch.equal(s[0],r[0]) and not torch.equal(s[1],r[1])
    for a in (s,r):
        assert torch.equal(a[1],a[2]) and torch.equal(a[1],a[3])
    with pytest.raises(ValueError,match='order feature'):
        k.sorted_vectors(rows,s)


def test_centering_and_rejections():
    x = torch.arange(5, dtype=torch.float64)
    mask = torch.tensor([False,True,True,True,False])
    gram = torch.outer(x,x)
    m, frozen = k.centered(gram,mask,mask)
    z = (x-2)*mask
    torch.testing.assert_close(m, torch.outer(z,z)*1.5)
    assert frozen['scale'] == pytest.approx(2/3)
    for bad in (gram*0, gram*math.nan):
        with pytest.raises(ValueError):
            k.centered(bad,mask,mask)
    with pytest.raises(ValueError):
        k.centered(gram,mask & (x==1),mask & (x==1))


def test_shared_recipe_and_valid_only_contrasts():
    a,z,tr,q = fixture()
    base,extra,stats = k.bank(a,z,tr,tr)
    assert len(base)==15 and tuple(extra)==k.ARMS
    ref = dict(k.gp.covariances('D',a,z,tr,tr))
    assert all(torch.equal(ref[key],value) for key,value in base.items())
    for key,value in inputs_for_check(a,tr).items():
        torch.testing.assert_close(value,ref[key],rtol=0,atol=0)
    for gram in extra.values():
        assert torch.linalg.eigvalsh(gram).min() >= -1e-9
        assert not gram[:2].count_nonzero() and not gram[:,:2].count_nonzero()
    assert all(d['changed_rows']==11 for d in k.diagnostics(extra)['changes'].values())
    for key in ('sorted','O','response','tensor'):
        a[key][q] = 9999
        a[key][0] = -9999
    _,changed,_ = k.bank(a,z,tr,tr)
    for arm in k.ARMS:
        torch.testing.assert_close(extra[arm],changed[arm])
    with pytest.raises(ValueError,match='training-only'):
        k.bank(a,z,tr,q)
    a['sorted'] = a['O']
    _,equal,_ = k.bank(a,z,tr,tr)
    for suffix in ('SEP','CROSS'):
        assert torch.equal(equal['TRUE_'+suffix],equal['SORT_'+suffix])


def test_solver_readback_and_frozen_query_blocks(tmp_path, monkeypatch):
    a,z,tr,q = fixture()
    base,extra,stats = k.bank(a,z,tr,tr)
    rhs = torch.cos(tr.double())
    original = k.gp.minimize
    def monitor(fn,prior,**kwargs):
        np.testing.assert_allclose(np.exp(prior),[.92/16]*16+[.08])
        assert np.exp(prior).sum() == pytest.approx(1.)
        assert kwargs['bounds']==[(-11.,3.)]*17 and kwargs['options']['maxiter']==40
        return original(fn,prior,**kwargs)
    monkeypatch.setattr(k.gp,'minimize',monitor)
    for arm in k.ARMS:
        model = k.fit(base,extra[arm],tr.flip(0),rhs)
        assert model['residual_max'] < 1e-7 and min(model['scales'].values()) >= .03
        model.update(arm=arm,identity={'uid':'u'})
        (tmp_path/arm).mkdir()
        checksum = run.save_pack(tmp_path/arm/'best.pt',model)
        state = run.load_state(tmp_path,arm,checksum,model['identity'],len(tr))
        with pytest.raises(ValueError,match='wrong fold'):
            run.load_state(tmp_path,arm,checksum,{'uid':'v'},len(tr))
        def infer(block):
            b,e,_ = k.bank(a,z,tr,block,stats)
            return k.predict(state,b,e[arm])
        torch.testing.assert_close(infer(q),torch.cat([infer(block) for block in q.split(1)]))


def test_reject_mispaired_parent_and_wrong_split():
    uid = next(iter(run.GRID))
    s,ft,t,f = run.GRID[uid]
    cfg = dict(run.previous.parent_config(s,ft,t,f),pt_sha='p')
    parent = dict(config=cfg,scaler=dict(mean=[1.],scale=[2.],fit='train',transform='standard'))
    table = [dict(key=str(i)) for i in range(4)]
    info = dict(seed=s,ft=ft,task=t,fold=f,parent=parent,O='o',train=[0,1],test=[3],
                test_identity=run.digest(table[3:]),test_keys=['3'])
    args = (uid,info,dict(train=[0,1],validation=[2],test=[3]),table,{f'P-{s}':'p',f'O-{s}':'o'})
    run.validate_info(*args)
    cfg['fold'] = 4
    with pytest.raises(ValueError,match='wrong parent'):
        run.validate_info(*args)
    cfg['fold'] = f
    info['train'] = [0,2]
    with pytest.raises(ValueError,match='membership'):
        run.validate_info(*args)


def test_freeze_chronology_coverage_and_exclusive_claim(tmp_path,monkeypatch):
    monkeypatch.setattr(run,'OUT',tmp_path)
    assert len(run.GRID)==210
    uid = next(iter(run.GRID))
    reg = dict(time=1.,units={u:dict(test=list(range(167+int(i<180)))) for i,u in enumerate(run.GRID)})
    seal = dict(plan=run.PLAN,registration='id',time=3.,folds=840,rows=141000)
    frozen = dict(plan=run.PLAN,registration='id',time=2.,units={
        u:dict(test=r['test'],input=run.digest(r),centers='b'*64,sha=dict.fromkeys(run.ARMS,'a'*64)) for u,r in reg['units'].items()})
    with pytest.raises(FileNotFoundError):
        run.frozen_registry(reg,'id')
    run.verify_freeze(seal,frozen,reg,'id')
    with pytest.raises(ValueError):
        run.verify_freeze(dict(seal,time=time.time()+60),frozen,reg,'id')
    del frozen['units'][uid]['sha'][run.ARMS[-1]]
    with pytest.raises(ValueError):
        run.verify_freeze(seal,frozen,reg,'id')
    with pytest.raises(ValueError,match='unsealed TEST'):
        run.claim('test',uid)
    run.write(tmp_path/'seal.json',seal)
    run.claim('test',uid)
    with pytest.raises(FileExistsError):
        run.claim('test',uid)


def test_dispatch_does_not_accept_other_devices(monkeypatch):
    assert set(run.GPU)=={2,3}
    dispatch = object.__new__(Dispatcher)
    dispatch.admit = time.time()+30
    monkeypatch.setattr(dispatch,'check',lambda:None)
    for i in (0,1,4,None):
        with pytest.raises(ValueError,match='unregistered launch'):
            dispatch.launch('solve',next(iter(run.GRID)),i)
    with pytest.raises(ValueError):
        deadline('2026-12-16T00:00:00')


def test_paired_error_and_full_precision_gates():
    def scores(v):
        return report.summarize({uid:dict(r2=v) for uid in run.GRID})
    assert scores(.81468)['performance_pass'] and not scores(.81467)['performance_pass']
    assert not scores(.814999)['score_pass']
    with pytest.raises(ValueError):
        report.summarize({})
    arms = {key:dict(**scores(v),errors=dict(common=1.-v,V=0.))
            for key,v in zip(k.ARMS,[.810,.811,.812,.818])}
    pairs = report.compare(arms)
    assert pairs['interaction']['mean'] == pytest.approx(.005)
    assert pairs['supports_order_interaction'] and pairs['primary']['positive_cells']==6
    assert '0.818' in report.markdown(dict(arms=arms,pairs=pairs,delta_D=.001))
    arms['TRUE_CROSS']['errors'] = dict(common=.188,V=0.)
    arms['TRUE_SEP']['errors'] = dict(common=.188,V=.006)
    assert not report.compare(arms)['supports_order_interaction']


def test_single_head_initial_function_gradient_and_mask():
    a,_,tr,q = fixture()
    data,_ = electronic_columns(a,tr,'N11')
    assert data.shape==(17,54) and not data[0].count_nonzero() and not data[1,41:52].count_nonzero()
    for arm in ('N00','N01','N10'):
        x,_ = electronic_columns(a,tr,arm)
        assert torch.equal(data[:,52:],x[:,52:])
        for j,sl in enumerate((slice(41),slice(41,52))):
            assert torch.equal(x[:,sl],data[:,sl]*int(arm[1+j]))
    a['charge'][q] = 1e7
    assert torch.equal(data[tr],electronic_columns(a,tr,'N11')[0][tr])
    b = torch.nn.Module()
    b.head = property_head(.5).eval()
    h = torch.randn(17,256)
    expected = b.head(h).detach()
    old = sum(p.numel() for p in b.parameters())
    stream = torch.get_rng_state()
    wrapper = SingleHead(b,data,list(range(17)))
    assert torch.equal(torch.get_rng_state(),stream)
    assert sum(p.numel() for p in wrapper.parameters())-old==13824
    actual = b.head(torch.cat([h,data],1))
    torch.testing.assert_close(actual,expected)
    actual.sum().backward()
    assert b.head[0].weight.grad[:,256:].norm()>0
    with pytest.raises(ValueError):
        ft_stage(wrapper,'F11','head')


def test_ft_groups_schedules_and_attention():
    b = CompactFT('ADD256')
    wrapper = SingleHead(b)
    for arm in ('F00','F10','F01','F11'):
        opt,_ = ft_stage(wrapper,arm,'head')
        assert sum(p.numel() for p in b.parameters() if p.requires_grad)==(465436 if arm[1]=='1' else 2106396)
        opt,sched = ft_stage(wrapper,arm,'joint')
        assert sum(p.numel() for p in b.parameters() if p.requires_grad)==12084882
        assert not b.encoder3d.mask_token.requires_grad
        assert [g['name'] for g in opt.param_groups]==['N','M','H']
        for step in range(60):
            _,m,h = sched.get_last_lr()
            assert m == pytest.approx(h*(.1 if arm[2]=='1' else 1.))
            if step==9 and arm[2]=='1':
                assert m == pytest.approx(2.544727e-6,rel=1e-5)
            opt.step()  # No gradients or updates. Advance scheduler only.
            sched.step()
    ft_stage(SingleHead(b,loss_arm='L01'),'F00','joint')
    assert all(not p.requires_grad for m in (b.Q2,b.Q3) for p in m.parameters())
    set_operator(b,'DOT256')
    assert not any(layer.attention.add for layer in (*b.o8.layers,*b.encoder3d.layers))
    with pytest.raises(ValueError):
        set_operator(b,'ADD512')
    dot = SourceAttention512(0.)
    add = WideAdditive(dot)
    assert list(dot.parameters())==list(add.parameters())
    src,dst = torch.tensor([0,1,1]),torch.tensor([1,1,0])
    args = (torch.randn(2,512),src,dst,torch.zeros(3,8))
    assert add(*args).shape==(2,512) and not torch.equal(dot(*args),add(*args))


def test_marginal_supervision_uniform_scale_and_permutation():
    y = torch.tensor([0,5,13017,25754])
    stream = torch.get_rng_state()
    joint,chem,shuffle = [BondObjective(name) for name in ('PT-J','PT-C','PT-P')]
    assert torch.equal(torch.get_rng_state(),stream)
    assert torch.equal(chem.table,joint.table) and not torch.equal(chem.table,shuffle.table)
    assert torch.equal(shuffle.table,BondObjective('PT-P').table)
    x = torch.zeros(4,25755,requires_grad=True)
    grads = []
    for obj in (joint,chem,shuffle):
        assert not list(obj.parameters())
        loss = obj(x,y)
        torch.testing.assert_close(loss,torch.full((4,),math.log(25755)))
        grads.append(torch.autograd.grad(loss.sum(),x)[0])
    assert not torch.allclose(grads[0],grads[1]) and not torch.allclose(grads[1],grads[2])


def test_synthetic_fold_train_then_frozen_query(tmp_path,monkeypatch):
    a,z,tr,q = fixture()
    uid = next(iter(run.GRID))
    s,ft,t,f = run.GRID[uid]
    y = np.arange(17,dtype=float)
    rows = [dict(key=str(i),available=bool(i),smiles='*C*') for i in range(17)]
    scaler = dict(fit='train',transform='standard',mean=[6.],scale=[y[:13].std().item()])
    info = dict(task=t,fold=f,seed=s,ft=ft,train=tr.tolist(),test=q.tolist(),parent=dict(scaler=scaler))
    path = tmp_path/f'{t}.npy'
    np.save(path,a.pop('sorted').numpy())
    reg = dict(units={uid:info},sorted={t:run.sha256(path)})
    monkeypatch.setattr(run,'OUT',tmp_path)
    monkeypatch.setattr(run,'registered',lambda:(reg,'fake'))
    monkeypatch.setattr(run.parent,'bind_inputs',lambda *_:(rows,a))
    monkeypatch.setattr(run.parent,'parent_model',lambda *_:None)
    monkeypatch.setattr(run.parent,'ordering',lambda *_:None)
    monkeypatch.setattr(run,'features',lambda *_:z)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','')
    monkeypatch.setattr(torch.cuda,'max_memory_allocated',lambda:0)
    calls = []
    def forward(_,table,idx):
        calls.append(idx)
        return z[idx,0]
    def labels(task,fold,idx,table,role):
        assert info[role]==idx and (task,fold)==(t,f)
        if role=='test':
            assert len(run.previous.lines(tmp_path/'test'/uid/'calls.jsonl'))==4
        return y[idx]
    monkeypatch.setattr(run.parent,'forward',forward)
    monkeypatch.setattr(run,'read_y',labels)
    with pytest.raises(FileNotFoundError):
        run.worker('test',uid)
    run.worker('solve',uid)
    assert calls==[info['train']]
    rec = run.read_json(tmp_path/'solve'/uid/'complete.json')
    entry = dict(sha={a:r['sha'] for a,r in rec['arms'].items()},centers=rec['centers'])
    run.write(tmp_path/'seal.json',dict(sha256='fake'))
    monkeypatch.setattr(run,'frozen_registry',lambda *_:({'units':{uid:entry}},{'sha256':'fake'}))
    run.worker('test',uid)
    with pytest.raises(FileExistsError):
        run.worker('test',uid)
    assert calls==[info['train'],info['test']]
    for arm in run.ARMS:
        assert len((tmp_path/'test'/uid/arm/'predictions.csv').read_text().splitlines())==5
