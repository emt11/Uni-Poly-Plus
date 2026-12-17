"""No real labels, model training, or formal TEST calls."""
import pytest
import torch

from scripts import chainmap_kernel as km
from scripts.chainmap_common import ARMS,FOLDS,SEEDS,TASKS,TUNES,write
from scripts.chainmap_gp import save_csv,save_pack,read_weights
from scripts.chainmap_stages import unit
from scripts.chainmap_summary import aggregate,md
from scripts.chainmap_topology import REL_DIMS,SINGLE_DIMS
from scripts.ph_stability_eval import prediction_scores


def fixture():
    gen=torch.Generator().manual_seed(33)
    n=17
    def matrix(dim):
        return torch.randn(n,dim,dtype=torch.float64,generator=gen)
    arrays={k:matrix(4) for k in ('O','M','comp','density','backbone','homo','lumo','gap','frontier',
                    'charge','response','tensor','W','W0','W1','H0','H1','S','S0','S1')}
    arrays.update(gram=torch.eye(n,dtype=torch.float64),fp=torch.eye(n,dtype=torch.float64),H=matrix(REL_DIMS[0]))
    for key in ('hasH','hasS','ground','valid','hasC0'):
        arrays[key]=torch.arange(n)>0
    arrays['hasH'][1]=False
    return arrays,matrix(4),torch.arange(13),torch.arange(13,n)


def test_exact_intervention_policy_and_valid_psd():
    arrays,z,train,_=fixture()
    terms=km.bank(arrays,z,train,train)
    control=km.slots('C')
    for arm in ('W','H','S','J'):
        change={k for k,v in km.slots(arm).items() if v!=control[k]}
        assert change=={s+'_pair' for s in ('WHS' if arm=='J' else arm)}
    assert all(v['max_abs']>0 for v in km.contrast(terms).values())
    for m in terms.values():
        torch.testing.assert_close(m,m.T)
        assert torch.linalg.eigvalsh(m).min()>-1e-8


def test_standardization_excludes_query_and_missing_columns():
    arrays,z,train,query=fixture()
    initial=km.bank(arrays,z,train,train)
    for name,x in arrays.items():
        if x.ndim==2:
            x[query]=1.e7
    arrays['H'][1,SINGLE_DIMS:]=1.e7
    arrays['H'][0]=1.e7
    for k in ('S','H0','H1','S0','S1'):
        arrays[k][0]=1.e7
    z[query]=-1.e6
    altered=km.bank(arrays,z,train,train)
    for name,x in initial.items():
        torch.testing.assert_close(altered[name],x,rtol=0,atol=0)
    arrays['H'][1,:SINGLE_DIMS]=1.e7
    assert not torch.equal(initial['H'],km.switched('H',arrays,train,train))


def test_reference_equivalence_and_ordered_roundtrip(tmp_path):
    arrays,z,train,query=fixture()
    ids=[str(i) for i in train.tolist()]
    pilot=torch.tensor(sorted(range(len(ids)),key=ids.__getitem__))
    y=torch.cos(train.double())
    terms=km.bank(arrays,z,train,train)
    qbank=km.bank(arrays,z,train,query)
    reference=km.reference.fit('D',arrays,z,train,ids,y)
    for arm in ('D','C','J'):
        solution=km.fit(arm,terms,pilot,y)
        file=tmp_path/(arm+'.pt')
        s=save_pack(file,solution)
        data=read_weights(file,s)
        observed=km.predict(data,arm,qbank)
        assert list(data['weights'])==list(km.slots(arm))
        assert torch.isfinite(observed).all()
        if arm=='D':
            torch.testing.assert_close(observed,km.reference.predict(reference,'D',arrays,z,train,query),
                                       atol=1.e-9,rtol=1.e-9)
        with pytest.raises(ValueError,match='changed input'):
            read_weights(file,'0'*64)


def test_formal_file_identity_and_exclusive_write(tmp_path):
    path=tmp_path/'predictions.csv'
    rows=[dict(key='a'*64,smiles='*C*',available=True),dict(key='b'*64,smiles='*O*',available=False)]
    cohort=dict(folds={0:dict(test=[0,1])},rows=[
        dict(label=float(i),sample_key=x['key'],geometry_status='PASS' if x['available'] else 'MISSING')
        for i,x in enumerate(rows)])
    args=(path,'J',dict(task='eea',seed=142,ft=43,fold=0),rows,[0,1],[0.,1.],[.25,.75])
    save_csv(*args)
    scores=prediction_scores(path,cohort,0)
    assert scores['r2']==.75 and scores['rows']==2 and scores['geometry_missing']==1
    with pytest.raises(FileExistsError):
        save_csv(*args)
    path.write_text(path.read_text().replace('b'*64,'a'*64))
    with pytest.raises(ValueError,match='sample key'):
        prediction_scores(path,cohort,0)
    write(tmp_path/'freeze.json',{'x':1})
    with pytest.raises(FileExistsError):
        write(tmp_path/'freeze.json',{'x':2})


def test_score_rules_use_full_precision_and_require_every_cell():
    grid={a+'/'+unit((s,t,k,f)):dict(r2=.8100001 if a=='J' else .8099999)
          for a in ARMS for s in SEEDS for t in TUNES for k in TASKS for f in FOLDS}
    scores=aggregate(grid)
    assert scores['target_met'] and not scores['arms']['C']['target_met'] and not scores['performance_pass']
    assert not scores['main_gain'] and scores['comparisons']['J-C']['positive']==6
    assert len(scores['arms']['J']['cells'])==6 and scores['stable']
    assert 'J−C' in md(scores)
    grid.pop('J/42-42-egc-4')
    with pytest.raises(ValueError,match='missing'):
        aggregate(grid)


def test_handoff_rejects_partial_failed_or_repeated_units():
    from scripts.chainmap_common import PLAN
    from scripts.chainmap_handoff import completed
    jobs={'r1-02--suite-base':dict(name='suite-base',exit=1),
          'r1-02a--suite-base':dict(name='suite-base',exit=0),
          'rev--fit-a':dict(name='fit-a',exit=0)}
    end=dict(plan=PLAN,revision='rev',stage='train',status='PHASE_COMPLETE',
             active=[],failed=['r1-02--suite-base'],completed=2)
    def gate(data,code=0,status=end):
        return completed(status,end,code,'rev','train',data)
    assert gate(jobs)=={'suite-base','fit-a'}
    for bad in (None,1,0):
        with pytest.raises(ValueError):
            gate({**jobs,'other--fit-a':dict(name='fit-a',exit=bad)})
    with pytest.raises(ValueError):
        gate(jobs,1)
    with pytest.raises(ValueError):
        gate(jobs,status=dict(end,active=['rev--fit-a']))


def test_handoff_partial_freeze_cannot_authorize_test(tmp_path,monkeypatch):
    from scripts import chainmap_handoff as hand
    monkeypatch.setattr(hand,'OUT',tmp_path)
    write(tmp_path/'registration.json',dict(plan=hand.PLAN,units={'a':dict(test_keys=['X'])}))
    sha=hand.sha256(tmp_path/'registration.json')
    write(tmp_path/'registered.json',dict(time=1,sha256=sha))
    write(tmp_path/'frozen.json',dict(time=2,plan=hand.PLAN,registration=sha,
        units={'a':dict(sha=dict.fromkeys(ARMS,'abc'),test_keys=['X'])}))
    with pytest.raises(FileNotFoundError):
        hand.freeze_check({'a'})
    seal=dict(time=3,plan=hand.PLAN,registration=sha,n=1470,rows=246750,
              sha256=hand.sha256(tmp_path/'frozen.json'))
    write(tmp_path/'seal.json',seal)
    assert hand.freeze_check({'a'})==seal
    with pytest.raises(ValueError):
        hand.freeze_check({'a','b'})
    (tmp_path/'frozen.json').write_text('{}')
    with pytest.raises(ValueError,match='changed input'):
        hand.freeze_check({'a'})


def test_handoff_reboot_requires_all_four_matching_retries():
    from scripts.chainmap_handoff import completed, INTERRUPTED, PLAN, TRAIN
    jobs = {'r1-02--suite-base':dict(name='suite-base',exit=1),
            'r1-02a--suite-base':dict(name='suite-base',exit=0)}
    for key in INTERRUPTED:
        name = key.split('--')[1]
        jobs[key] = dict(name=name, exit='UNKNOWN_REBOOT', actual_exit=None, end_time=1.,
                         end_is_reconciliation=True, cmd=[name])
        jobs[TRAIN+'--'+name] = dict(name=name,exit=0,time=2.,cmd=[name])
    end = dict(plan=PLAN,revision=TRAIN,stage='train',status='PHASE_COMPLETE',active=[],
               failed=['r1-02--suite-base',*INTERRUPTED],completed=5)
    assert len(completed(end,end,0,TRAIN,'train',jobs)) == 5
    for key in INTERRUPTED:
        retry = TRAIN+'--'+jobs[key]['name']
        for change in [dict(cmd=['wrong']),dict(exit=None),dict(time=.5)]:
            with pytest.raises(ValueError):
                completed(end,end,0,TRAIN,'train',{**jobs,retry:dict(jobs[retry],**change)})
