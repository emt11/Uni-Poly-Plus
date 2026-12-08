"""Final-only checks against the registered GPU0 campaign artifacts."""
import json
from pathlib import Path

import numpy as np
import torch

from src.modules import ua3d_base_ptmid_r1 as model

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT/'configs/ua3d_base_ptmid_r1_gpu0.json').read_text())
OUT = ROOT/CFG['output']


def read(path):
    return json.loads((OUT/path).read_text())


def test_midpoint_and_initialization():
    torch.set_num_threads(2)
    midpoint = torch.load(OUT/'initialization/midpoint.pt', map_location='cpu', mmap=True, weights_only=False)
    sources = [ROOT/CFG['source']/'pretrain/R42_A/deploy.pt', ROOT/CFG['parent']/'pretrain/P_FP/deploy.pt']
    assert midpoint['paths'] == list(map(str,sources))
    a,b = [torch.load(path,map_location='cpu',mmap=True,weights_only=False) for path in sources]
    head = torch.load(ROOT/CFG['source']/'initialization/R42_A/heads/eea/fold0.pt',map_location='cpu',weights_only=False)
    control = model.initialize_ft(a,head,'eea',0,'C0_GPU0')
    candidate = model.initialize_ft(midpoint,head,'eea',0,'MID50')
    assert len(midpoint['state_dict']) == 208
    for key, val in candidate.state_dict().items():
        if key.startswith(('fusion.','head.')):
            assert torch.equal(val,control.state_dict()[key])
        else:
            assert torch.equal(val,.5*a['state_dict'][key] + .5*b['state_dict'][key])
    for stage in ('head','joint'):
        _, cg = model.base.optimizer_ft(control,stage)
        _, mg = model.base.optimizer_ft(candidate,stage)
        assert cg == mg


def test_selection():
    registry = read('registry/canonical.json')['units']
    decision = read('selection/decision.json')
    def matrix(arm):
        return np.array([[registry[f'{arm}/{t}/{f}']['metrics']['r2'] for f in CFG['folds']] for t in CFG['tasks']])
    c, m = matrix('C0_GPU0'), matrix('MID50')
    expected = decision['candidates']['MID50']
    np.testing.assert_allclose(np.mean(m, axis=1)-np.mean(c, axis=1),
                               [expected['task_deltas'][t] for t in CFG['tasks']], atol=1e-15,rtol=0)
    gains = [np.delete(m-c,f,axis=1).mean() for f in CFG['folds']]
    np.testing.assert_allclose(gains,expected['leave_fold_out_gains'],atol=1e-15,rtol=0)
    gain=m.mean(axis=1).mean()-c.mean(axis=1).mean()
    assert abs(expected['gain']-gain)<1e-15
    assert decision['selected'] == ('MID50' if gain >= .005 and (m.mean(1)-c.mean(1)).min() >= -.010 and min(gains)>0 else None)


def test_serial_execution_and_formal_scope():
    jobs,budget,decision,result = [read(name+'.json') for name in ('jobs','budget','selection/decision','results')]
    assert budget['pt_starts']==0 and jobs[0]['kind']=='prepare' and jobs[-1]['kind']=='cpu'
    for earlier,later in zip(jobs,jobs[1:]):
        assert earlier['ended_unix'] <= later['started_unix']
        if earlier['kind'] in ('train','test'):
            assert earlier['physical_gpu']==0
    assert all(budget[k]<=limit for k,limit in CFG['limits'].items())
    freeze = OUT/'selection/final_frozen.json'
    if decision['selected'] is None:
        assert not freeze.exists() and budget['ft_completed']==70 and budget['test_starts']==0
        assert result['target_met'] is result['performance_pass'] is None
        assert result['formal_status']=='未完成/不可比较'
    else:
        frozen=read(freeze)
        assert read('selection/confirmation.json')['passed']
        assert len(frozen['units'])==budget['ft_completed']==budget['test_completed']==105
        assert all(j['started_unix']>=frozen['frozen_unix'] for j in jobs if j['kind']=='test')
        assert result['formal_status']=='COMPLETE' and result['formal_prediction_repro_pass']
        macros=[result['formal'][r]['macro'] for r in ('MID50','MID50_REPRO')]
        assert result['target_met']==(min(macros)>=CFG['target'])
        assert result['performance_pass']==(min(macros)>=.814675462276949)
