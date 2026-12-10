"""Check GPU contract, matrix, mask and paper step indexing on CPU."""
import json
import numpy as np
import torch

from scripts.base_surface_protocol_r3_contract import CFG, GPUS, PROTOCOLS, SEEDS, SURFACES, assignments, recipe
from scripts.base_surface_protocol_r3_fold import Pool, SurfaceGate, optimizer_for, target_scaler
from scripts.base_surface_protocol_r3_analysis import decision
from scripts.base_optimization_r1_fold import MatchedBase, scheduler_for
from src.modules.ua3m_paperfuse import Tmol3MGating

torch.set_num_threads(1)
assert GPUS==(2,)
assert len(assignments(SURFACES,SEEDS))+len(assignments(PROTOCOLS,(42,)))==315
parent = dict(scaler=dict(mean=[1.],scale=[2.],fit='train',transform='standard'))
reg = dict(parents={'egc/0':parent,'xc/0':parent},execution_commit='check')
for name,task in [('P1','egc'),('P2','egc'),('P3','egc'),('P3','xc')]:
    cfg = recipe(f'{name}-seed42',task,0,reg)
    model = MatchedBase(cfg['fit'])
    opt,_ = optimizer_for(model,'head',cfg)
    trainable = {n for n,p in model.named_parameters() if p.requires_grad}
    if name!='P2':
        assert trainable and all(k.startswith('head.') for k in trainable)
    if name=='P3':
        opt,_ = optimizer_for(model,'joint',cfg)
        schedule = scheduler_for('joint',opt,cfg['fit'])
        initial = schedule.get_last_lr()
        schedule.step(0)
        assert initial==schedule.get_last_lr()
        schedule.step(1)
        assert all(a>b for a,b in zip(initial,schedule.get_last_lr()))
        if task=='xc':
            assert cfg['fit']['native_lr']==.0002 and target_scaler(cfg)['transform']=='identity'
        else:
            assert cfg['fit']['epochs']==60 and cfg['fit']['weight_decay']==cfg['fit']['head_dropout']==0
class B:
    surface = (torch.rand(2,3,28),torch.ones((2,3),dtype=torch.long),
               torch.tensor([[True,False,True],[False,False,False]]),None)
p = Pool()
x,av = p(B())
assert av.tolist()==[True,False] and torch.count_nonzero(x[1])==0
b = Tmol3MGating()
z = [torch.rand(2,256) for _ in range(3)]
valid = torch.tensor([[True,True,True],[True,False,True]])
y,w = b(z,valid)
yy,ww = SurfaceGate(b)([*z,x*0],torch.cat([valid,torch.zeros(2,1,dtype=torch.bool)],1))
torch.testing.assert_close(y,yy)
torch.testing.assert_close(w,ww[:,:3])
base = dict(macro=.003,task_mean={t:.003 for t in ('eea','egb','egc','ei','eps','nc','xc')},
            fold_macro=[.003]*5)
assert json.loads(json.dumps(decision([base],.002)))['eligible']
assert not decision([{**base,'fold_macro':[1,1,0,0,0]}],.002)['eligible']
print('PASS matrix, GPU2, strict head, CAWR indexing, target transform, masking and joint gate')
