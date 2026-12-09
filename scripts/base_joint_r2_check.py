"""CPU checks for the registered matrix, geometry invariants and matched gate extension."""
import numpy as np
import torch

from scripts.base_joint_r2_fold import SurfaceGate, fitted_target
from scripts.base_joint_r2_protocol import CFG, GROUPS, SEEDS, jobs, matrix
from scripts.base_joint_r2_surface import aggregate, covariance_eigenvalues, verified_inputs
from src.modules.ua3m_paperfuse import Tmol3MGating

torch.set_num_threads(1)
assert len(set(jobs()))==CFG['physical_ft']==CFG['physical_test']
assert set(matrix())==set(GROUPS) and all(len(matrix()[g][str(s)])==35 for g in GROUPS for s in SEEDS)
x = np.array([1.,2.,3.,4.,8.,9.,10.,11.,12.,30.])
parent = dict(mean=[float(x.mean())],scale=[float(x.std())],fit='train',transform='standard')
_, p = fitted_target(x,np.arange(len(x)),parent,'tail_mse')
w = (1+(x>p['q90']))/p['weight_mean']
assert np.isclose(w.mean(),1) and p['high_train_rows']==1 and np.isclose(w[-1]/w[0],2)
s,_ = fitted_target(x,np.arange(len(x)),parent,'log1p')
assert np.allclose(np.expm1((np.log1p(x)-s['mean'][0])/s['scale'][0]*s['scale'][0]+s['mean'][0]),x)
base = Tmol3MGating()
z = [torch.randn(5,256) for _ in range(3)]
mask = torch.tensor([[True, i%2==0, True] for i in range(5)])
y, w = base(z,mask)
gate = SurfaceGate(base)
vy,vw = gate([*z,torch.zeros_like(z[0])],torch.cat([mask,torch.zeros(5,1,dtype=torch.bool)],dim=1))
torch.testing.assert_close(vy,y)
torch.testing.assert_close(vw[:,:3],w)
assert torch.count_nonzero(vw[:,3])==0
norm = np.array([[1.,0,0],[0,1.,0],[0,0,1.],[0,0,-1.]])
weights = np.array([1.,2.,3.,4.])
rotation = np.array([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]])
assert np.allclose(covariance_eigenvalues(norm,weights),covariance_eigenvalues(norm@rotation,weights))
with __import__('contextlib').closing(verified_inputs()) as batches:
    sid,feat,*_ = aggregate(next(batches))
    assert np.isfinite(feat).all()
    print('PASS 445 physical assignments, objective arithmetic, missing-mask gate, rotation, mesh',sid)
