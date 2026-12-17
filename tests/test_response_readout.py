"""Registration checks for cyclic coordinates and the response readout."""
import numpy as np
import pytest
import torch
from scripts.response_axis import sequences
from scripts.response_gp import objective,fit,predict


@pytest.mark.parametrize('left,right',[
    ('*C*','*CCC*'),('*CCO*','*COC*'),('*CCO*','*OCC*'),
    ('*C(C)CO*','*C(C)COC(C)CO*'),('*c1ccc(*)s1','*c1ccc(-c2ccc(*)s2)s1')])
def test_axis(left,right):
    np.testing.assert_array_equal(sequences(left),sequences(right))


def test_reml_derivative():
    rng=np.random.default_rng(333)
    x=rng.normal(size=(3,16,5))
    m=(x@x.transpose(0,2,1)).reshape(3,-1)
    y=rng.normal(size=16)
    p=np.arange(4)*(-.3)
    def eval_at(w):
        return objective(w,m,y,np.zeros(4))
    analytic=eval_at(p)[1]
    numeric=[(eval_at(p+d)[0]-eval_at(p-d)[0])/2e-5 for d in np.eye(4)*1e-5]
    np.testing.assert_allclose(analytic,numeric,atol=1e-7)


def test_training_isolation():
    torch.manual_seed(32)
    n=18
    a={name:torch.randn(n,4,dtype=torch.double) for name in
       'comp backbone density homo lumo gap frontier charge response tensor local shuffled'.split()}
    a.update({k:torch.rand(n,6) for k in ('O','A','M')})
    a.update(fp=torch.eye(n),gram=torch.eye(n),ground=torch.arange(n)>0,valid=torch.arange(n)>1)
    a['M'][0]=0
    z=torch.randn(n,7)
    idx=torch.arange(13)
    ids=list(map(str,idx.tolist()))
    y=torch.randn(13,dtype=torch.double)
    s=fit('L',a,z,idx,ids,y)
    x=predict(s,'L',a,z,idx,torch.arange(13,15))
    a['comp'][15:]+=1.e4
    a['tensor'][0:2]+=1.e4
    z[15:]*=100
    t=fit('L',a,z,idx,ids,y)
    torch.testing.assert_close(s['alpha'],t['alpha'],rtol=0,atol=1e-12)
    torch.testing.assert_close(predict(t,'L',a,z,idx,torch.arange(13,15)),x,atol=1e-12,rtol=0)
