"""Targeted CPU checks. Synthetic arithmetic only, no property fitting."""
import numpy as np
import pytest
import torch

from scripts.chain_features import dense
from scripts.chain_geometry import radial
from scripts.chain_readout import embedding_kernel, gram_matrix, solve
from scripts.periodic_readout import periodic_counts, kernel, features, ridge_system
from scripts.readout_inputs import ENDPOINTS, FrozenEncoder, extract, training_rows
from src.dataset.balanced_finetune import balanced_train_loader
from src.dataset.ua3m_paperfuse import loader


def test_periodic():
    for a, b in [('*C*','*CCC*'), ('*CO*','*OCOC*'), ('*CCO*','*OCC*')]:
        assert periodic_counts(a)==periodic_counts(b)
    assert periodic_counts('*CCOO*') != periodic_counts('*COCO*')
    np.testing.assert_allclose(np.linalg.norm(dense(periodic_counts('*C*')).reshape(2,-1),axis=1),1)
    with pytest.raises(ValueError):
        periodic_counts('*CCC')


def test_system():
    block = features(['*CC*','*CO*','*C(F)C*','*C*'])
    gram = kernel(block,block)
    rhs = np.arange(4,dtype=float)
    x,b = ridge_system(gram,rhs)
    tx,tb = solve(torch.tensor(gram),torch.tensor(rhs))
    np.testing.assert_allclose(x,tx,atol=1e-10)
    assert abs(b-tb)<1.e-10 and np.linalg.eigvalsh(gram).min() > -1e-10
    with pytest.raises(ValueError):
        ridge_system(gram, np.full(4,np.nan))
    z=torch.arange(12,dtype=torch.float64).reshape(4,3)
    p=gram_matrix('P',torch.tensor(gram),z,{},[0,1,2],[3])
    g=gram_matrix('G',torch.tensor(gram),z,{'D':torch.zeros_like(z)},[0,1,2],[3])
    torch.testing.assert_close(g,.75*p)
    torch.testing.assert_close(embedding_kernel(z[:3],z[:3]),embedding_kernel(z[:3]+1,z[:3]+1))


def test_distribution():
    args=([6,6,6],np.array([-1,0,1]),np.array([[0,1],[1,2]]))
    x=np.array([[-1.,0,0],[0,0,0],[2.,0,0]])
    y=x[::-1]
    s,m,d=radial(*args,[x,y])
    # Identical pooled histograms, different distances at each specific image.
    np.testing.assert_allclose(m,s)
    assert np.linalg.norm(d[len(m):])>0
    np.testing.assert_allclose(d,radial(*args,[-y+3,-x+3])[2])
    assert np.count_nonzero(radial(*args,[x])[2][len(m):])==0


@pytest.mark.parametrize('n',[1,24,25,244,245,2163])
def test_order(n):
    class Data:
        train=list(range(n))
        def __getitem__(self,i):
            return i
    a,b=loader(Data(),Data.train,True,42),balanced_train_loader(Data(),42)
    a.collate_fn=b.collate_fn=list
    for _ in range(3):
        x,y=list(a),list(b)
        assert len(x)==len(y) and sum(x,[])==sum(y,[])
        assert max(map(len,y))<=24 and np.ptp(list(map(len,y)))<=1


@pytest.mark.parametrize('name',ENDPOINTS)
def test_frozen(name):
    rows=training_rows('egb',0)
    row=[next(r for r in rows if r['available']==value) for value in (True,False)]
    e=FrozenEncoder(name)
    b=extract(row,e)
    assert b.z.shape==(2,3,256) and not b.z[1,1].any()
    assert np.isfinite(kernel(b,b)).all()
    np.testing.assert_array_equal(b.z,extract(row,e).z)
