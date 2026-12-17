"""CPU only. No training steps and no TEST targets."""
import torch
import pytest

from scripts.add_response_common import (OUT, ROOT, CACHE, SOURCE, SPLITS, GPU_UUIDS, read_json,
    configuration, inventory, sha256)
from scripts.add_response_controller import claim, pt_inventory
from scripts.add_response_manifest import earliest
from scripts.add_response_features import load_features
from src.dataset.ua3d_base_scratch3_r1 import Data, loader
from src.dataset.balanced_finetune import balanced_train_loader
from src.modules.add_response import AddResponse
from src.modules.compact_attention import CompactFT


def test_counts_and_matching():
    early, late = inventory('p123'),inventory('p5')
    assert len(early)==1680 and len(late)==1190 and not set(early)&set(late)
    assert [x['key'] for x in pt_inventory()]==['P42','P142','P242','P342','P42replica']
    for cfg in (*early.values(),*late.values()):
        assert cfg['uuid']==GPU_UUIDS[cfg['physical_gpu']]
        assert cfg['ft']['phead']==(.5 if cfg['arm'] in ('A50','B50') else .1 if cfg['arm'] in ('A10','B10') else .3)
    assert len({x['physical_gpu'] for x in early.values()})==4


def test_shared_locks_do_not_overbook(tmp_path, monkeypatch):
    monkeypatch.setattr('scripts.add_response_controller.ROOT',tmp_path)
    slots = [claim([0],'ft') for _ in range(3)] + [claim([0],'test'), claim([0],'pt'), claim([0],'pt')]
    assert all(slots) and claim([0],'test') is None and claim([0],'ft') is None and claim([0],'pt') is None
    for lease, _, _ in slots:
        lease.close()


def test_best_and_tie_rules():
    history=[dict(epoch=i,stage='head' if i<=10 else 'joint',metrics=dict(rmse=0 if i in (7,42) else i))
             for i in range(1,71)]
    assert earliest(history)['epoch']==7
    with pytest.raises(ValueError):
        earliest(history[:-1])


def test_permutation_and_tail():
    class Example:
        train=list(range(2163))
        def __getitem__(self,i):
            return i
    for seed in (42,43):
        a,b=loader(Example(),Example.train,True,seed),balanced_train_loader(Example(),seed)
        a.collate_fn=b.collate_fn=list
        for _ in range(2):
            x,y=list(a),list(b)
            assert sum(x,[])==sum(y,[]) and len(x)==len(y) and len(x[-1])==3 and min(map(len,y))==23


def archive(path):
    return torch.load(path,map_location='cpu',mmap=True,weights_only=False)


@pytest.mark.parametrize('source',['F','R'])
def test_real_train_forward(source):
    cfg=configuration('A50',source,42,'egb',0)
    pt,head=archive(cfg['pt']),archive(cfg['head'])
    old=CompactFT('ADD256')
    state={k:v for k,v in pt['state_dict'].items() if not k.startswith(('atom_head.','line_head.'))}
    state.update({'fusion.'+k:v for k,v in pt['ft_fusion_state'].items()})
    state.update({'head.'+k:v for k,v in head['state_dict'].items()})
    old.load_state_dict(state,strict=True)
    old.stage='joint'
    ds=Data('egb',0,False,ROOT/SOURCE,ROOT/SPLITS,CACHE)
    try:
        chosen=sorted(ds.train,key=lambda i: ds.cache.rows['egb'][ds.indices[i]]['available'])[:6]
        batch=next(iter(loader(ds,chosen)))
        with torch.no_grad():
            reference,_,clean=old.eval().predict(batch)
            for arm in ('A50','A30','B10','Q30','G0','K0','GD','KD','KS'):
                actual=configuration(arm,source,43,'egb',0)
                model=AddResponse(actual,pt,head)
                model.stage='joint'
                if actual['features']:
                    model.bind_features(*load_features(OUT/'features','egb',0,arm,'cpu'), ds)
                assert model.head[2].p==actual['ft']['phead']
                pred,_,z=model.eval().predict(batch)
                assert torch.isfinite(pred).all()
                assert all(torch.equal(x,y) for x,y in zip(clean,z,strict=True))
                if not actual['features']:
                    assert torch.equal(reference,pred)
                if arm=='Q30':
                    assert sum(p.numel() for name,p in model.named_parameters() if name.endswith('gamma'))==96
    finally:
        ds.close()
