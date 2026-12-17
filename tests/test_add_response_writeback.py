from pathlib import Path
import torch
import pytest
from scripts.add_response_common import configuration
from scripts.add_response_writeback import snapshot,publish_best
from src.modules.add_response import AddResponse
from src.modules.glt_dual import strict_module_state


def test_actual_state_independence_and_rng(tmp_path):
    cfg=configuration('KD','F',42,'eea',0)
    load=lambda path:torch.load(path,map_location='cpu',weights_only=False,mmap=True)
    model=AddResponse(cfg,load(cfg['pt']),load(cfg['head']))
    summary=dict(epoch=7,config=cfg,stage='head',validation={'rmse':0.23},estimator='BEST')
    torch.save(dict(**summary,state_dict=model.state_dict()),tmp_path/'reference.pt')
    rng=torch.get_rng_state()
    params=snapshot(model)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1)
    publish_best(tmp_path,summary,params)
    assert torch.equal(rng,torch.get_rng_state())
    pack=load(tmp_path/'best.pt')
    old=load(tmp_path/'reference.pt')
    assert pack['config']==old['config']
    strict_module_state(model,pack['state_dict'])
    for name,tensor in model.state_dict().items():
        assert torch.equal(tensor,old['state_dict'][name])
    with pytest.raises(ValueError):
        publish_best(tmp_path,summary,params)


def test_invalid_best_never_publishes(tmp_path):
    with pytest.raises(ValueError):
        publish_best(tmp_path,{},dict(invalid=torch.tensor(float('nan'))))
    assert not (tmp_path/'best.pt').exists()
