"""Preserve an independent CPU BEST without repeatedly rewriting a full weight file."""
from collections import OrderedDict
import torch


def snapshot(module):
    state=module.state_dict()
    result=OrderedDict((key,value.detach().to('cpu',copy=True)) for key,value in state.items())
    result._metadata = state._metadata
    return result


def publish_best(folder,summary,params):
    path=folder/'best.pt'
    tmp=folder/'best.tmp'
    if path.exists() or tmp.exists() or not params:
        raise ValueError('missing snapshot or occupied BEST')
    with tmp.open('xb') as stream:
        torch.save(dict(**summary,state_dict=params),stream)
    check=torch.load(tmp,weights_only=True,map_location='cpu',mmap=True)
    loaded=check.pop('state_dict')
    if check!=summary or loaded.keys()!=params.keys() or any(
            x.dtype!=loaded[k].dtype or not torch.isfinite(x).all() or not torch.equal(x,loaded[k])
            for k,x in params.items()):
        raise ValueError('BEST readback mismatch')
    tmp.replace(path)
