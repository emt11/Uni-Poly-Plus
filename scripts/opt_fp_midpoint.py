"""Form the registered 50:50 transferable parameter estimate before downstream fitting."""
from pathlib import Path
import time

import torch
from scripts.opt_pt_suite import OUT,PLAN,SCHEMA,initialize_ft
from scripts.pretrain_ua3d_base_scratch3_r1 import checkpoint
from src.modules import ua3d_base_scratch3_r1 as base


def midpoint(arms,head,batch):
    parents={k:v['checkpoint'] for k,v in arms.items()}
    left,right=(torch.load(parents[a],map_location='cpu',weights_only=False,mmap=True)
                for a in ('STANDARD','FP_AUX'))
    a=initialize_ft(left,head,'eea',0,'STANDARD').state_dict()
    b=initialize_ft(right,head,'eea',0,'FP_AUX').state_dict()
    if a.keys()!=b.keys() or not base.exact_compare(left['ft_fusion_state'],right['ft_fusion_state'])['equal']:
        raise ValueError('endpoint transfer identity')
    state={}
    for name,x in a.items():
        y=b[name]
        if name.startswith(('fusion.','head.')):
            if not torch.equal(x,y):
                raise ValueError('unmatched property initialization')
            continue
        if x.dtype!=torch.float32 or y.dtype!=x.dtype or x.shape!=y.shape:
            raise ValueError('midpoint source schema')
        state[name]=.5*x+.5*y
        if not torch.isfinite(state[name]).all():
            raise FloatingPointError('midpoint value')
    if len(state)!=208:
        raise ValueError('unexpected number of transferable tensors')
    pack=dict(plan=PLAN,schema=SCHEMA,arm='MIDPOINT',step=10000,seed=42,alpha=.5,parents=parents,
              ft_fusion_state=left['ft_fusion_state'],state_dict=state)
    model=initialize_ft(pack,head,'eea',0,'MIDPOINT').eval()
    with torch.no_grad():
        prediction=model(batch)
    if prediction.shape!=(4,) or not torch.isfinite(prediction).all():
        raise ValueError('fixed midpoint transfer')
    path=OUT/'midpoint.pt'
    if path.exists():
        old=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
        if not base.exact_compare(old,pack)['equal']:
            raise ValueError('existing midpoint does not match the two audited endpoints')
    else:
        checkpoint(path,pack)
    return dict(checkpoint=str(path),parents=parents,alpha=.5,time=time.time(),additional_updates=0)
