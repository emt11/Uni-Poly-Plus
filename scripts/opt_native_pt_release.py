"""Verify independently trained PT arms and each actual terminal-to-FT transfer."""
from collections import Counter
from contextlib import ExitStack
from itertools import zip_longest
import json
from pathlib import Path
import time

import torch
from scripts.opt_pt_suite import ITEM,PT_ARMS as ARMS,OUT,PLAN,SCHEMA,INITIAL,initialize_ft
from scripts.path_degree_fold import SOURCE,dataset
from scripts.run_ua3d_base_ptmid_r1 import read,write
from src.dataset.ua3d_base_scratch3_r1 import loader


def main():
    torch.set_num_threads(1)
    jobs=read(OUT/'pt_jobs.json')
    if set(jobs['successful'])!=set(ARMS) or (OUT/'pt_frozen.json').exists():
        raise ValueError('PT release inventory')
    initial=torch.load(INITIAL,map_location='cpu',mmap=True,weights_only=False)
    head=torch.load(SOURCE/'initialization/R42_A/heads/eea/fold0.pt',map_location='cpu',mmap=True,weights_only=False)
    ds=dataset('eea',0,False)
    try:
        batch=next(iter(loader(ds,ds.train[:4])))
    finally:
        ds.close()
    arms={}
    dirs=[]
    accumulated={arm:Counter() for arm in ARMS}
    narrow_start=None
    for arm in ARMS:
        job=jobs['successful'][arm]
        folder=Path(job['folder'])
        dirs.append(folder)
        state=read(folder/'consumption.json')
        if (job['exit'],state['status'],state['completed_updates'],state['presentations'])!=(0,'COMPLETE',10000,10080000):
            raise ValueError('PT trajectory incomplete')
        start=torch.load(folder/'step0.pt',map_location='cpu',mmap=True,weights_only=False)
        for name,value in initial['state_dict'].items():
            if ITEM=='15' and name.startswith('line_head.') and arm!='JOINT256':
                continue
            if ITEM=='26' and arm!='WIDE512' and value.shape!=start['state_dict'][name].shape:
                continue
            if not torch.equal(value,start['state_dict'][name]):
                raise ValueError('unregistered PT initial parameter change')
        if ITEM=='26' and arm=='DOT256':
            narrow_start=start['state_dict']
        if ITEM=='26' and arm=='ADD256':
            if narrow_start is None or narrow_start.keys()!=start['state_dict'].keys() or any(
                    not torch.equal(narrow_start[k],v) for k,v in start['state_dict'].items()):
                raise ValueError('two compact PT initializations differ')
        src=folder/'step10000.pt'
        pack=torch.load(src,map_location='cpu',mmap=True,weights_only=False)
        if pack['stream']['counters']!=[60000]*3:
            raise ValueError('native PT RNG counter mismatch')
        model=initialize_ft(pack,head,'eea',0,arm).eval()
        with torch.no_grad():
            y=model(batch)
            if y.shape!=(4,) or not torch.isfinite(y).all():
                raise ValueError('native PT transfer interface')
        arms[arm]=dict(checkpoint=str(src),start=state['started'],end=state['ended'])
    with ExitStack() as stack:
        files=[stack.enter_context((d/'history.jsonl').open()) for d in dirs]
        count=0
        for count,lines in enumerate(zip_longest(*files),1):
            if any(line is None for line in lines):
                raise ValueError('unmatched PT duration')
            records=[json.loads(line) for line in lines]
            first=records[0]
            for arm,row in zip(ARMS,records):
                if row['step']!=count or (row['lr'],row['stream'])!=(first['lr'],first['stream']):
                    raise ValueError('unmatched learning rate or stochastic stream')
                fields=dict(row['counts'])
                ref=dict(first['counts'])
                if ITEM=='19':
                    fields.pop('source_slot_sum')
                    ref.pop('source_slot_sum')
                if ITEM=='14':
                    fields.pop('internal_edges')
                    ref.pop('internal_edges')
                if fields!=ref:
                    raise ValueError('unmatched controlled sample counts')
                accumulated[arm].update(row['counts'])
                accumulated[arm].update(row['diagnostics'])
    if count!=10000:
        raise ValueError('PT update window')
    if ITEM=='19':
        import numpy as np
        from scripts.opt_sampling import PRESENTATIONS
        for arm,values in accumulated.items():
            table=np.load(OUT/'sampling'/(arm+'.npy'),mmap_mode='r')
            if (values['verified_positions'],values['source_slot_sum'])!=(PRESENTATIONS,int(table.sum(dtype=np.int64))):
                raise ValueError('actual source-slot consumption')
    if ITEM=='18':
        from scripts.opt_fp_midpoint import midpoint
        derived=midpoint(arms,head,batch)
        arms['MIDPOINT']=derived
    paid = Counter()
    for job in jobs['attempts']:
        state = read(Path(job['folder'])/'consumption.json')
        inherited = job.get('inherited_updates', 0)
        if inherited != state.get('inherited_updates', 0):
            raise ValueError('checkpoint prefix differs between PT job and consumption ledger')
        for key, prefix in (('attempted_updates', inherited), ('completed_updates', inherited),
                            ('presentations', inherited*1008), ('microbatches', inherited*6)):
            if state[key] < prefix:
                raise ValueError('invalid inherited PT consumption')
            paid[key] += state[key] - prefix
    write(OUT/'pt_frozen.json',dict(plan=PLAN,arms=arms,time=time.time(),matched_updates=count,
          successful_updates=10000*len(ARMS),**paid,train_diagnostics=accumulated))
    write(OUT/'interface.json',dict(passed=True,time=time.time(),item=ITEM,verified_10k_transfers=list(arms)))


if __name__=='__main__':
    main()
