"""Compare the complete PT and repeatability evidence without running networks."""
import hashlib
import json
from itertools import zip_longest
import math
import os
import sys
from scripts.add_response_common import (OUT, LOG, ROOTS, GPU_UUIDS, write, sha256, read_json, require)
from scripts.add_response_controller import wait_for_receipt
from scripts.add_response_manifest import cpu, receipts


def digest_input(s):
    # Trace writers use sort_keys and compact separators, just like the input digest.
    return hashlib.sha256(s.rstrip(b'\n')).hexdigest()


def trace_summary(folder):
    hashes=[]
    with (folder/'trace_inputs.jsonl').open('rb') as inputs, (folder/'trace.jsonl').open() as traces:
        for i,line in enumerate(traces):
            rec=json.loads(line)
            micros=rec['micros']
            require(rec['step']==i+1 and rec['dense']==(110<=i+1<=140)
                    and rec['reduction_order']==list(range(i*6,i*6+6)) and len(micros)==6,'trace order')
            for j,m in enumerate(micros):
                raw=next(inputs)
                require(m['input_sha256']==digest_input(raw) and m['micro_index']==i*6+j,
                        'PT micro input or order')
                if rec['dense']:
                    require(len(m['layers'])==12 and len(json.loads(raw)['dense_samples'])==168,
                            'missing dense layer/input evidence')
            hashes.append(hashlib.sha256(line.encode()).hexdigest())
        require(not inputs.readline() and len(hashes)==200,'incomplete PT trace')
    return hashes


def compare(folder,peer):
    def clean(s):
        d=json.loads(s)
        d.pop('seconds',None)
        return d
    with (folder/'history.jsonl').open() as a,(peer/'history.jsonl').open() as b:
        different=[]
        for step,(x,y) in enumerate(zip_longest(a,b),1):
            l,r=clean(x),clean(y)
            require(l['step']==r['step']==step and all(math.isfinite(t[k]) for t in (l,r)
                    for k in ('objective','lr','grad_norm')),'PT history evidence')
            if l!=r:
                different.append(step)
        require(step==10000,'PT step count')
    return dict(first_unequal_step=different[0] if different else None,n_unequal=len(different))


def run():
    names=[f'P{n}' for n in ROOTS]+['P42replica']
    wait_for_receipt(OUT/'status.json','pt_add',os.getppid())
    jobs=receipts('pt_add',names)
    results={}
    hashes={}
    for name in names:
        folder=OUT/'pretrain'/name
        state=read_json(folder/'consumption.json')
        job=jobs['pt_add/'+name]
        require(state['pid']==job['pid'] and state['gpu_uuids']==list(GPU_UUIDS.values()) and
                state['status']=='COMPLETE' and state['attempted_updates']==state['completed_updates']==10000
                and state['microbatches']==60000 and state['presentations']==state['prepared_presentations']==10080000
                and state['initialization']['historical_tensor_reads']==0 and
                sha256(folder/'step10000.pt')==state['endpoint']['sha256'],'unverified PT receipt '+name)
        hashes[name]=trace_summary(folder)
        results[name]=dict(init=state['initialization']['model_sha256'],fusion=state['initialization']['fusion_sha256'],
                           order=state['source_order_sha256'],final=state['endpoint']['model_sha256'],
                           timing=state['throughput'],first200=sha256(folder/'trace.jsonl'))
    checks={k:results['P42'][k]==results['P42replica'][k] for k in ['init','fusion','order','first200','final']}
    checks['history']=compare(OUT/'pretrain/P42',OUT/'pretrain/P42replica')
    checks['first_different_trace_step']=next((i+1 for i,(x,y) in enumerate(zip(hashes['P42'],hashes['P42replica'],
                                                                              strict=True)) if x!=y),None)
    for field in ['init','fusion','order']:
        require(len({results[n][field] for n in names[:-1]})==(1 if field=='fusion' else 4),'PT seed contract '+field)
    write(OUT/'pt_replay.json',dict(roots=results,comparison=checks))
    print(checks)


if __name__=='__main__':
    if sys.argv[1:] == ['submit']:
        cpu('pt_replay','scripts.add_response_repeat',[],['pt_add'])
    else:
        run()
