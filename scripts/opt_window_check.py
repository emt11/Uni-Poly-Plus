"""Verify negative-set membership, native gradients, and real six-microbatch replay."""
from collections import Counter
import math
import multiprocessing as mp
import time

import torch
from src.dataset import ua3d_base_scratch3_r1 as data
from src.modules.ua3d_base_opt_r6 import alignment_terms,CURRENT
from scripts.opt_window_align import backward_window,negative_objective
from scripts.opt_pt_suite import OUT,ARMS,INITIAL,dataset,initial_model
from scripts.run_ua3d_base_ptmid_r1 import write


def equation_check():
    g=torch.Generator().manual_seed(120217)
    features=[torch.randn(9,8,generator=g).requires_grad_() for _ in range(3)]
    ids=[['A','B','A','C'],['A','D','B','E','F']]
    avail=[torch.ones(len(names),3,dtype=torch.bool) for names in ids]
    avail[1][-1,1]=False
    native=features[0].sum()*0.
    sums=Counter()
    counts=Counter()
    for i,j,names,ok in zip([0,4],[4,9],ids,avail):
        values,denom=alignment_terms([f[i:j] for f in features],ok,names,CURRENT)
        sums.update(values)
        counts.update(denom)
    weights={k:.08 for k in counts}
    native=sum(sums[k]*weights[k]/counts[k] for k in counts)
    local,stats=negative_objective(features,avail,ids,CURRENT,weights,counts,False,True)
    wide,wide_stats=negative_objective(features,avail,ids,CURRENT,weights,counts,True,True)
    # Independent row-at-a-time oracle includes later anchors' own positive vector.
    exact=0.
    names=sum(ids,[])
    active=torch.cat(avail)
    for a,b in CURRENT:
        k=f'align_{a}_{b}'
        pool={}
        for i,name in enumerate(names):
            if active[i,a] and active[i,b]:
                pool.setdefault(name,i)
        for i0,i1 in ((0,4),(4,9)):
            seen=set()
            for i in range(i0,i1):
                name=names[i]
                if name in seen or not (active[i,a] and active[i,b]):
                    continue
                seen.add(name)
                def score(j):
                    x,y=features[a][i],features[b][j]
                    return (x*y).sum()/(x.norm()*y.norm()+1e-8)/.1
                neg=torch.stack([score(j) for s,j in pool.items() if s!=name])
                exact=exact+.08*(torch.logaddexp(neg.logsumexp(0),neg.new_tensor(math.log(1e-8)))-score(i))/counts[k]
        if stats[k+'_anchors']!=wide_stats[k+'_anchors'] or stats[k+'_negative_pairs']>=wide_stats[k+'_negative_pairs']:
            raise ValueError('negative set and positive anchor inventory')
    for got,want in ((local,native),(wide,exact)):
        torch.testing.assert_close(got,want)
        forward=torch.autograd.grad(got,features,retain_graph=True)
        oracle=torch.autograd.grad(want,features,retain_graph=True)
        for x,y in zip(forward,oracle):
            torch.testing.assert_close(x,y,atol=2e-6,rtol=2e-5)


def main():
    torch.set_num_threads(1)
    equation_check()
    initial=torch.load(INITIAL,map_location='cpu',weights_only=False,mmap=True)
    folder=OUT/f'check_replay_{time.time_ns()}'
    folder.mkdir()
    prepared=mp.get_context('spawn').Value('q',0)
    ds=dataset(ARMS[0],prepared,folder)
    loader=torch.utils.data.DataLoader(torch.utils.data.Subset(ds,range(6)),batch_size=None,num_workers=1,
           multiprocessing_context='spawn',prefetch_factor=1,worker_init_fn=data.pt_initializer,collate_fn=data.pt_collate)
    packets=list(loader)
    if [p.trace['micro_index'] for p in packets]!=list(range(6)) or prepared.value!=1008:
        raise ValueError('alignment window check source')
    micros=[(p.data,p.labels) for p in packets]
    report={}
    for arm in ARMS:
        model=initial_model(initial,arm)
        model.train()
        model.completed_updates=1000
        totals=Counter()
        for graph,tags in micros:
            totals.update(model.target_counts(data.raw.pt_batch(graph,tags),tags))
        value,diag=backward_window(model,micros,model.weights(),totals,torch.device('cpu'))
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        if float(norm)<=0. or model.stream_state()['counters']!=[6]*3:
            raise ValueError('alignment replay gradient/counters')
        report[arm]=dict(loss=value,grad_norm=float(norm),diagnostics=diag)
        del model
    write(OUT/'pt_interface.json',dict(item='17',passed=True,time=time.time(),verified='real six-microbatch backward',
                                       synthetic_loss_and_gradient_oracle=True,updates=0,arms=report))


if __name__=='__main__':
    main()
