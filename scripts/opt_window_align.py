"""Two-pass alignment with the native decoupled denominator and fixed positive pairs."""
from collections import Counter
from contextlib import nullcontext
from copy import copy
import math

import torch
from src.dataset import ua3d_base_scratch3_r1 as data
from src.modules.ua3m_paperfuse import unique_indices
from src.training.ua3m_paperfuse import window_objective


def device_batch(pair,device):
    graph,labels=pair
    moved=copy(graph).to(device,non_blocking=True)
    tags={k:v.to(device,non_blocking=True) if torch.is_tensor(v) else v for k,v in labels.items()}
    return data.raw.pt_batch(moved,tags),tags


def precision(device):
    return torch.autocast('cuda',dtype=torch.bfloat16) if device.type=='cuda' else nullcontext()


def cosine(x,y):
    return (x@y.T)/(x.norm(dim=-1)[:,None]*y.norm(dim=-1)[None,:]+1e-8)


def negative_objective(vectors,availability,identities,directions,weights,counts,pooled,diagnose):
    # Each leaf spans the whole update. Gradients reach both anchors and negative keys.
    loss=sum(v.sum()*0 for v in vectors)
    stats=Counter()
    device=vectors[0].device
    offsets=[0]
    for ids in identities:
        offsets.append(offsets[-1]+len(ids))
    all_ids=[s for ids in identities for s in ids]
    for a,b in directions:
        key=f'align_{a}_{b}'
        active=[ok[:,a]&ok[:,b] for ok in availability]
        local=[unique_indices(ids,ok)+start for ids,ok,start in zip(identities,active,offsets)]
        whole=unique_indices(all_ids,torch.cat(active)) if pooled else None
        lookup={all_ids[n]:col for col,n in enumerate(whole.tolist())} if pooled else {}
        anchors=0
        for rows in local:
            n=len(rows)
            if n<2:
                continue
            keys=whole if pooled else rows
            x,y=vectors[a][rows],vectors[b][keys]
            scores=cosine(x,y)
            index=torch.arange(n,device=device)
            if pooled:
                positives=cosine(x,vectors[b][rows]).diag()
                same=torch.tensor([lookup[all_ids[r]] for r in rows.tolist()],device=device)
            else:
                positives=scores.diag()
                same=index
            logits=(scores/.1).clone()
            logits[index,same]=-torch.inf
            logden=torch.logaddexp(torch.logsumexp(logits,dim=-1),x.new_tensor(math.log(1e-8)))
            loss=loss+weights[key]*(logden-positives/.1).sum()/counts[key].clamp_min(1)
            anchors+=n
            stats[key+'_negative_pairs']+=n*(len(keys)-1)
            if diagnose:
                with torch.no_grad():
                    # Ten cosine-similarity bins on [-1,1], independent of temperature.
                    keep=torch.ones_like(scores,dtype=torch.bool)
                    keep[index,same]=False
                    # The CUDA floating-point histogram is unavailable in deterministic mode.
                    negatives = scores.detach()[keep].clamp(-1., 1.).cpu()
                    hist = torch.histc(negatives, bins=10, min=-1., max=1.)
                    for i,c in enumerate(hist.tolist()):
                        stats[f'{key}_negative_cos_bin{i}']+=int(c)
        if anchors!=int(counts[key]):
            raise ValueError('window changed positive anchor count')
        stats[key+'_anchors']=anchors
    return loss,stats


def backward_window(model,micros,weights,totals,device):
    initial=model.stream_state()
    features=[]
    availability=[]
    identities=[]
    with torch.no_grad():
        for pair in micros:
            batch,labels=device_batch(pair,device)
            with precision(device):
                z,_,_=model.encode_modalities(batch,labels)
            with torch.autocast(device.type,enabled=False):
                features.append(tuple(model.contrastive_features(z)))
            availability.append(batch.availability)
            identities.append(batch.identity)
            del batch,labels,z
    end=model.stream_state()
    model.restore_stream(initial)
    vectors=[torch.cat(v).detach().requires_grad_() for v in zip(*features)]
    diagnose=model.completed_updates%100==0 or model.completed_updates==9999
    align,stats=negative_objective(vectors,availability,identities,model.pt['directions'],weights,totals,
                                   model.treatment=='WINDOW1008',diagnose)
    gradient=torch.autograd.grad(align,vectors)
    loss_value=float(align.detach())
    start=0
    for pair,expected in zip(micros,features):
        batch,labels=device_batch(pair,device)
        with precision(device):
            result=model.pretrain_result(batch,labels,replay=True)
        projected=result.pop('projected')
        stop=start+len(batch.identity)
        if any(not torch.equal(v.detach(),r) for v,r in zip(projected,expected)):
            raise ValueError('PT stochastic projection changed on replay')
        reconstruction=window_objective(result,{k:weights[k] for k in result['sums']},
                                               {k:totals[k] for k in result['sums']})
        chain=sum((v*g[start:stop]).sum() for v,g in zip(projected,gradient))
        if not torch.isfinite(reconstruction) or not torch.isfinite(chain) or not math.isfinite(loss_value):
            raise FloatingPointError('nonfinite recomputed PT objective')
        (reconstruction+chain).backward()
        loss_value+=float(reconstruction.detach())
        start=stop
    if model.stream_state()!=end:
        raise ValueError('PT replay consumed different branch RNG positions')
    stats.update(encoding_passes=2*len(micros),encoder_presentations=2*start)
    return loss_value,stats
