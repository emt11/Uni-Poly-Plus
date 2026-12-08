"""Training-fold-only masked-atom readout by the frequency of local chemical environments."""
from collections import Counter
from functools import lru_cache
import math
import time

import torch
from torch.nn import functional as F

from scripts.opt_pt_suite import ARMS,OUT
from scripts.path_degree_fold import TASKS,dataset
from scripts.periodic_opt_features import _topology
from scripts.periodic_opt_device import initialize as device_init
from scripts.run_ua3d_base_ptmid_r1 import read,write
from src.dataset.glt_dual import glt_2d_collate
from src.dataset.graph_data import build_periodic_multimer_mol
from src.modules import ua3d_base_scratch3_r1 as base


@lru_cache(maxsize=4096)
def environments(smi):
    mol,meta=build_periodic_multimer_mol(smi,3,close_periodic=False)
    labels,adj=_topology(mol,meta['base_atom_count'])
    return tuple((labels[u],tuple(sorted((bond,labels[v]) for v,_,bond in row))) for u,row in enumerate(adj))


def main():
    policy=device_init()
    endpoints=read(OUT/'pt_frozen.json')['arms']
    models={}
    for arm in ARMS:
        pack=torch.load(endpoints[arm]['checkpoint'],map_location='cpu',mmap=True,weights_only=False)
        m=base.PTModel(42)
        base.native.strict_module_state(m,pack['state_dict'])
        models[arm]=(m.o8.to('cuda:0').eval(),m.atom_head.to('cuda:0').eval())
    report={}
    for task in TASKS:
        for fold in range(5):
            ds=dataset(task,fold,False)
            per_bin={'rare':[],'common':[]}
            try:
                unique={ds.smiles[i] for i in ds.train}
                freq=Counter(env for smi in unique for env in set(environments(smi)))
                for i in sorted(ds.train,key=lambda pos:ds.indices[pos]):
                    envs=environments(ds.smiles[i])
                    for kind,probes in per_bin.items():
                        if len(probes)>=24:
                            continue
                        atom=next((j for j,v in enumerate(envs) if (freq[v]<=5)==(kind=='rare')),None)
                        if atom is not None:
                            probes.append((i,atom,freq[envs[atom]]))
                    if all(len(v)==24 for v in per_bin.values()):
                        break
                key=f'{task}/{fold}'
                report[key]={}
                for kind,probes in per_bin.items():
                    metrics={arm:dict(n=len(probes),hits=0,nll_sum=0.) for arm in ARMS}
                    if probes:
                        graphs,indices,labels=[],[],[]
                        offset=0
                        for i,j,freq_count in probes:
                            g=ds[i]['two_d']
                            labels.append(int(g.mips_x[j,:101].argmax()))
                            g.mips_x[j]=0
                            g.mips_backbone_mask[j]=False
                            graphs.append(g)
                            indices.append(offset+j)
                            offset+=len(g.mips_x)
                        packed=glt_2d_collate(graphs).to('cuda:0')
                        truth=torch.tensor(labels,device='cuda:0')
                        for arm,(encoder,head) in models.items():
                            with torch.no_grad():
                                h,_=encoder(packed)
                                logits=head(h[indices]).float()
                                metrics[arm]['hits']=int((logits.argmax(1)==truth).sum())
                                metrics[arm]['nll_sum']=float(F.cross_entropy(logits,truth,reduction='sum'))
                            if not math.isfinite(metrics[arm]['nll_sum']):
                                raise ValueError('nonfinite probe')
                    report[key][kind]=dict(rows=[dict(row=ds.indices[i],atom=j,frequency=c) for i,j,c in probes],
                                           metrics=metrics)
            finally:
                ds.close()
    write(OUT/'rare_probe.json',dict(time=time.time(),policy=policy,folds=report,optimizer_updates=0,
                                    source='each fold original train only'))


if __name__=='__main__':
    main()
