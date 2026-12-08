"""Check real ordered PT microbatch zero and arm-specific contracts before training."""
import gc
import multiprocessing as mp
import time

import torch
from torch_geometric.data import Data
from scripts.opt_pt_suite import ITEM,PT_ARMS as ARMS,OUT,INITIAL,ready,dataset,initial_model
from scripts.run_ua3d_base_ptmid_r1 import write
from src.dataset import ua3d_base_scratch3_r1 as data
from src.training.ua3m_paperfuse import window_objective


def main():
    if not ready():
        raise ValueError('PT source or side input not complete')
    torch.set_num_threads(1)
    initial=torch.load(INITIAL,map_location='cpu',mmap=True,weights_only=False)
    report={}
    source=None
    compare=None
    for arm in ARMS:
        prepared=mp.get_context('spawn').Value('q',0)
        folder=OUT/f'check_{arm}_{time.time_ns()}'
        folder.mkdir()
        ds=dataset(arm,prepared,folder)
        loader=torch.utils.data.DataLoader(torch.utils.data.Subset(ds,[0]),batch_size=None,num_workers=1,
             multiprocessing_context='spawn',prefetch_factor=1,worker_init_fn=data.pt_initializer,
             collate_fn=data.pt_collate,generator=torch.Generator().manual_seed(42))
        (packet,)=list(loader)
        if prepared.value!=168 or packet.trace['micro_index']!=0:
            raise ValueError('preflight sample budget')
        labels=packet.labels
        fixed=(packet.trace['source_rows'],packet.trace['logical_slots'],labels['identity'])
        fields=[packet.data.morgan_fp,packet.data.bond_distance,packet.data.line_angle,labels['token_selected'],
                labels['token_action'],labels['token_donor'],labels['token_label']]
        # Only item 14 changes the chosen 2D atoms; its action histogram is checked independently.
        if ITEM!='14':
            fields += [labels['atom_selected'],packet.data.mips_x]
        if ITEM=='19':
            import numpy as np
            from scripts.opt_sampling import TOTAL,PRESENTATIONS
            sample=OUT/'sampling'
            seq=np.load(sample/(arm+'.npy'),mmap_mode='r')
            counts=np.load(sample/(arm+'_row_counts.npy'),mmap_mode='r')
            slots=packet.trace['logical_slots']
            if (seq[:168].tolist()!=slots or np.asarray(ds.rows)[slots].tolist()!=packet.trace['source_rows']
                    or len(seq)!=PRESENTATIONS or len(counts)!=TOTAL or counts.sum()!=PRESENTATIONS):
                raise ValueError('PT micro and registered sampling coverage')
            if arm in ('UNIFORM','WEIGHTED'):
                values=np.random.Generator(np.random.PCG64(42)).random(168)
                if arm=='UNIFORM':
                    expected=(values*TOTAL).astype(int)
                else:
                    weights=np.load(sample/'weight.npy')
                    cdf=np.cumsum(weights)
                    expected=np.searchsorted(cdf/cdf[-1],values,side='right')
                if not np.array_equal(slots,expected):
                    raise ValueError('matched inverse-CDF position draws')
        elif source is None:
            source=fixed
            compare=[f.clone() for f in fields]
        elif fixed!=source or any(not torch.equal(a,b) for a,b in zip(fields,compare)):
            raise ValueError('uncontrolled difference in PT samples or masks')
        m=initial_model(initial,arm)
        m.eval()
        batch=data.raw.pt_batch(packet.data,labels)
        if ITEM=='13':
            graph=Data(**{k[5:]:v for k,v in labels.items() if k.startswith('view_') and k!='view_micro'})
            if not torch.equal(graph.canonical_graph_index,packet.data.canonical_graph_index[labels['physical_origin']]):
                raise ValueError('physical map crosses a view boundary')
            if arm in ('SAME','RENUMBER'):
                with torch.no_grad():
                    orig,_=m.o8(packet.data)
                    other,_=m.o8(graph)
                if not torch.allclose(other,orig[labels['physical_origin']],atol=2e-5,rtol=2e-5):
                    raise ValueError('matched second O8 serialization did not preserve eval states')
        m.train()
        counts=m.target_counts(batch,labels)
        out=m.pretrain_result(batch,labels)
        if counts.keys()!=out['counts'].keys() or any(float(counts[k])!=float(v) for k,v in out['counts'].items()):
            raise ValueError('production PT loss/count disagreement')
        loss=window_objective(out,m.weights(),counts)
        loss.backward()
        if not torch.isfinite(loss) or not torch.isfinite(torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)):
            raise FloatingPointError('nonfinite objective preflight')
        if ITEM=='18':
            norm=float(m.fp_head.weight.grad.norm())
            if (arm=='STANDARD' and norm!=0.) or (arm=='FP_AUX' and norm<=0.):
                raise ValueError('Morgan auxiliary gradient')
        if ITEM=='16':
            grad=float(m.restore_length[-1].weight.grad.norm())
            if (arm=='ZERO' and grad!=0.) or (arm=='RESTORE' and grad<=0.):
                raise ValueError('noisy-geometry auxiliary gradient mismatch')
        report[arm]=dict(loss=float(loss.detach()),counts={k:float(v) for k,v in counts.items()},
                         trace=packet.trace['study_counts'],diagnostics=m.diag)
        del out,loss,m,batch,packet,loader,fields,labels
        gc.collect()
    if ITEM=='14':
        a,b=(report[x]['trace'] for x in ARMS)
        if any(a[k]!=b[k] for k in ('selected','mask','random','unchanged_selected')) or a['internal_edges']==b['internal_edges']:
            raise ValueError('mask budget or connectivity contrast')
    write(OUT/'pt_interface.json',dict(passed=True,time=time.time(),item=ITEM,arms=report,
                                      source_micro_index=0,presentations_per_arm=168,updates=0))
    print('PASS native PT item',ITEM)


if __name__=='__main__':
    main()
