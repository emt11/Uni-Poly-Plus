"""Ordered native PI1M stream with explicit, registered per-structure transformations."""
from collections import Counter
import pickle

import lmdb
import numpy as np
import torch
from torch_geometric.data import Data

from scripts.opt_path_pretrain import CACHE
from scripts.opt_prepare_pt import ROOT
from src.dataset import ua3d_base_scratch3_r1 as native
from src.dataset.glt_dual import glt_2d_collate
from src.dataset.ua2d_fast_pretrain import _tensors
from src.dataset.ua2d_galformer_pretrain import corruption
from src.dataset.ua2d_p10k_nofp_align import split_sample_generators


def seeded(position,salt):
    return torch.Generator().manual_seed((42+1000003*position+salt)%(2**63-1))


def original_actions(n,position,ratio):
    mask_rng,_=split_sample_generators(42,position)
    return corruption(n,mask_rng,ratio)


def apply_actions(data,action,donor):
    x,backbone=data.mips_x.clone(),data.mips_backbone_mask.clone()
    data.mips_x[action==1]=0
    data.mips_backbone_mask[action==1]=False
    random=action==2
    data.mips_x[random]=x[donor[random]]
    data.mips_backbone_mask[random]=backbone[donor[random]]


def second_view(template,side,arm,position,ratio):
    # order maps each alternate-view node back to its original physical atom.
    clean=template['clean']
    n=len(clean.mips_x)
    if arm=='RECUT' and side['available']:
        graph=Data.from_dict(_tensors(side['clean']))
        order=torch.as_tensor(side['order'],dtype=torch.long)
    else:
        graph=Data(**{k:getattr(clean,k).clone() if torch.is_tensor(getattr(clean,k)) else getattr(clean,k) for k in
             ('mips_x','mips_backbone_mask','lga_edge_index','lga_spd','lga_path_index','lga_path_mask','lga_path_shift',
             'lga_source_image_shift','bond_path_features','bond_path_mask','graph_available')})
        # Match the native GLT collation of templates predating this optional mask.
        graph.lga_relation_mask=(clean.lga_relation_mask.clone() if 'lga_relation_mask' in clean
                                 else torch.zeros_like(clean.lga_spd,dtype=torch.bool))
        order=torch.arange(n)
    _,action,donor=original_actions(n,position,ratio)
    to_alt=torch.argsort(order)
    apply_actions(graph,action[order],to_alt[donor[order]])
    if arm!='SAME':
        perm=torch.randperm(n,generator=seeded(position,120213))
        inv=torch.argsort(perm)
        graph.mips_x=graph.mips_x[perm]
        graph.mips_backbone_mask=graph.mips_backbone_mask[perm]
        graph.lga_edge_index=inv[graph.lga_edge_index.long()]
        nodes=graph.lga_path_index
        graph.lga_path_index=torch.where(nodes>=0,inv[nodes.clamp_min(0).long()],nodes)
        order=order[perm]
    return graph,order


def fragment_mask(template,pair,arm,position,ratio):
    data,labels=pair
    n=len(data.mips_x)
    selected,action,donor=original_actions(n,position,ratio)
    if not torch.equal(selected,labels['atom_selected']):
        raise ValueError('position-based mask stream mismatch')
    edges=data.lga_edge_index[:,data.lga_spd==1].long()
    if arm=='FRAGMENT':
        rng=seeded(position,120214)
        priority=torch.randperm(n,generator=rng).tolist()
        neighbors=[set() for _ in range(n)]
        for u,v in edges.T.tolist():
            if u!=v:
                neighbors[u].add(v)
        size=int(selected.sum())
        target=(size+1)//2
        rank={node:i for i,node in enumerate(priority)}
        chosen=set()
        for root in priority:
            if root in chosen:
                continue
            frontier={root}
            while frontier and len(chosen)<target:
                node=min(frontier,key=rank.__getitem__)
                chosen.add(node)
                frontier.remove(node)
                frontier.update(neighbors[node]-chosen)
            if len(chosen)==target:
                break
        rest=[i for i in torch.randperm(n,generator=rng).tolist() if i not in chosen]
        new=torch.tensor(sorted(chosen)+rest[:size-target],dtype=torch.long)
        perm=torch.empty(n,dtype=torch.long)
        perm[selected]=new[torch.randperm(size,generator=rng)]
        perm[~selected]=torch.tensor(rest[size-target:],dtype=torch.long)
        moved=selected.clone()
        moved[perm]=selected
        new_action=action.clone()
        new_action[perm]=action
        new_donor=donor.clone()
        new_donor[perm]=perm[donor]
        data.mips_x=template['clean'].mips_x.clone()
        data.mips_backbone_mask=template['clean'].mips_backbone_mask.clone()
        apply_actions(data,new_action,new_donor)
        labels['atom_selected']=moved
    visible=labels['atom_selected']
    unique_edges=torch.unique(edges[:,edges[0]<edges[1]],dim=1)
    inside=int((visible[unique_edges[0]] & visible[unique_edges[1]]).sum())
    return dict(selected=int(selected.sum()),mask=int((action==1).sum()),random=int((action==2).sum()),
                unchanged_selected=int((selected&(action==0)).sum()),internal_edges=inside)


def clean_targets(template,data,labels,offset):
    clean=template['clean']
    distances=clean.bond_distance
    delta=(distances-data.bond_distance).abs()
    distance_mask=labels['token_selected']&(clean.bond_length_weight>0)&(delta>1e-8)
    ids=torch.nonzero(distance_mask).reshape(-1)
    one=(clean.line_mask.sum(-1)==1)&~clean.line_is_self&clean.line_center_angle.bool()
    pair=clean.line_path[one,:2].long()
    angle=clean.line_angle[one,0]
    noisy=data.line_angle[one,0]
    valid=((template['triplets'][one,0,0]>=0)&labels['token_selected'][pair].any(1)&
           (angle-noisy).abs().gt(1e-8)&angle.sin().abs().gt(1e-5)&noisy.sin().abs().gt(1e-5))
    return dict(distance_ids=ids+offset,clean_distance=distances[ids],distance_delta=delta[ids],
                angle_pairs=pair[valid]+offset,clean_angle=angle[valid],angle_delta=(angle[valid]-noisy[valid]).abs())


class PretrainingStream(native.PTData):
    """Assemble target, masking, and sampling changes on the same physical sample."""

    def __init__(self, prepared, *, view=None, mask=None, sampling=None, restore_targets=False):
        if view not in (None, 'SAME', 'RENUMBER', 'RECUT') or mask not in (None, 'IID', 'FRAGMENT'):
            raise ValueError('unknown PT view or atom mask')
        if sampling not in (None, 'ORDERED', 'UNIFORM', 'WEIGHTED'):
            raise ValueError('unknown PT sampling table')
        if view is not None and mask == 'FRAGMENT':
            raise ValueError('paired PT views require the same physical mask and donors')
        super().__init__(CACHE, prepared)
        self.view = view
        self.mask = mask
        self.sampling = sampling
        self.restore_targets = restore_targets
        self.opened=0
        self.side=None

    def __getitem__(self,index):
        if self.opened%64==0:
            if self.env is not None:
                self.env.close()
            self.env=lmdb.open(str(CACHE/'templates.lmdb'),readonly=True,lock=False,readahead=False,max_readers=128)
            if self.view is not None:
                if self.side is not None:
                    self.side.close()
                self.side=lmdb.open(str(ROOT/'results/ua3d_optimization_20261124/13/r1/views.lmdb'),
                                    readonly=True,lock=False,readahead=False,max_readers=128)
        if self.opened==0:
            self.stream=native.OrderedSampleStream(len(self.rows),42)
            if self.sampling is not None:
                from scripts.opt_sampling import OUT,PRESENTATIONS
                self.draws=np.load(OUT/'sampling'/(self.sampling+'.npy'),allow_pickle=False,mmap_mode='r')
                if self.draws.shape!=(PRESENTATIONS,) or self.draws.dtype!=np.int32:
                    raise ValueError('registered sampling positions')
            self.lru=native.TemplateLRU()
            self.config=native.arm_config('D_A020')
        self.opened+=1
        samples,fps,slots,rows=[],[],[],[]
        views,origins,targets=[],[],[]
        atom_offset=bond_offset=0
        stats=Counter()
        for j in range(168):
            with self.prepared.get_lock():
                self.prepared.value+=1
            pos=int(index)*168+j
            if self.sampling is not None:
                logical=int(self.draws[pos])
                if not 0<=logical<len(self.rows) or (self.sampling=='ORDERED' and logical!=self.stream.index_at(pos)):
                    raise ValueError('registered PT presentation')
            else:
                logical=self.stream.index_at(pos)
            key=self.keys[logical].tobytes()
            row=int(self.rows[logical])
            t=self.lru.get(key)
            if t is None:
                with self.env.begin() as txn:
                    payload=txn.get(key)
                if payload is None:
                    raise ValueError('unregistered PT template')
                t=native.decode_template(payload)
                self.lru.put(key,t)
            if t['sample_key']!=key or t['source_row']!=row or not t['clean'].geometry_valid:
                raise ValueError('PT template provenance')
            pair=native.prepare_arm_sample(t,config=self.config,seed=42,position=pos)
            if self.view is not None:
                with self.side.begin() as txn:
                    record=pickle.loads(txn.get(key))
                if record['key']!=key or record['row']!=row or record['smiles']!=t['identity']:
                    raise ValueError('PT view registry mismatch')
                view,order=second_view(t,record,self.view,pos,self.config.mask_ratio)
                views.append(view)
                origins.append(order+atom_offset)
                atom_offset+=len(order)
                stats['verified_recut']+=int(record['available'])
            if self.sampling is not None:
                stats['verified_positions']+=1
                stats['source_slot_sum']+=logical
            if self.mask is not None:
                stats.update(fragment_mask(t,pair,self.mask,pos,self.config.mask_ratio))
            if self.restore_targets:
                targets.append(clean_targets(t,*pair,bond_offset))
                bond_offset+=len(pair[0].bond_distance)
            samples.append(pair)
            fps.append(native.raw.unpack_fp(t['fp_bits']))
            slots.append(logical)
            rows.append(row)
        graph,labels=native.collate_arm_samples(samples)
        graph.morgan_fp=torch.stack(fps)
        if 'fp_target' in labels:
            raise ValueError('unregistered FP labels in native batch')
        if views:
            labels.update({'view_'+k:v for k,v in glt_2d_collate(views).to_dict().items()})
            labels['physical_origin']=torch.cat(origins)
            labels['view_micro']=int(index)
        if targets:
            labels.update({k:torch.cat([s[k] for s in targets]) for k in targets[0]})
        return native.PinnedPT(graph,labels,dict(micro_index=int(index),source_rows=rows,logical_slots=slots,
                                                study_counts=dict(stats)))


class StudyStream(PretrainingStream):
    """Construct one of the original numbered study streams."""

    def __init__(self, item, arm, prepared, telemetry):
        super().__init__(prepared, view=arm if item == '13' else None,
                         mask=arm if item == '14' else None,
                         sampling=arm if item == '19' else None,
                         restore_targets=item == '16')
        self.item, self.arm = item, arm
