"""Item 12. Identical pretraining streams with either two or four attention hops."""
import pickle
from pathlib import Path

import lmdb
import numpy as np
import torch

from scripts.native_path_model import PathO8, NativePathFuse
from scripts.opt_pt_paths import visible_mass
from scripts.path_degree_fold import ROOT, SOURCE
from src.dataset.ua3d_base_gate_fp_r3 import BoundedPTData, INTERVAL
from src.modules import ua3d_base_ptmid_r1 as mid
from src.modules.glt_dual import BondPathO8

ARMS = ('2H_PT','4H_PT')
PLAN = 'UA3D-OPT-12-20261124'
OUT = ROOT/'results/ua3d_optimization_20261124/12/r1'
CACHE = ROOT/'results/ua3d_optimization_20261124/shared_pt/r1/pt_templates'
INITIAL = SOURCE/'initialization/R42_A/step0.pt'
SCHEMA = 'ua3d-opt12-path-pt-r1'


class TrainPathO8(PathO8):
    def __init__(self, previous, enabled):
        super().__init__(previous,'C')
        self.enabled = enabled

    def forward(self, data, atom_mask=None, *, return_initial=False):
        if self.enabled:
            return super().forward(data,atom_mask,return_initial=return_initial)
        return BondPathO8.forward(self,data,atom_mask,return_initial=return_initial)


def initial_model(initial,arm):
    if arm not in ARMS or (initial['plan'],initial['run'],initial['seed'],initial['step']) != (
            mid.source.PLAN,'R42_A',42,0):
        raise ValueError('step0 source identity')
    model = mid.source.PTModel(42)
    mid.native.strict_module_state(model,initial['state_dict'])
    model.o8 = TrainPathO8(model.o8,arm=='4H_PT')
    mid.base.set_dropout(model.o8, model.pt['pnative'])
    return model


def attach_paths(batch, selected, records, identities):
    edges, buckets, segments, masses, sizes = [], [], [], [], []
    atom_start = edge_start = walks = visible = 0
    selected = selected.numpy()
    if len(records) != len(identities):
        raise ValueError('path record count')
    for record,smiles in zip(records,identities):
        n=record['n']
        if record['smiles']!=smiles:
            raise ValueError('path/atom identity mismatch')
        mass,kept = visible_mass(record,selected[atom_start:atom_start+n])
        edges.append(record['edges']+atom_start)
        buckets.append(record['buckets'])
        segments.append(record['groups']+edge_start)
        masses.append(mass)
        sizes.append(n)
        walks += int(record['counts'].sum())
        visible += kept
        atom_start += n
        edge_start += record['edges'].shape[1]
    memberships = np.repeat(np.arange(len(sizes)),sizes)
    if len(selected)!=atom_start or not np.array_equal(batch.canonical_graph_index.numpy(),memberships):
        raise ValueError('incorrect graph membership in PT path cache')
    batch.native_path_extra = (torch.from_numpy(np.concatenate(edges,axis=1)).long(),
                               torch.from_numpy(np.concatenate(buckets)).long(),
                               torch.from_numpy(np.concatenate(segments)).long(),
                               torch.from_numpy(np.concatenate(masses)))
    return dict(long_edges=edge_start,individual_walks=walks, unmasked_walks=visible,
                visible_edge_weight=float(sum(v.sum(dtype=np.float64) for v in masses)))


class PathStream(BoundedPTData):
    def __init__(self, prepared, telemetry):
        super().__init__(CACHE,prepared,telemetry)
        self.path_db = None

    def __getitem__(self, index):
        if self.path_db is not None and self.source_micros % INTERVAL == 0:
            self.path_db.close()
            self.path_db = None
        if self.path_db is None:
            self.path_db = lmdb.open(str(OUT/'pt_paths.lmdb'),readonly=True,lock=False,readahead=False,max_readers=96)
        packet = super().__getitem__(index)
        records = []
        with self.path_db.begin() as txn:
            for i,row in zip(packet.trace['logical_slots'],packet.trace['source_rows']):
                key = self.keys[i].tobytes()
                record = pickle.loads(txn.get(key))
                if record['row']!=row or record['key']!=key:
                    raise ValueError('PT row mismatch in path stream')
                records.append(record)
        packet.trace['path_counts'] = attach_paths(packet.data,packet.labels['atom_selected'],records,
                                                   packet.labels['identity'])
        return packet


def initialize_ft(pt,head,task,fold,arm):
    if (pt['plan'],pt['schema'],pt['arm'],pt['step'],pt['seed']) != (PLAN,SCHEMA,arm,10000,42):
        raise ValueError('PT deploy checkpoint')
    if (head['plan'],head['task'],head['fold'],head['seed']) != (
            mid.source.PLAN,task,fold,20261025+100*mid.TASKS.index(task)+fold):
        raise ValueError('FT head identity')
    model=NativePathFuse('C')
    state={k:v for k,v in pt['state_dict'].items() if not k.startswith(('atom_head.','line_head.'))}
    state.update({'fusion.'+k:v for k,v in pt['ft_fusion_state'].items()})
    state.update({'head.'+k:v for k,v in head['state_dict'].items()})
    mid.native.strict_module_state(model,state)
    return model


def ft_model(arm):
    return NativePathFuse('C')
