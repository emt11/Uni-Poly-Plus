"""Extend the existing O8 attention neighborhood with weighted lifted shortest paths."""
from functools import lru_cache
import pickle
import numpy as np
import torch
from torch import nn

from scripts.native_path_prepare import OUT
from src.modules.glt_dual import BondPathO8
from src.modules import ua3d_base_ptmid_r1 as mid


@lru_cache(maxsize=1)
def relations():
    with (OUT/'relations.pkl').open('rb') as f:
        return pickle.load(f)


def batch_relations(smiles, graph, arm):
    edge, bucket, segment, mass, graph_sizes = [], [], [], [], []
    atom_offset = edge_offset = 0
    for smi in smiles:
        n, local, dist_id, local_seg, path_id, weight = relations()[smi]
        count = local.shape[1]
        edge.append(local + atom_offset)
        bucket.append(dist_id if arm == 'B' else path_id)
        if arm == 'C':
            segment.append(local_seg + edge_offset)
            mass.append(weight)
        graph_sizes.append(n)
        atom_offset += n
        edge_offset += count
    device = graph.mips_x.device
    tensor = lambda x: torch.as_tensor(x, device=device)
    graph_index = np.repeat(np.arange(len(graph_sizes)), graph_sizes)
    if not torch.equal(graph.canonical_graph_index, tensor(graph_index)):
        raise ValueError('native and supplementary graph membership mismatch')
    return (tensor(np.concatenate(edge, axis=1)).long(), tensor(np.concatenate(bucket)).long(),
            tensor(np.concatenate(segment)).long() if segment else None,
            tensor(np.concatenate(mass)) if mass else None)


class PathO8(BondPathO8):
    def __init__(self, old, arm):
        super().__init__()
        self.load_state_dict(old.state_dict(), strict=True)
        self.extra_bias = nn.Embedding(1024, 8)
        nn.init.zeros_(self.extra_bias.weight)
        self.arm = arm

    def forward(self, data, atom_mask=None, *, return_initial=False):
        initial = self.atom_embedding(data, atom_mask=atom_mask)
        bias = (self.spd_embedding(data.lga_spd.long()) + self.path_bias(initial, data)
                + self.bond_bias(data.bond_path_features, data.bond_path_mask.bool()))
        bias = bias.masked_fill(data.lga_relation_mask.bool().unsqueeze(-1), 0)
        edge, bucket, segment, mass = data.native_path_extra
        extra = self.extra_bias(bucket)
        if self.arm == 'C':
            extra = extra.new_zeros((edge.size(1), 8)).index_add(0, segment, extra * mass[:, None])
        all_bias = torch.cat((bias, extra - 2.0))
        src, dst = torch.cat((data.lga_edge_index.long(), edge), dim=1)
        states = initial
        for layer in self.layers:
            states = layer(states, src, dst, all_bias)
        states = states * data.graph_available[data.canonical_graph_index].unsqueeze(-1)
        return (states, all_bias, initial) if return_initial else (states, all_bias)


class NativePathFuse(mid.base.BaseOptFuse):
    def __init__(self, arm):
        if arm not in ('A','B','C'):
            raise ValueError('unknown arm')
        super().__init__(False, ft=mid.FT)
        self.arm = arm
        if arm != 'A':
            self.o8 = PathO8(self.o8, arm)
            mid.base.set_dropout(self.o8, self.ft['p2'])

    def encode_modalities(self, batch, labels=None):
        if self.arm != 'A':
            batch.two_d.native_path_extra = batch_relations(batch.identity, batch.two_d, self.arm)
        return super().encode_modalities(batch, labels)


def initialize(pt, head, task, fold, arm):
    native = mid.initialize_ft(pt, head, task, fold, 'MID50')
    model = NativePathFuse(arm)
    state = native.state_dict()
    if arm != 'A':
        state['o8.extra_bias.weight'] = model.o8.extra_bias.weight.detach().clone()
    mid.native.strict_module_state(model, state)
    return model
