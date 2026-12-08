"""Long-edge attention with layer/head offsets conditioned on local degree."""
import torch
from torch import nn

from scripts.native_path_model import NativePathFuse, PathO8
from src.modules import ua3d_base_ptmid_r1 as mid


class DegreePathO8(PathO8):
    def __init__(self, old, arm):
        super().__init__(old, 'C')
        self.long_offset = nn.Parameter(torch.zeros(len(self.layers), 8))
        if arm == 'DEGREE':
            self.degree_slope = nn.Parameter(torch.zeros_like(self.long_offset))

    def forward(self, data, atom_mask=None, *, return_initial=False):
        initial = self.atom_embedding(data, atom_mask=atom_mask)
        short_bias = (self.spd_embedding(data.lga_spd.long()) + self.path_bias(initial, data)
                      + self.bond_bias(data.bond_path_features, data.bond_path_mask.bool()))
        short_bias = short_bias.masked_fill(data.lga_relation_mask.bool().unsqueeze(-1), 0)
        edge, bucket, segment, mass = data.native_path_extra
        embedding = self.extra_bias(bucket)
        long_bias = embedding.new_zeros((edge.size(1), 8)).index_add(0, segment, embedding * mass[:, None]) - 2.0
        short_edges = data.lga_edge_index.long()
        src, dst = torch.cat((short_edges, edge), dim=1)
        if hasattr(self, 'degree_slope'):
            short_count = torch.bincount(short_edges[1], minlength=len(initial))
            long_count = torch.bincount(edge[1], minlength=len(initial))
            local_ratio = ((1 + long_count).float() / (1 + short_count)).log()[edge[1], None]
        states = initial
        for index, layer in enumerate(self.layers):
            offset = self.long_offset[index]
            if hasattr(self, 'degree_slope'):
                offset = offset + local_ratio * self.degree_slope[index]
            bias = torch.cat((short_bias, long_bias + offset))
            states = layer(states, src, dst, bias)
        states = states * data.graph_available[data.canonical_graph_index].unsqueeze(-1)
        return (states, bias, initial) if return_initial else (states, bias)


class PathDegreeFuse(NativePathFuse):
    def __init__(self, arm):
        if arm not in ('C', 'CONST', 'DEGREE'):
            raise ValueError('invalid degree arm')
        if arm == 'C':
            super().__init__('C')
        else:
            super().__init__('A')
            self.arm = 'C'  # All three use exactly C's path buckets and multiplicities.
            self.o8 = DegreePathO8(self.o8, arm)
            mid.base.set_dropout(self.o8, self.ft['p2'])


def initialize(pt, head, task, fold, arm):
    native = mid.initialize_ft(pt, head, task, fold, 'MID50')
    model = PathDegreeFuse(arm)
    state = native.state_dict()
    for key, value in model.state_dict().items():
        if key in ('o8.extra_bias.weight', 'o8.long_offset', 'o8.degree_slope'):
            state[key] = value
    mid.native.strict_module_state(model, state)
    return model
