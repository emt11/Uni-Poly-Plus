"""Descriptor attention before or after pooling ADD256 atom states."""

import torch
from torch import nn

from src.modules.glt_dual import mean_pool


GROUP_WIDTHS = (200, 512, 10, 31, 11)


class DescriptorFusion(nn.Module):
    """Use the same projections and residual in both pooling orders."""

    def __init__(self):
        super().__init__()
        self.query = nn.Linear(256, 64, bias=False)
        self.keys = nn.ModuleList(nn.Linear(width, 64, bias=False) for width in GROUP_WIDTHS)
        self.values = nn.ModuleList(nn.Linear(width, 256) for width in GROUP_WIDTHS)

    def forward(self, atoms, batch_index, values, available, pooled: bool):
        graphs = values.size(0)
        if (atoms.ndim != 2 or atoms.size(1) != 256 or batch_index.shape != (len(atoms),)
                or batch_index.dtype != torch.long or values.shape != (graphs, sum(GROUP_WIDTHS))
                or available.shape != (graphs, len(GROUP_WIDTHS)) or available.dtype != torch.bool):
            raise ValueError('descriptor fusion input shapes or dtypes differ from the registered interface')

        groups = values.split(GROUP_WIDTHS, dim=1)
        keys = torch.stack([layer(group) for layer, group in zip(self.keys, groups)], dim=1)
        vectors = torch.stack([layer(group) for layer, group in zip(self.values, groups)], dim=1)
        if pooled:
            states = mean_pool(atoms, batch_index, graphs)
        else:
            states = atoms
            keys, vectors, available = keys[batch_index], vectors[batch_index], available[batch_index]

        query = self.query(states).unsqueeze(1) / 16.
        active = available.unsqueeze(1)
        logits = torch.bmm(query, keys.transpose(1, 2)).masked_fill(~active, -torch.inf)
        logits = torch.where(active.any(dim=2, keepdim=True), logits, 0.)
        weights = logits.softmax(dim=2).masked_fill(~active, 0.)
        vectors = vectors.masked_fill(~available.unsqueeze(2), 0.)
        states = states + .5 * torch.bmm(weights, vectors).squeeze(1)
        return states if pooled else mean_pool(states, batch_index, graphs)
