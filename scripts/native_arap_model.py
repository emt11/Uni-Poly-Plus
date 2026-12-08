"""Inject atom-local conformer observations into the physical Trimer bond encoder."""
from functools import lru_cache
import pickle

import numpy as np
import torch
from torch import nn
from src.modules import ua3d_base_ptmid_r1 as mid
from scripts.native_arap_features import WIDTH, OUT

ARMS = ('S','M','R')


@lru_cache(maxsize=1)
def structure_features():
    with (OUT/'features.pkl').open('rb') as file:
        return pickle.load(file)


class NativeShapeFuse(mid.base.BaseOptFuse):
    def __init__(self, arm):
        super().__init__(False, ft=mid.FT)
        if arm not in ARMS:
            raise ValueError('unregistered 3D conformer condition')
        self.geometry_arm = arm
        self.encoder3d.shape_projection = nn.Sequential(
            nn.Linear(WIDTH,64), nn.GELU(), nn.Linear(64,512,bias=False))
        nn.init.zeros_(self.encoder3d.shape_projection[-1].weight)

    def bond_increment(self, batch):
        graph = batch.three_d
        slot = ARMS.index(self.geometry_arm)
        store = structure_features()
        inputs, sizes, valid = [], [], []
        for pos in batch.three_d_rows.detach().cpu().tolist():
            n, count, values = store[batch.identity[pos]]
            if (count >= 2) != (values is not None) or not 0 <= count <= 3:
                raise ValueError('3D conformer source or coverage mismatch')
            sizes.append(n)
            valid.append(values is not None)
            inputs.append(values[slot] if values is not None else np.zeros((n,WIDTH),np.float32))
        device = graph.bond_distance.device
        index = np.repeat(np.arange(len(sizes)), sizes)
        if not torch.equal(torch.as_tensor(index,device=device), graph.canonical_graph_index):
            raise ValueError('3D central atom count or graph order differs')
        active = torch.as_tensor(np.repeat(valid,sizes),device=device)
        atom_input = torch.as_tensor(np.concatenate(inputs),device=device)
        updates = self.encoder3d.shape_projection(atom_input) * active[:,None]
        bond, atom = graph.incidence_index.long()
        result = updates.new_zeros((len(graph.bond_distance), updates.size(-1)))
        result = result.index_add(0, bond, updates[atom])
        counts = torch.bincount(bond, minlength=len(result)).clamp_min(1)
        return result / counts[:,None]

    def encode_modalities(self, batch, labels=None):
        if labels is not None:
            raise ValueError('geometry branches are registered only for property fine tuning')
        if batch.three_d is None:
            return super().encode_modalities(batch)
        increment = self.bond_increment(batch)

        def add_local_geometry(module, args):
            states, source, target, bias = args
            if increment.shape != states.shape or increment.dtype != states.dtype:
                raise ValueError('3D bond-token geometry injection mismatch')
            return states + increment, source, target, bias

        # Keep the native angle, attention and readout implementation identical.
        # Each forward in this single-device model owns its short-lived hook.
        with self.encoder3d.layers[0].register_forward_pre_hook(add_local_geometry):
            return super().encode_modalities(batch)


def initialize(pt, head, task, fold, arm):
    native = mid.initialize_ft(pt,head,task,fold,'MID50')
    model = NativeShapeFuse(arm)
    state = native.state_dict()
    for key, value in model.encoder3d.shape_projection.state_dict().items():
        state['encoder3d.shape_projection.'+key] = value.detach().clone()
    mid.native.strict_module_state(model,state)
    return model
