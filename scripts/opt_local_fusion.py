"""Item 06: match canonical central atoms before graph pooling."""
from src.training import seed_policy
from functools import lru_cache

import torch
from torch import nn
from torch_scatter import scatter

from src.dataset.ua3m_paperfuse import collate as base_collate
from src.modules import ua3d_base_ptmid_r1 as mid


@lru_cache(maxsize=4096)
def element_permutation(identity, elements):
    permutation = list(range(len(elements)))
    groups = {}
    for i, z in enumerate(elements):
        if z:
            groups.setdefault(z, []).append(i)
    for ids in groups.values():
        for i, j in zip(ids, ids[1:] + ids[:1]):
            permutation[i] = j
    return torch.tensor(permutation)


def local_map(sample):
    geom = sample['three_d']
    n = len(geom.mips_x)
    if not torch.equal(geom.mips_x, sample['two_d'].mips_x):
        raise ValueError('canonical 2D/3D atom features differ')
    bond, atom = geom.incidence_index.long()
    a, b = geom.bond_canonical_a[bond], geom.bond_canonical_b[bond]
    za, zb = geom.bond_z_a[bond], geom.bond_z_b[bond]
    if not ((atom == a) | (atom == b)).all():
        raise ValueError('incidence does not match endpoint identity')
    elements = torch.zeros(n, dtype=torch.long)
    values = torch.where(atom == a, za, zb).long()
    elements[atom] = values
    if not torch.equal(elements[atom], values) or (values <= 1).any():
        raise ValueError('inconsistent central element')
    return element_permutation(sample['identity'], tuple(elements.tolist())), elements


def collate(samples):
    batch = base_collate(samples)
    if batch.three_d is None:
        return batch
    full_start = geom_start = 0
    indices, permutations = [], []
    for sample in samples:
        n = len(sample['two_d'].mips_x)
        if sample['available']:
            permutation, _ = local_map(sample)
            indices.append(torch.arange(n) + full_start)
            permutations.append(permutation + geom_start)
            geom_start += n
        full_start += n
    batch.three_d.full_atom_index = torch.cat(indices)
    batch.three_d.local_permutation = torch.cat(permutations)
    return batch


class LocalFusion(mid.base.BaseOptFuse):
    def __init__(self, arm):
        super().__init__(False, ft=mid.FT)
        self.local_arm = arm
        if arm != 'BASE':
            with seed_policy.initialization_rng(120606):
                self.atom_local = nn.Linear(512, 32)
                self.geom_local = nn.Linear(512, 32)
                self.local_out = nn.Sequential(nn.Linear(96, 64), nn.GELU(), nn.Linear(64, 256, bias=False))
                nn.init.zeros_(self.local_out[-1].weight)

    def predict(self, batch):
        if self.local_arm == 'BASE' or batch.three_d is None:
            return super().predict(batch)
        z, atoms, bonds = self.encode_modalities(batch)
        fused, weights = self.fuse(z, batch.availability)
        geom = batch.three_d
        bond, atom = geom.incidence_index.long()
        graphs = geom.canonical_graph_index
        local = scatter(bonds[bond], atom, dim=0, dim_size=len(graphs), reduce='mean')
        valid = torch.bincount(atom, minlength=len(graphs)) > 0
        select = graphs[valid]
        if self.local_arm == 'BROADCAST':
            vectors = scatter(local[valid], select, dim=0, dim_size=len(batch.three_d_rows), reduce='mean')[select]
        elif self.local_arm == 'PERMUTE':
            vectors = local[geom.local_permutation[valid]]
        else:
            vectors = local[valid]
        h = self.atom_local(atoms[geom.full_atom_index[valid]])
        g = self.geom_local(vectors)
        residual = self.local_out(torch.cat((h, g, h*g), dim=-1))
        pooled = scatter(residual, select, dim=0, dim_size=len(batch.three_d_rows), reduce='mean')
        fused = fused.index_add(0, batch.three_d_rows, pooled)
        return self.head(fused).view(-1), weights, z
