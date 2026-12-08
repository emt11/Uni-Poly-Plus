"""Single-model MID50 adaptation to a two-repeat cell with lifted line-graph attention."""

from collections import defaultdict

import numpy as np
import torch
from torch import nn
from torch_geometric.data import Data as Graph

from src.dataset import ua3m_paperfuse as raw
from src.dataset.glt_dual import glt_2d_collate
from src.dataset.ua2d_fast_pretrain import decode_template
from src.dataset.ua3d_pcgr_recovery_r1 import PLAN as CACHE_PLAN

ARMS = ('TRIMER', 'OPEN', 'A', 'B', 'B_DIH', 'B_PT')
AUX = {'B_DIH': 'torsion', 'B_PT': 'transport'}


def _relations(ends, shifts, outward):
    """Enumerate shortest paths up to length two in the covering line graph.

    Each node in the traversal is a (bond, image) pair. Two images of the
    same bond are distinct neighbors even though their learned states tie.
    """
    incident = defaultdict(list)
    for e, (left, right) in enumerate(ends):
        incident[int(left)].append((e, 0, 0))
        incident[int(right)].append((e, 1, int(shifts[e])))
    adjacent = [[] for _ in ends]
    for entries in incident.values():
        for e, end, offset in entries:
            for f, fend, foffset in entries:
                if (e, end) == (f, fend):
                    continue
                cosine = np.dot(outward[e, end], outward[f, fend])
                angle = float(np.arccos(min(1., max(-1., cosine))))
                adjacent[e].append((f, offset - foffset, angle))

    sources, targets, groups, paths, angles, masks, self_path = [], [], [], [], [], [], []
    for e, neighbors in enumerate(adjacent):
        candidates = {(e, 0): [([e, e, -1], [0., 0.], [True, False], True)]}
        for f, q, angle in neighbors:
            candidates.setdefault((f, q), []).append(([e, f, -1], [angle, 0.], [True, False], False))
        direct = set(candidates)
        for f, q, first in neighbors:
            for g, shift, second in adjacent[f]:
                target = (g, q + shift)
                if target not in direct:
                    candidates.setdefault(target, []).append(([e, f, g], [first, second], [True, True], False))
        for (target, _), routes in candidates.items():
            group = len(sources)
            sources.append(e)
            targets.append(target)
            for path, angle, mask, is_self in routes:
                paths.append(path)
                angles.append(angle)
                masks.append(mask)
                self_path.append(is_self)
                groups.append(group)
    return dict(line_source=torch.tensor(sources), line_target=torch.tensor(targets),
                line_path=torch.tensor(paths), line_angle=torch.tensor(angles, dtype=torch.float32),
                line_mask=torch.tensor(masks), line_is_self=torch.tensor(self_path),
                line_path_group=torch.tensor(groups))


def cell_graph(record, arm):
    if arm not in ARMS[1:]:
        raise ValueError('unexpected cell arm')
    if not record['geometry_valid']:
        if not record['reason']:
            raise ValueError('unclassified missing cell geometry')
        return None
    xyz = np.asarray(record['xyz'], dtype=np.float64)
    rotation = np.asarray(record['rotation'], dtype=np.float64)
    translation = np.asarray(record['translation'], dtype=np.float64)
    z = np.asarray(record['atomic_number'])
    bonds = np.asarray(record['bonds'])
    kinds = np.asarray(record['bond_type'])
    if (xyz.shape != (len(z), 3) or bonds.ndim != 2 or bonds.shape[1] != 3
            or kinds.shape != (len(bonds),) or len(bonds) == 0 or len(z) == 0
            or not np.isfinite(xyz).all() or not np.isfinite(translation).all()
            or translation.shape != (3,) or rotation.shape != (3, 3)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=2e-5)
            or abs(np.linalg.det(rotation) - 1) > 2e-5):
        raise ValueError('invalid cell geometry schema or rigid transform')
    ends, shifts = bonds[:, :2], bonds[:, 2]
    if (bonds.dtype.kind not in 'iu' or z.dtype.kind not in 'iu' or kinds.dtype.kind not in 'iu'
            or np.min(ends) < 0 or np.max(ends) >= len(z) or not np.isin(shifts, [-1, 0, 1]).all()
            or np.min(z) < 1 or np.max(z) > 118 or np.min(kinds) < 0 or np.max(kinds) > 4
            or (arm == 'OPEN' and np.any(shifts))):
        raise ValueError('invalid cell bond chemistry or image')
    start = xyz[ends[:, 0]]
    next_xyz = xyz[ends[:, 1]].copy()
    for shift in (-1, 1):
        selected = shifts == shift
        if shift == 1:
            next_xyz[selected] = next_xyz[selected] @ rotation.T + translation
        else:
            next_xyz[selected] = (next_xyz[selected] - translation) @ rotation
    delta = next_xyz - start
    lengths = np.linalg.norm(delta, axis=-1)
    if np.any(lengths <= 1e-6) or not np.isfinite(lengths).all():
        raise ValueError('degenerate physical bond')
    unit = delta / lengths[:, None]
    reverse = -unit.copy()
    reverse[shifts == 1] = reverse[shifts == 1] @ rotation
    reverse[shifts == -1] = reverse[shifts == -1] @ rotation.T
    graph = Graph(**_relations(ends, shifts, np.stack([unit, reverse], axis=1)))
    graph.bond_z_a = torch.tensor(z[ends[:, 0]], dtype=torch.long)
    graph.bond_z_b = torch.tensor(z[ends[:, 1]], dtype=torch.long)
    graph.bond_type = torch.tensor(kinds, dtype=torch.long)
    graph.bond_distance = torch.tensor(lengths, dtype=torch.float32)
    graph.canonical_graph_index = torch.zeros(len(z), dtype=torch.long)
    graph.incidence_index = torch.stack([torch.arange(len(bonds)).repeat_interleave(2),
                                         torch.tensor(ends.reshape(-1), dtype=torch.long)])
    if len(np.unique(ends)) != len(z):
        raise ValueError('cell contains isolated readout atoms')
    graph.geometry_valid = torch.tensor([True])
    if arm in AUX:
        stats = record[AUX[arm]]
        if stats.shape != (len(bonds), 2) or not np.isfinite(stats).all() or np.any(stats < 0) or np.any(stats > 1):
            raise ValueError('invalid directional observations')
        # A zero valid-path fraction removes the bias exactly in either control.
        graph.directional_bias = torch.tensor(stats[:, 1] * (2 * stats[:, 0] - 1), dtype=torch.float32)
    return graph


def pack_graphs(graphs):
    fields = defaultdict(list)
    edge_offset = atom_offset = relation_offset = 0
    for index, graph in enumerate(graphs):
        for field in graph.keys():
            value = graph[field]
            if field in ('line_source', 'line_target'):
                value = value + edge_offset
            elif field == 'line_path':
                value = torch.where(value >= 0, value + edge_offset, value)
            elif field == 'line_path_group':
                value = value + relation_offset
            elif field == 'incidence_index':
                value = value + value.new_tensor([[edge_offset], [atom_offset]])
            elif field == 'canonical_graph_index':
                value = value + index
            fields[field].append(value)
        atom_offset += len(graph.canonical_graph_index)
        edge_offset += len(graph.bond_type)
        relation_offset += len(graph.line_source)
    return Graph(**{k: torch.cat(values, dim=int(k == 'incidence_index')) for k, values in fields.items()})


def materialize(ds, positions, arm, store):
    if arm == 'TRIMER':
        try:
            return raw.collate([ds[j] for j in positions])
        finally:
            ds.cache.memory.clear()
    graphs, present, samples, fingerprints, identities = [], [], [], [], []
    for i, pos in enumerate(positions):
        row, key, smi = ds.indices[pos], ds.keys[pos], ds.smiles[pos]
        locator = ds.cache.mapping[ds.task][row]['cache_key']
        with ds.cache.env.begin() as txn:
            payload = txn.get(locator.encode())
        if payload is None:
            raise ValueError('missing 2D/FP record')
        obj = decode_template(payload)
        if (obj['schema'], obj['plan'], obj['task'], obj['row'], obj['sample_key'], obj['smiles']) != (
                raw.CACHE_SCHEMA, CACHE_PLAN, ds.task, row, key, smi):
            raise ValueError('2D/FP source differs from original row')
        samples.append(obj['clean'])
        fingerprints.append(obj['fp'])
        identities.append(smi)
        cell = store.get(smi, arm)
        if cell['smiles'] != smi:
            raise ValueError('cell identity mismatch')
        graph = cell_graph(cell, arm)
        if graph is not None:
            present.append(i)
            graphs.append(graph)
    rows = torch.tensor(present, dtype=torch.long)
    available = torch.ones((len(samples), 3), dtype=torch.bool)
    available[:, 1] = False
    available[rows, 1] = True
    return raw.ModalBatch(glt_2d_collate(samples), pack_graphs(graphs) if graphs else None,
                          rows, torch.stack(fingerprints), available, identities)


class CellRegressor(nn.Module):
    def __init__(self, backbone, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError('unknown arm')
        self.backbone = backbone.requires_grad_(False)
        self.backbone.head.requires_grad_(True)
        self.arm = arm
        self.eval()

    def train(self, mode=True):
        super().train(False)
        self.training = mode
        self.backbone.head.train(mode)
        return self

    @torch.no_grad()
    def features(self, batch):
        model = self.backbone
        handles = []
        if self.arm in AUX and batch.three_d is not None:
            prior = batch.three_d.directional_bias[batch.three_d.line_source, None]

            def add_prior(layer, args):
                states, source, target, learned_bias = args
                return states, source, target, learned_bias + prior

            handles = [layer.register_forward_pre_hook(add_prior) for layer in model.encoder3d.layers]
        try:
            z, _, _ = model.encode_modalities(batch)
            fused, weights = model.fuse(z, batch.availability)
            if (not torch.isfinite(fused).all() or not torch.isfinite(weights).all()
                    or torch.count_nonzero(weights[~batch.availability])
                    or torch.count_nonzero(z[1][~batch.availability[:, 1]])):
                raise ValueError('invalid fusion features or missing geometry mask')
            return fused
        finally:
            for handle in handles:
                handle.remove()

    def readout(self, features):
        return self.backbone.head(features).view(-1)

    def forward(self, batch):
        return self.readout(self.features(batch))
