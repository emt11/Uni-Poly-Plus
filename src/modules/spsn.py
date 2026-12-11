"""Periodic graph, SchNet, and matched simplicial property regressors."""
import torch
from torch import nn

from src.dataset.spsn import SCALES
from src.modules.mcl_ph import SchNetInteraction, cutoff_envelope, rbf_kernel


def reduce_mean(x, dst, count):
    total = x.new_zeros((count, x.shape[-1]))
    size = x.new_zeros((count, 1))
    total.index_add_(0, dst, x)
    size.index_add_(0, dst, x.new_ones((len(dst), 1)))
    return total / size.clamp_min(1.)


def mlp(inputs, width, outputs=None):
    return nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, outputs or width))


class PeriodicGIN(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.atom = nn.Linear(138, width)
        self.bond = nn.Linear(15, width)
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(4))
        self.updates = nn.ModuleList(mlp(width, width) for _ in range(4))
        self.eps = nn.Parameter(torch.zeros(4))

    def forward(self, graph):
        x = self.atom(graph['x'])
        bond = self.bond(graph['cf'])
        left, right = graph['ce']
        for i, (norm, update) in enumerate(zip(self.norms, self.updates, strict=True)):
            v = norm(x)
            neighbors = v.new_zeros(v.shape).index_add_(0, right, torch.nn.functional.silu(v[left] + bond))
            x = x + update((1 + self.eps[i]) * v + neighbors)
        return reduce_mean(x, graph['group'], graph['count'])


class SchNet(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.elements = nn.Embedding(119, width)
        self.bond = nn.Embedding(8, 8)
        self.layers = nn.ModuleList(SchNetInteraction(width, 72) for _ in range(3))

    def forward(self, graph):
        h = self.elements(graph['z'])
        endpoints = graph['edges']
        source = torch.cat([endpoints[0], endpoints[1]])
        target = torch.cat([endpoints[1], endpoints[0]])
        distances = graph['lengths'].repeat(2)
        features = torch.cat([rbf_kernel(distances), self.bond(graph['kinds'].repeat(2))], dim=-1)
        envelope = cutoff_envelope(distances, SCALES[-1])
        for layer in self.layers:
            h = layer(h, source, target, features, envelope, len(h))
        central = graph['central']
        return reduce_mean(h[central], graph['node_group'][central], graph['count'])


class SimplicialLayer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.ModuleList(nn.LayerNorm(width) for _ in range(3))
        self.update = nn.ModuleList(mlp(width, width) for _ in range(3))
        self.adjacent = nn.Linear(width, width, bias=False)
        self.face = nn.Linear(width, width, bias=False)
        self.coface = nn.Linear(width, width, bias=False)
        self.dropout = nn.Dropout(.1)

    def forward(self, states, pair, triangle, cross):
        atom, edge, face = (norm(x) for norm, x in zip(self.norm, states, strict=True))
        left, right = pair
        nodes = torch.cat([left, right])
        neighbor = reduce_mean(atom[torch.cat([right, left])], nodes, len(atom))
        # State-independent geometry is supplied to both arms. Only the
        # learned messages crossing simplex dimension differ.
        if cross:
            atom_msg = reduce_mean(edge.repeat(2, 1), nodes, len(atom))
            edge_msg = (atom[left] + atom[right]) * .5
            edge_ids = triangle.flatten()
            face_msg = edge[triangle].mean(dim=1)
            edge_msg = edge_msg + reduce_mean(face.repeat_interleave(3, dim=0), edge_ids, len(edge))
        else:
            atom_msg, edge_msg, face_msg = atom, edge, face
        atom_input = atom + self.adjacent(neighbor) + self.coface(atom_msg)
        edge_input = edge + self.face(edge_msg)
        face_input = face + self.face(face_msg)
        return tuple(x + self.dropout(update(y)) for x, update, y in zip(
            states, self.update, (atom_input, edge_input, face_input), strict=True
        ))


class SimplicialEncoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.element = nn.Embedding(119, width)
        self.edge_geometry = nn.Sequential(nn.Linear(4, width), nn.SiLU())
        self.bond = nn.Embedding(8, width)
        self.triangle_geometry = mlp(3, width)
        self.layers = nn.ModuleList(SimplicialLayer(width) for _ in range(2))
        self.combine = mlp(3 * width, width)

    def scale(self, graph, threshold, cross):
        mask = graph['lengths'] <= threshold
        faces = graph['triangles']
        include = mask[faces].all(dim=1)
        faces = faces[include]
        local = mask.long().cumsum(0) - 1
        pair = graph['edges'][:, mask]
        distance = graph['lengths'][mask]
        normalized = distance / SCALES[-1]
        radial = torch.stack([normalized, normalized.square(), torch.sin(normalized * torch.pi),
                              torch.cos(normalized * torch.pi)], dim=1)
        atom = self.element(graph['z'])
        edge = self.edge_geometry(radial) + self.bond(graph['kinds'][mask])
        face = self.triangle_geometry(graph['lengths'][faces].sort(dim=1).values / SCALES[-1])
        incidence = local[faces]
        for layer in self.layers:
            atom, edge, face = layer((atom, edge, face), pair, incidence, cross)
        center = graph['central']
        return self.combine(torch.cat([
            reduce_mean(atom[center], graph['node_group'][center], graph['count']),
            reduce_mean(edge, graph['edge_group'][mask], graph['count']),
            reduce_mean(face, graph['triangle_group'][include], graph['count']),
        ], dim=-1))

    def forward(self, graph, cross):
        states = torch.stack([self.scale(graph, cutoff, cross) for cutoff in SCALES])
        pairs = ((0, 1), (0, 2), (1, 2))
        present = graph['available']
        similarity = torch.stack([torch.nn.functional.cosine_similarity(
            states[a], states[b], dim=-1
        ) for a, b in pairs], dim=-1) * present[:, None]
        return states.mean(0), similarity


class Regressor(nn.Module):
    def __init__(self, arm, width=128):
        super().__init__()
        self.arm = arm
        if arm in ('R1', 'R3') or arm.startswith('A'):
            self.periodic = PeriodicGIN(width)
        if arm in ('R2', 'R3'):
            self.geometry = SchNet(width)
        if arm.startswith('A'):
            self.simplicial = SimplicialEncoder(width)
        if arm == 'R4':
            self.fp = mlp(2048, width)
        width_in = width * (2 if arm == 'R3' or arm.startswith('A') else 1)
        self.head = nn.Sequential(nn.LayerNorm(width_in), nn.Linear(width_in, width),
                                  nn.SiLU(), nn.Dropout(.15), nn.Linear(width, 1))
        if arm in ('A3', 'A4', 'A5'):
            self.ph = mlp(35, width)
            if arm == 'A5':
                self.alpha = nn.Parameter(torch.zeros(()))

    def forward(self, graph, *, diagnose=False):
        aux = {}
        if self.arm == 'R4':
            h = self.fp(graph['fp'])
        elif self.arm == 'R1':
            h = self.periodic(graph)
        else:
            present = graph['available'][:, None]
            if self.arm.startswith('A'):
                geo, similarity = self.simplicial(graph, cross=self.arm != 'A1')
                aux['scale_cosine'] = similarity
            else:
                geo = self.geometry(graph)
            geo = geo * present
            if hasattr(self, 'ph'):
                field = 'betti' if self.arm == 'A3' else 'rank'
                delta = self.ph(graph[field]) * present
                if self.arm == 'A5':
                    delta = self.alpha * delta
                    aux['alpha'] = self.alpha.detach()
                aux['ph_to_geometry_norm'] = delta.norm(dim=-1) / geo.norm(dim=-1).clamp_min(1e-6)
                geo = geo + delta
            h = geo if self.arm == 'R2' else torch.cat([self.periodic(graph), geo], dim=-1)
        prediction = self.head(h).squeeze(-1)
        return (prediction, aux) if diagnose else prediction
