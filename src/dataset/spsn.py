"""Label-free carriers for supervised SPSN, using the frozen BASE structures."""
import hashlib
import json
from pathlib import Path

import gudhi
import numpy as np
import torch
from scipy.spatial.distance import cdist

from .glt_dual import bond_paths
from src.training.xc_kernel import generator, fingerprint

SCALES = (2.5, 3.5, 4.5)
COARSE = np.linspace(1.5, 4.5, 6)
FINE = np.linspace(1.5, 4.5, 21)
RANK_INDICES = np.triu_indices(len(COARSE))
TRIANGLE_LIMIT = 50_000
TASKS = ('eea', 'egb', 'egc', 'ei', 'eps', 'nc', 'xc')
DOWN = 'data/processed/mcl_ph_r4_20260930/downstream_direct_01.staging'


def read(path):
    return json.loads(Path(path).read_text())


def write(path, content):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(content, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    temporary.replace(path)


def read_cohort(project, *, labels=False):
    project = Path(project)
    cohort = {}
    for task in TASKS:
        rows = []
        for index, line in enumerate((project / DOWN / f'{task}.jsonl').open()):
            row = json.loads(line)
            smiles = row['normalized_smiles']
            key = hashlib.sha256(smiles.encode()).hexdigest()
            if (row['task'], row['original_row'], row['sample_key']) != (task, index, key):
                raise ValueError(f'{task}/{index}: invalid task identity')
            selected = (key, smiles, row['geometry_status'] == 'PASS')
            rows.append((*selected, float(row['label'])) if labels else selected)
        cohort[task] = rows
    return cohort


def chemistry(record):
    topology = record.topology
    indices = torch.where(topology.lga_spd == 1)[0]
    paths, valid = bond_paths(topology, record.normalized_smiles)
    if not valid[indices, 0].all():
        raise ValueError('missing periodic bond features')
    seam = (topology.lga_source_image_shift[indices] != 0).float()[:, None]
    edges = topology.lga_edge_index[:, indices].long().numpy()
    features = torch.cat([paths[indices, 0], seam], dim=1).numpy()
    fp, _ = fingerprint(record.normalized_smiles, generator())
    fp = np.asarray(list(fp), dtype=np.uint8)
    return dict(x=torch.cat([topology.mips_x.float(), topology.mips_backbone_mask.float()[:, None]], dim=1).numpy(), ce=edges, cf=features, fp=fp)


def geometry(record):
    trimer = record.trimer
    index = trimer.trimer_heavy_indices.long().numpy()
    xyz = trimer.trimer_pos.numpy()[index].astype(np.float64)
    z = trimer.trimer_atomic_number.reshape(-1).numpy()[index]
    offset = trimer.trimer_ru_offset.reshape(-1).numpy()[index]
    base = trimer.trimer_base_ru_atom_id.reshape(-1).numpy()[index]
    canonical_to_base = record.topology.canonical_to_trimer_base_atom_id.numpy()
    base_to_canonical = {int(b): a for a, b in enumerate(canonical_to_base)}
    canonical = np.array([base_to_canonical[int(a)] for a in base], np.int64)
    if not np.isfinite(xyz).all() or np.any(z <= 1) or set(offset) != {-1, 0, 1}:
        raise ValueError('invalid physical Trimer')
    identities = set(zip(offset.tolist(), canonical.tolist()))
    if len(identities) != len(index) or not np.array_equal(
        record.topology.z.numpy()[canonical], z
    ):
        raise ValueError('physical Trimer mismatch with 2D')
    local = {i: j for j, i in enumerate(index.tolist())}
    bonds = {}
    for (a, b), kind in zip(trimer.trimer_edge_index.T.tolist(), trimer.trimer_bond_type.reshape(-1).tolist(), strict=True):
        if a in local and b in local:
            pair = tuple(sorted((local[a], local[b])))
            if pair in bonds and bonds[pair] != kind:
                raise ValueError('conflicting physical bond type')
            bonds[pair] = kind
    return xyz, z, offset, canonical, bonds


def complex_at_maximum(xyz):
    distance = cdist(xyz, xyz)
    left, right = np.where(np.triu(distance <= SCALES[-1], k=1))
    edge_index = np.full(distance.shape, -1, dtype=np.int32)
    edge_index[left, right] = np.arange(len(left), dtype=np.int32)
    triangles = []
    for a, b in zip(left, right, strict=True):
        third = np.flatnonzero((edge_index[a] >= 0) & (edge_index[b] >= 0))
        if len(triangles) + len(third) > TRIANGLE_LIMIT:
            raise ValueError('exact simplex count exceeds registered resource limit')
        triangles.extend((edge_index[a, b], edge_index[a, c], edge_index[b, c]) for c in third)
    return distance, np.stack([left, right]), np.array(triangles, np.int64).reshape(-1, 3)


def betti(intervals, scales):
    birth, death = intervals.T
    return ((birth[:, None] <= scales) & (death[:, None] > scales)).sum(0)


def persistence(distance):
    if gudhi.__version__ != '3.8.0':
        raise RuntimeError('SPSN registration requires GUDHI 3.8.0')
    tree = gudhi.RipsComplex(distance_matrix=distance, max_edge_length=SCALES[-1]).create_simplex_tree(max_dimension=2)
    # A triangle-free graph can have H1 even though its maximal dimension is 1.
    tree.persistence(homology_coeff_field=2, persistence_dim_max=tree.dimension() < 2)
    zero, one = (tree.persistence_intervals_in_dimension(d) for d in (0, 1))
    birth, death = one.T
    count = len(distance)
    rank = ((birth[:, None] <= COARSE[RANK_INDICES[0]]) & (death[:, None] > COARSE[RANK_INDICES[1]])).sum(0)
    shared = []
    for intervals in (zero, one):
        birth_, death_ = intervals.T
        finite = np.isfinite(death_)
        lifetime = death_[finite] - birth_[finite]
        shared.extend((len(intervals) / count, np.count_nonzero(~finite) / count,
                       float(lifetime.mean()) if len(lifetime) else 0.,
                       float(lifetime.max()) if len(lifetime) else 0.))
    shared.extend((betti(zero, COARSE) / count).tolist())
    by_betti = np.r_[shared, betti(one, FINE) / count].astype(np.float32)
    by_rank = np.r_[shared, rank / count].astype(np.float32)
    return by_betti, by_rank, len(one), int(np.isinf(death).sum())


def geometry_carrier(record):
    xyz, z, offsets, canonical, bonds = geometry(record)
    distance, edges, triangles = complex_at_maximum(xyz)
    lengths = distance[tuple(edges)]
    betti_features, rank, bars, censored = persistence(distance)
    kinds = np.array([bonds.get(pair, 0) for pair in map(tuple, edges.T.tolist())], np.int64)
    return dict(z=z, offsets=offsets, canonical=canonical, edges=edges, lengths=lengths.astype(np.float32),
                kinds=kinds, triangles=triangles, betti=betti_features, rank=rank,
                bars=bars, censored=censored)


def create_carrier(record, use_3d=True):
    fields = chemistry(record)
    if use_3d:
        fields.update(geometry_carrier(record))
    return fields


def collate(records):
    """Use compact disjoint unions; original 3D-missing rows retain their IDs."""
    collected = {}
    a_offset = v_offset = e_offset = 0
    availability = []
    for row, record in enumerate(records):
        values = dict(x=record['x'], ce=record['ce'] + a_offset, cf=record['cf'],
                      fp=record['fp'][None, :], group=np.full(len(record['x']), row, np.int64))
        a_offset += len(record['x'])
        present = 'z' in record
        availability.append(present)
        if present:
            edges, triangles = record['edges'], record['triangles']
            values.update(z=record['z'], central=record['offsets'] == 0,
                          edges=edges + v_offset, lengths=record['lengths'], kinds=record['kinds'],
                          triangles=triangles + e_offset,
                          node_group=np.full(len(record['z']), row, np.int64),
                          edge_group=np.full(edges.shape[1], row, np.int64),
                          triangle_group=np.full(len(triangles), row, np.int64))
            v_offset += len(record['z'])
            e_offset += edges.shape[1]
        for name in ('betti', 'rank'):
            values[name] = record.get(name, np.zeros(35, np.float32))[None, :]
        for name, value in values.items():
            collected.setdefault(name, []).append(value)
    result = {}
    empty = dict(z=np.empty(0, np.int64), central=np.empty(0, bool),
                 edges=np.empty((2, 0), np.int64), lengths=np.empty(0, np.float32),
                 kinds=np.empty(0, np.int64), triangles=np.empty((0, 3), np.int64),
                 node_group=np.empty(0, np.int64), edge_group=np.empty(0, np.int64),
                 triangle_group=np.empty(0, np.int64))
    for name, values in collected.items():
        result[name] = torch.from_numpy(np.concatenate(values, axis=1 if name in ('ce','edges') else 0))
    for name, value in empty.items():
        if name not in result:
            result[name] = torch.from_numpy(value)
    result['fp'] = result['fp'].float()
    result['available'] = torch.tensor(availability)
    result['count'] = len(records)
    return result
