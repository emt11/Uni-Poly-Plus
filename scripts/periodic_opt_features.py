"""Label-free periodic path counts and matched finite-Trimer conformer statistics."""
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import zlib

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from src.dataset.graph_data import build_periodic_multimer_mol
from src.dataset.trimer_mcl import (
    _ExpectedGeometryFailure,
    audit_double_bond_stereo_coordinates,
    audit_tetrahedral_stereo_coordinates,
)


SCHEMA = "periodic_opt_local_observations_v1"
PATH_WIDTH = 256
CHEM_BINS = 16
MOMENT_WIDTH = 4 * CHEM_BINS
GEO_WIDTH = 2 * MOMENT_WIDTH
FEATURE_NAMES = ("DIST2", "PATH2", "DIST4", "PATH4", "REPEAT", "MEAN", "DIST3")


@lru_cache(maxsize=32768)
def _bucket(tokens, width):
    # All tokens are tuples of Python integers. CRC is stable across processes.
    return zlib.crc32(repr(tokens).encode("ascii")) % width


def _undirected(tokens):
    return min(tokens, tokens[::-1])


def _topology(mol, n):
    """One index per explicit source atom, with signed image on each neighbor."""
    if mol.GetNumAtoms() != 3 * n or not n:
        raise ValueError("trimer and repeat atom mapping disagree")
    labels, adj = [], []
    for i in range(n, 2 * n):
        atom = mol.GetAtomWithIdx(i)
        # Defined tetrahedral stereo is marked without using storage-order CW/CCW.
        labels.append((atom.GetAtomicNum(), atom.GetIsotope(), atom.GetFormalCharge(),
                       int(atom.GetIsAromatic()), atom.GetDegree(), atom.GetTotalNumHs(),
                       int(atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED)))
        row = []
        for bond in atom.GetBonds():
            j = bond.GetOtherAtomIdx(i)
            bond_label = (int(bond.GetBondType()), int(bond.GetStereo()))
            row.append((j % n, j // n - 1, bond_label))
        adj.append(row)
    for i, neighbors in enumerate(adj):
        for j, shift, bond_label in neighbors:
            if (i, -shift, bond_label) not in adj[j]:
                raise ValueError("nonreciprocal lifted bond or bond chemistry")
    return labels, adj


def _layers(root, labels, adj):
    """BFS over (atom,image), preserving multiplicities of tied shortest paths."""
    frontier = {(root, 0): Counter({(labels[root],): 1})}
    seen = set(frontier)
    for _ in range(4):
        layer = defaultdict(Counter)
        for (i, unit), paths in frontier.items():
            for j, shift, bond in adj[i]:
                target = (j, unit + shift)
                if target in seen:
                    continue
                for tokens, multiplicity in paths.items():
                    layer[target][tokens + (bond, labels[j])] += multiplicity
        yield layer
        seen.update(layer)
        frontier = layer


def _path_features(labels, adj):
    n = len(labels)
    out = {key: np.zeros((n, PATH_WIDTH), dtype=np.float64)
           for key in ("DIST2", "PATH2", "DIST4", "PATH4")}
    for i in range(n):
        for hop, layer in enumerate(_layers(i, labels, adj), start=1):
            limits = (2, 4) if hop <= 2 else (4,)
            for (j, _), paths in layer.items():
                endpoints = tuple(sorted((labels[i], labels[j])))
                distance_bin = _bucket((hop, endpoints), PATH_WIDTH)
                total = sum(paths.values())
                for limit in limits:
                    out[f"DIST{limit}"][i, distance_bin] += 1
                for tokens, count in paths.items():
                    path_bin = _bucket(_undirected(tokens), PATH_WIDTH)
                    for limit in limits:
                        out[f"PATH{limit}"][i, path_bin] += count / total
    # Values count physical endpoints per source; pooling downstream divides by n.
    return {key: values.astype(np.float32) for key, values in out.items()}


def _seeds(smiles):
    return [
        int.from_bytes(hashlib.sha256(f"{SCHEMA}|{slot}|{smiles}".encode()).digest()[:4],
                       "little") % 2147483647
        for slot in range(3)
    ]


def _coordinates(mol, seeds):
    if len(Chem.GetMolFrags(mol)) != 1:
        return [], ["disconnected_trimer"] * len(seeds)
    mol_h = Chem.AddHs(mol)
    coords, outcomes = [], []
    for seed in seeds:
        params = AllChem.ETKDGv3()
        params.randomSeed = seed
        params.numThreads = 1
        params.maxIterations = 8
        params.enforceChirality = True
        params.clearConfs = True
        conf = AllChem.EmbedMolecule(mol_h, params)
        if conf < 0:
            outcomes.append("ETKDGv3_no_conformer")
            continue
        xyz = mol_h.GetConformer(conf).GetPositions()
        if xyz.shape != (mol_h.GetNumAtoms(), 3) or not np.isfinite(xyz).all():
            raise FloatingPointError("invalid embedded coordinates")
        try:
            audit_double_bond_stereo_coordinates(mol, xyz[:mol.GetNumAtoms()])
            audit_tetrahedral_stereo_coordinates(mol_h, xyz)
        except _ExpectedGeometryFailure as error:
            outcomes.append(str(error))
            continue
        coords.append(xyz[:mol.GetNumAtoms()].copy())
        outcomes.append("valid")
    return coords, outcomes


def _path_sites(labels, adj, mol):
    """Enumerate real bonds/angles/torsions touching a central-RU endpoint.

    Group translated physical instances for the same rooted lifted path. A path
    is represented if any translate exists in the finite three-unit molecule.
    """
    n = len(labels)
    sites = {length: [] for length in (1, 2, 3)}
    for root in range(n):
        frontier = [((root,), (labels[root],))]
        for length in sites:
            following = []
            for indices, tokens in frontier:
                last = indices[-1]
                for j, shift, bond in adj[last % n]:
                    target = (last // n + shift) * n + j
                    if target in indices:
                        continue
                    path = indices + (target,)
                    full_tokens = tokens + (bond, labels[j])
                    following.append((path, full_tokens))
                    bucket = _bucket(_undirected(full_tokens), CHEM_BINS)
                    copies = []
                    for cell in range(3):
                        ids = tuple(i + cell * n for i in path)
                        if min(ids) < 0 or max(ids) >= 3 * n:
                            continue
                        if any(mol.GetBondBetweenAtoms(a, b) is None
                               for a, b in zip(ids, ids[1:])):
                            raise ValueError("finite/lifted physical site mapping disagrees")
                        copies.append(ids)
                    if copies:
                        sites[length].append((root, bucket, copies))
            frontier = following
    return sites


def _measure(xyz, ids):
    """Return K x M measurements and a common validity mask for each site."""
    bonds = np.diff(xyz[:, ids, :], axis=2)
    norms = np.linalg.norm(bonds, axis=-1)
    if np.any(norms < 1e-8):
        raise ValueError("zero physical bond length in embedded coordinates")
    unit = bonds / norms[..., None]
    if ids.shape[1] == 2:
        return [norms[:, :, 0]], np.ones(len(ids), dtype=bool)
    dot = lambda u, v: np.sum(u * v, axis=-1)
    if ids.shape[1] == 3:
        return [np.clip(-dot(unit[:, :, 0], unit[:, :, 1]), -1, 1)], np.ones(len(ids), bool)
    normal = np.cross(unit[:, :, :-1], unit[:, :, 1:])
    lengths = np.linalg.norm(normal, axis=-1)
    valid = (lengths > 1e-6).all(axis=(0, 2))
    normal /= np.maximum(lengths[..., None], 1e-12)
    left, right = normal[:, :, 0], normal[:, :, 1]
    cos = np.clip(dot(left, right), -1, 1)
    sin = np.clip(dot(np.cross(left, right), unit[:, :, 1]), -1, 1)
    return [cos, sin], valid


def _geometry_features(mol, labels, adj, coordinates):
    n = len(labels)
    outputs = {name: np.zeros((n, GEO_WIDTH), np.float64)
               for name in ("REPEAT", "MEAN", "DIST3")}
    diagnostics = {"physical_sites": [0, 0, 0], "common_valid_sites": [0, 0, 0]}
    if len(coordinates) < 2:
        return {k: v.astype(np.float32) for k, v in outputs.items()}, diagnostics
    xyz = np.stack(coordinates)
    for length, groups in _path_sites(labels, adj, mol).items():
        if not groups:
            continue
        root = np.array([r for r, _, _ in groups])
        bucket = np.array([b for _, b, _ in groups])
        group = np.repeat(np.arange(len(groups)), [len(c) for _, _, c in groups])
        ids = np.array([ids for _, _, copies in groups for ids in copies])
        values, valid = _measure(xyz, ids)
        counts = np.bincount(group[valid], minlength=len(groups))
        diagnostics["physical_sites"][length - 1] = len(ids)
        diagnostics["common_valid_sites"][length - 1] = int(valid.sum())
        group = group[valid]
        # Each translated instance shares weight equally within its lifted
        # path, then each supported rooted path shares weight equally per atom.
        center_norm = np.bincount(root[counts > 0], minlength=n)
        weight = 1.0 / (counts[group] * center_norm[root[group]])
        for k, v in enumerate(values, start=length - 1):
            column = k * CHEM_BINS + bucket[group]
            pos = (root[group], column)
            v = v[:, valid]
            means = v.mean(axis=0)
            np.add.at(outputs["REPEAT"], pos, weight * v[0])
            np.add.at(outputs["MEAN"], pos, weight * means)
            np.add.at(outputs["DIST3"], pos, weight * means)
            # Conformer dispersion at the identical physical tuple, before
            # aggregating over translations, neighbors or hash collisions.
            np.add.at(outputs["DIST3"], (pos[0], column + MOMENT_WIDTH),
                      weight * v.std(axis=0, ddof=0))
    return {k: v.astype(np.float32) for k, v in outputs.items()}, diagnostics


def build_features(smiles):
    """Build one canonical identity record; the caller owns persistence and pooling."""
    mol, meta = build_periodic_multimer_mol(smiles, 3, close_periodic=False)
    n = meta["base_atom_count"]
    labels, adj = _topology(mol, n)
    out = _path_features(labels, adj)
    seeds = _seeds(smiles)
    xyz, outcomes = _coordinates(mol, seeds)
    geometry, diagnostics = _geometry_features(mol, labels, adj, xyz)
    diagnostics.update(outcomes=outcomes, source_atoms=n,
                       source_hydrogens=sum(label[0] == 1 for label in labels),
                       components=len(Chem.GetMolFrags(mol)),
                       connection_bond_policy=meta["connection_bond_policy"],
                       terminal_stereo_unset=len(meta["terminal_stereo_unset"]))
    out.update(geometry, smiles=smiles, schema=SCHEMA, valid_conformers=len(xyz),
               geometry_available=len(xyz) >= 2, seeds=seeds, diagnostics=diagnostics)
    return out
