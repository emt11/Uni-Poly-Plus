"""Label-free paired geometry pilot on open 3-, 5- and 7-unit chains."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from hashlib import sha256
from itertools import combinations, combinations_with_replacement, product
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import signal
import tempfile
import time
import traceback

import fcntl
import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem, Lipinski
from scipy.spatial.distance import pdist
from threadpoolctl import threadpool_limits
import torch

from scripts.periodic_opt_features import _measure
from src.dataset.canonical_periodic import build_canonical_periodic_topology
from src.dataset.graph_data import build_periodic_multimer_mol
from src.dataset.trimer_mcl import (
    _ExpectedGeometryFailure,
    _bond_code,
    audit_double_bond_stereo_coordinates,
    audit_tetrahedral_stereo_coordinates,
)


ROOT = Path(__file__).resolve().parents[1]
ROWS = ROOT / 'results/ua3d_path_degree_20261124/r1/inputs/rows.json'
SCHEMA = 'add_response_geometry_p4_v1'
N_STRUCTURES = 128
LENGTHS = (3, 5, 7)
STARTS = (0, 1, 2, 3)
MAX_WORKERS = 8
EMBED_TIMEOUT_SECONDS = 60
ATTEMPT_TIMEOUT_SECONDS = 120
EMBED_ITERATIONS = 200
MMFF_ITERATIONS = 500
MMFF_FORCE_TOL = 1e-4
MMFF_ENERGY_TOL = 1e-6
CAPPING = 'missing_seam_bond_order_hydrogen_equivalents'
CONTACT_CUTOFF = 4.5
CLASH_RATIO = 0.60
MIN_SUPPORTED = 2
HOST_ADMISSION = dict(sample_period_seconds=5, memory_free_min_bytes=60 * 2**30,
                      disk_free_min_bytes=128 * 2**30, cpu_load_fraction_max=0.82,
                      io_full_avg10_pct_max=2.0)


class GeometryInvariantError(RuntimeError):
    """Stop the pilot when a topology, coordinate or archive invariant fails."""


def require(condition, message):
    if not condition:
        raise GeometryInvariantError(message)


def structure_descriptors(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {'stratum': 'unparsed', 'heavy_atoms': None, 'aromatic': None, 'rotatable_bonds': None}
    require(Chem.MolToSmiles(mol, canonical=True) == smiles, 'source smiles must be canonical')
    heavy = sum(atom.GetAtomicNum() > 1 for atom in mol.GetAtoms())
    aromatic = any(atom.GetIsAromatic() for atom in mol.GetAtoms())
    rotatable = Lipinski.NumRotatableBonds(mol)
    size = int(np.searchsorted([8, 16, 24], heavy))
    return {'stratum': f'{size}/{int(aromatic)}/{int(rotatable >= 3)}',
            'heavy_atoms': heavy, 'aromatic': aromatic, 'rotatable_bonds': rotatable}


def select_structures(rows, size=N_STRUCTURES):
    """Cycle sorted strata after ranking unique keys independently inside each stratum."""
    unique = {}
    for entries in rows.values():
        for entry in entries:
            key, smiles = entry['key'], entry['smiles']
            require(sha256(smiles.encode()).hexdigest() == key, 'source key/smiles mismatch')
            unique[key] = smiles
    require(0 < size <= len(unique), 'insufficient unique structure keys')
    groups = defaultdict(list)
    for key, smiles in unique.items():
        record = dict(key=key, smiles=smiles, **structure_descriptors(smiles))
        groups[record['stratum']].append(record)
    population = {s: len(items) for s, items in sorted(groups.items())}
    queues = deque(deque(sorted(groups[s], key=lambda r: sha256(
        f'{SCHEMA}/cohort/{r["key"]}'.encode()).digest())) for s in sorted(groups))
    selected = []
    while len(selected) < size:
        group = queues.popleft()
        selected.append(group.popleft())
        if group:
            queues.append(group)
    return selected, population


def candidate_seed(key, length, start):
    digest = sha256(f'{SCHEMA}/etkdg/{key}/{length}/{start}'.encode()).digest()
    return int.from_bytes(digest[:8], 'big') % 2_147_483_646 + 1


def bond_table(mol):
    bonds = [(*sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx())), _bond_code(b)) for b in mol.GetBonds()]
    return np.asarray(sorted(bonds), dtype=np.int32).reshape(-1, 3)


def mapped_chain(smiles, length, canonical):
    source = Chem.MolFromSmiles(smiles)
    mol, meta = build_periodic_multimer_mol(source, length, close_periodic=False,
                                           terminal_capping=CAPPING)
    if len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError('disconnected_open_chain')
    with_h = Chem.AddHs(mol)
    require(all(atom.GetNumImplicitHs() == 0 for atom in with_h.GetAtoms()), 'non-explicit H')
    atom = np.asarray([(a.GetAtomicNum(), a.GetIsotope(), a.GetFormalCharge())
                       for a in with_h.GetAtoms()], dtype=np.int32)
    source_count = mol.GetNumAtoms()
    units = np.asarray(meta['unit_atoms'], dtype=np.int32)
    mapping = canonical.canonical_to_trimer_base_atom_id.numpy()
    require(units.shape == (length, len(mapping)) and
            np.array_equal(np.sort(units.ravel()), np.arange(source_count)) and
            np.array_equal(np.sort(mapping), np.arange(len(mapping))), 'non-bijective RU mapping')
    ru_id = np.full(len(atom), -1, dtype=np.int32)
    ru_id[units[:, mapping]] = np.arange(len(mapping))
    offset = np.full(len(atom), length, dtype=np.int32)
    offset[units] = np.arange(length)[:, None] - length // 2
    source_identity = np.asarray([(a.GetAtomicNum(), a.GetIsotope(), a.GetFormalCharge())
                                  for a in mol.GetAtoms()])
    unit_identity = np.asarray([(source.GetAtomWithIdx(i).GetAtomicNum(),
                                source.GetAtomWithIdx(i).GetIsotope(),
                                source.GetAtomWithIdx(i).GetFormalCharge())
                               for i in meta['base_atom_to_source']])
    require(np.array_equal(atom[:source_count], source_identity) and
            np.all(atom[units] == unit_identity[None, :, :]) and
            np.array_equal(unit_identity[mapping, 0], canonical.atomic_numbers.numpy()),
            'element, isotope or charge mapping mismatch')
    require(np.all(atom[source_count:] == [1, 0, 0]), 'unexpected atom appended by AddHs')
    h_parent = np.full(len(atom), -1, dtype=np.int32)
    for i in np.flatnonzero(atom[:, 0] == 1):
        neighbors = [a.GetIdx() for a in with_h.GetAtomWithIdx(int(i)).GetNeighbors()]
        require(len(neighbors) == 1 and atom[neighbors[0], 0] > 1, 'invalid physical H parent')
        parent = h_parent[i] = neighbors[0]
        require(i >= source_count or offset[i] == offset[parent], 'source H RU mismatch')
        offset[i] = offset[parent]

    caps = np.asarray([(x['atom'], x['count']) for x in meta['terminal_cap_hydrogens']], dtype=np.int32)
    require(caps.shape == (2, 2), 'missing cap declaration')
    for parent, count in caps:
        require(np.count_nonzero((h_parent == parent) & (ru_id < 0)) >= count, 'missing terminal cap H')
    bonds = bond_table(with_h)
    source_bonds = bonds[np.all(bonds[:, :2] < source_count, axis=1)]
    require(np.array_equal(source_bonds, bond_table(mol)), 'AddHs changed source bonds')
    ends = source_bonds[:, :2]
    crossing = np.diff(offset[ends], axis=1).ravel() != 0
    seams = np.asarray(meta['inter_unit_edges'], dtype=np.int32).reshape(-1, 2)
    seam_type = {str(Chem.BondType.SINGLE): 1, str(Chem.BondType.DOUBLE): 2,
                 str(Chem.BondType.TRIPLE): 3}[str(meta['attachment_bond_type'])]
    require(np.array_equal(ends[crossing], np.sort(seams, axis=1)) and
            len(seams) == length - 1 and np.all(source_bonds[crossing, 2] == seam_type),
            'physical seam bonds mismatch')
    require(np.all(atom[seams, 0] > 1), 'non-heavy seam endpoint')
    local_reference = None
    for image in range(-(length // 2), length // 2 + 1):
        internal = source_bonds[np.all(offset[ends] == image, axis=1)]
        signature = sorted(tuple(pair) for pair in np.column_stack((
            np.sort(ru_id[internal[:, :2]], axis=1), internal[:, 2])))
        if local_reference is None:
            local_reference = signature
        require(signature == local_reference, 'internal physical bond identity across copies')

    expected = {(a, b, shift) for (a, b), shift, hops in zip(
        canonical.lga_edge_index.T.tolist(), canonical.lga_source_image_shift.tolist(),
        canonical.lga_spd.tolist()) if hops == 1}
    directed = np.concatenate((ends, ends[:, ::-1]))
    for image in range(1 - length // 2, length // 2):
        observed = {(int(ru_id[a]), int(ru_id[b]), int(offset[a] - image))
                    for a, b in directed if offset[b] == image}
        require(observed == expected, 'physical open chain and lifted canonical graph disagree')

    payload = dict(atomic_number=atom[:, 0], isotope=atom[:, 1], formal_charge=atom[:, 2],
                   canonical_atom_id=ru_id, ru_offset=offset, hydrogen_parent=h_parent,
                   physical_bonds=bonds, seam_bonds=seams, terminal_cap_counts=caps,
                   terminal_stereo_unset_count=np.asarray(len(meta['terminal_stereo_unset'])))
    return mol, with_h, payload


def crop_payload(xyz, topology):
    indices = np.flatnonzero(np.abs(topology['ru_offset']) <= 1)
    bonds = topology['physical_bonds']
    remap = np.full(len(xyz), -1, dtype=np.int32)
    remap[indices] = np.arange(len(indices))
    crop_ends = remap[bonds[:, :2]]
    contained = np.all(crop_ends >= 0, axis=1)
    return dict(crop_full_atom_index=indices, crop_coordinates_angstrom=xyz[indices],
                crop_physical_bonds=np.column_stack((crop_ends[contained], bonds[contained, 2])))


def heavy_window(archive):
    offset = archive['ru_offset']
    canonical = archive['canonical_atom_id']
    nodes = np.flatnonzero((np.abs(offset) <= 1) & (archive['atomic_number'] > 1))
    nodes = nodes[np.lexsort((canonical[nodes], offset[nodes]))]
    require(np.all(canonical[nodes] >= 0), 'heavy atoms lack canonical IDs')
    signature = np.column_stack([archive[k][nodes] for k in (
        'ru_offset', 'canonical_atom_id', 'atomic_number', 'isotope', 'formal_charge')])
    reverse = np.full(len(offset), -1, dtype=np.int32)
    reverse[nodes] = np.arange(len(nodes))
    bonds = archive['physical_bonds']
    ends = reverse[bonds[:, :2]]
    good = np.all(ends >= 0, axis=1)
    mapped = np.column_stack((np.sort(ends[good], axis=1), bonds[good, 2]))
    mapped = mapped[np.lexsort((mapped[:, 2], mapped[:, 1], mapped[:, 0]))]
    return signature, mapped, archive['coordinates_angstrom'][nodes]


def local_sites(bonds, offsets):
    neighbors = [set() for _ in offsets]
    for a, b, _ in bonds:
        neighbors[a].add(b)
        neighbors[b].add(a)
    central_bonds = bonds[np.any(offsets[bonds[:, :2]] == 0, axis=1), :2]
    angles = [(a, b, c) for b in np.flatnonzero(offsets == 0)
              for a, c in combinations(sorted(neighbors[b]), 2)]
    torsions = [(a, b, c, d) for b, c, _ in bonds if offsets[b] != offsets[c]
                for a in sorted(neighbors[b] - {c}) for d in sorted(neighbors[c] - {a, b})]
    return (central_bonds, np.asarray(angles, dtype=np.int32).reshape(-1, 3),
            np.asarray(torsions, dtype=np.int32).reshape(-1, 4))


def kabsch_errors(a, b):
    require(len(a) > 0 and a.shape == b.shape, 'mismatched alignment arrays')
    a, b = a - a.mean(axis=0), b - b.mean(axis=0)
    left, _, right = np.linalg.svd(a.T @ b)
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(left @ right)
    return np.linalg.norm(a @ (left @ correction @ right) - b, axis=1)


def describe(values):
    if len(values) == 0:
        return None
    p10, median, p90 = np.quantile(values, [0.10, 0.50, 0.90])
    return dict(n=len(values), mean=float(np.mean(values)), p10=float(p10),
                median=float(median), p90=float(p90), maximum=float(np.max(values)))


def contact_summary(distances, mask):
    eligible = distances[mask]
    n = len(eligible)
    count = int(np.count_nonzero(eligible <= CONTACT_CUTOFF))
    return dict(opportunities=n, contacts=count, fraction=count / n if n else None,
                min_distance_angstrom=float(eligible.min()) if n else None)


def direction_correlation(xyz, offsets):
    centroids = np.stack([xyz[offsets == s].mean(axis=0) for s in np.unique(offsets)])
    steps = np.diff(centroids, axis=0)
    norms = np.linalg.norm(steps, axis=-1)
    unit = steps / np.maximum(norms[:, None], 1e-8)
    stats = {}
    for lag in range(1, len(steps)):
        valid = (norms[:-lag] > 1e-8) & (norms[lag:] > 1e-8)
        dots = np.clip(np.sum(unit[:-lag][valid] * unit[lag:][valid], axis=-1), -1, 1)
        stats[str(lag)] = dict(opportunities=len(valid), cosine=describe(dots))
    return stats


def frame_metrics(xyz, mol_h, topology):
    heavy = np.flatnonzero(topology['atomic_number'] > 1)
    points = xyz[heavy]
    offsets = topology['ru_offset'][heavy]
    ai, aj = np.triu_indices(len(heavy), 1)
    pair_distances = pdist(points)
    graph_distance = Chem.GetDistanceMatrix(mol_h)[heavy[ai], heavy[aj]]
    left, right = offsets[ai], offsets[aj]
    separation = np.abs(right - left)
    radii = np.asarray([Chem.GetPeriodicTable().GetRvdw(int(z))
                        for z in topology['atomic_number'][heavy]])
    ratio = pair_distances / (radii[ai] + radii[aj])
    nonlocal_pair = graph_distance >= 3
    collisions = nonlocal_pair & (ratio < CLASH_RATIO)
    physical_ends = topology['physical_bonds'][:, :2]
    physical_distances = np.linalg.norm(xyz[physical_ends[:, 0]] - xyz[physical_ends[:, 1]], axis=1)
    broken = (physical_distances < 0.5) | (physical_distances > 3.0)
    report = dict(clash_pairs=int(collisions.sum()), nonbonded_heavy_pairs=int(nonlocal_pair.sum()),
                  min_nonbonded_heavy_vdw_ratio=float(ratio[nonlocal_pair].min()) if nonlocal_pair.any() else None,
                  invalid_bond_lengths=int(broken.sum()), bond_lengths_angstrom=describe(physical_distances))
    for kind, keep, atoms in (
        ('full', np.ones(len(ai), dtype=bool), np.ones(len(heavy), dtype=bool)),
        ('crop', (np.abs(left) <= 1) & (np.abs(right) <= 1), np.abs(offsets) <= 1),
    ):
        contacts = keep & (separation >= 2) & (graph_distance >= 4)
        central_contacts = contacts & ((left == 0) | (right == 0))
        report[kind] = dict(
            contacts=contact_summary(pair_distances, contacts),
            center_contacts=contact_summary(pair_distances, central_contacts),
            contacts_by_ru_separation={str(s): contact_summary(pair_distances, contacts & (separation == s))
                                       for s in range(2, int(np.ptp(offsets[atoms])) + 1)},
            direction=direction_correlation(points[atoms], offsets[atoms]),
        )
    require(report['crop']['contacts']['contacts'] <= report['full']['contacts']['contacts'] and
            report['crop']['center_contacts']['opportunities'] == 0, 'invalid full/crop contact accounting')
    return report


def local_geometry(archive):
    signature, bonds, xyz = heavy_window(archive)
    sites = local_sites(bonds, signature[:, 0])
    local = {}
    for name, ids in zip(('bond', 'angle', 'seam_torsion'), sites, strict=True):
        fields, valid = _measure(xyz[None, :, :], ids)
        if name == 'bond':
            values = fields[0][0]
        elif name == 'angle':
            values = np.degrees(np.arccos(fields[0][0]))
        else:
            values = np.degrees(np.arctan2(fields[1][0], fields[0][0]))
        local[name] = (ids, values, valid)
    return signature, bonds, xyz, local


def compare_frames(a, b):
    signature, bonds, left, left_local = a
    other_signature, other_bonds, right, right_local = b
    require(np.array_equal(signature, other_signature) and np.array_equal(bonds, other_bonds),
            'crop atom or physical bond mismatch across lengths/starts')
    errors = kabsch_errors(left, right)
    result = dict(window_rmsd_angstrom=float(np.sqrt(np.mean(errors**2))),
                  central_rmsd_angstrom=float(np.sqrt(np.mean(errors[signature[:, 0] == 0]**2))))
    for name, units in (('bond', 'angstrom'), ('angle', 'degrees'), ('seam_torsion', 'degrees')):
        ids, values, valid = left_local[name]
        other_ids, other_values, other_valid = right_local[name]
        require(np.array_equal(ids, other_ids), 'matched local physical site index mismatch')
        delta = np.abs(values[valid & other_valid] - other_values[valid & other_valid])
        if name == 'seam_torsion':
            delta = np.minimum(delta, 360.0 - delta)
        result[f'{name}_absolute_difference_{units}'] = describe(delta)
        result[f'{name}_sites'] = len(ids)
    return result


def declarations(mol, mol_h, xyz):
    return dict(double_bond=audit_double_bond_stereo_coordinates(mol, xyz[:mol.GetNumAtoms()]),
                tetrahedral=audit_tetrahedral_stereo_coordinates(mol_h, xyz))


def create_conformer(entry, result):
    started = time.monotonic()
    try:
        smiles, length = entry['smiles'], entry['length']
        canonical = build_canonical_periodic_topology(smiles, max_hops=1)
        require(canonical.normalized_canonical_smiles == smiles, 'canonical sidecar identity mismatch')
        mol, mol_h, topology = mapped_chain(smiles, length, canonical)
    except (ValueError, Chem.MolSanitizeException) as exc:
        result.update(status='BUILD_FAILED', reason=str(exc), build_seconds=time.monotonic() - started)
        return None
    result.update(build_seconds=time.monotonic() - started, atoms=mol_h.GetNumAtoms(),
                  heavy_atoms=int(np.count_nonzero(topology['atomic_number'] > 1)),
                  terminal_stereo_unset_count=int(topology['terminal_stereo_unset_count']))
    require(result['heavy_atoms'] > 0, 'chain without heavy atoms')
    properties = AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant='MMFF94s')
    if properties is None:
        result.update(status='MMFF_UNSUPPORTED', reason='missing MMFF94s parameters')
        return None
    params = AllChem.ETKDGv3()
    params.randomSeed = entry['seed']
    params.numThreads = 1
    params.maxIterations = EMBED_ITERATIONS
    params.timeout = EMBED_TIMEOUT_SECONDS
    params.useRandomCoords = False
    params.enforceChirality = True
    params.pruneRmsThresh = -1.0
    params.trackFailures = True
    started = time.monotonic()
    result.update(embed_called=True)
    conf_id = AllChem.EmbedMolecule(mol_h, params)
    result.update(embed_seconds=time.monotonic() - started,
                  embed_failure_counts=[int(x) for x in params.GetFailureCounts()], embedded=conf_id >= 0)
    if conf_id < 0:
        result.update(status='ETKDG_FAILED', reason='ETKDGv3 did not emit a conformer')
        return None
    ff = AllChem.MMFFGetMoleculeForceField(mol_h, properties, nonBondedThresh=100.0,
                                           confId=conf_id, ignoreInterfragInteractions=False)
    require(ff is not None, 'MMFF94s force field failed after parameter check')
    started = time.monotonic()
    result.update(mmff_called=True)
    mmff_status = ff.Minimize(maxIts=MMFF_ITERATIONS, forceTol=MMFF_FORCE_TOL, energyTol=MMFF_ENERGY_TOL)
    energy = ff.CalcEnergy()
    result.update(mmff_status=mmff_status, mmff_seconds=time.monotonic() - started,
                  energy_kcal_per_mol=float(energy), converged=mmff_status == 0)
    conformer = mol_h.GetConformer(conf_id)
    xyz = np.asarray(conformer.GetPositions(), dtype='<f8')
    require(conformer.Is3D() and xyz.shape == (mol_h.GetNumAtoms(), 3) and np.isfinite(xyz).all(),
            'nonfinite or malformed conformer coordinates')
    require(np.isfinite(energy) and mmff_status in (0, 1), 'invalid MMFF94s status or energy')
    topology.update(crop_payload(xyz, topology), coordinates_angstrom=xyz)
    result['metrics'] = frame_metrics(xyz, mol_h, topology)
    status = 'VALID' if mmff_status == 0 else 'MMFF_NONCONVERGED'
    if result['metrics']['invalid_bond_lengths'] or result['metrics']['clash_pairs']:
        status = 'GEOMETRY_REJECTED'
    try:
        result['stereo_audit'] = declarations(mol, mol_h, xyz)
    except _ExpectedGeometryFailure as exc:
        status = 'STEREO_REJECTED'
        result['reason'] = str(exc)
    if not result['metrics']['invalid_bond_lengths']:
        signature, _, _, local = local_geometry(topology)
        torsion_sites, torsions, valid = local['seam_torsion']
        topology.update(seam_torsion_sites=signature[torsion_sites, :2],
                        seam_torsion_degrees=torsions, seam_torsion_defined=valid)
        radians = np.radians(torsions[valid])
        result['metrics']['crop_seam_torsion'] = dict(sites=len(valid), defined=int(valid.sum()),
            mean_cosine=float(np.cos(radians).mean()) if len(radians) else None,
            mean_sine=float(np.sin(radians).mean()) if len(radians) else None)
    result.update(status=status, usable=status == 'VALID', coordinate_sha256=sha256(xyz.tobytes()).hexdigest())
    return topology


def sha_file(path):
    with path.open('rb') as stream:
        digest = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def publish(path, writer, replace=False):
    fd, pending = tempfile.mkstemp(prefix=f'.{path.name}.', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            os.replace(pending, path)
        else:
            os.link(pending, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(pending).unlink(missing_ok=True)


def write_json(path, value, replace=False):
    publish(path, lambda stream: stream.write((json.dumps(
        value, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode()), replace)


def read_json(file):
    return json.loads(file.read_bytes())


def attempts(structures):
    return [dict(key=row['key'], smiles=row['smiles'], length=n, start=s,
                 seed=candidate_seed(row['key'], n, s))
            for row in structures for n, s in product(LENGTHS, STARTS)]


def manifest(deadline_epoch):
    source = ROWS.read_bytes()
    selected, population = select_structures(json.loads(source))
    plan = attempts(selected)
    require(len(plan) == 1536 and len({x['seed'] for x in plan}) == len(plan), 'attempt or seed budget mismatch')
    files = ('scripts/add_response_geometry.py', 'scripts/periodic_opt_features.py',
             'src/dataset/canonical_periodic.py', 'src/dataset/graph_data.py', 'src/dataset/trimer_mcl.py')
    return dict(schema=SCHEMA, source=str(ROWS.relative_to(ROOT)), source_sha256=sha256(source).hexdigest(),
                code_sha256={name: sha_file(ROOT / name) for name in files}, rdkit=rdBase.rdkitVersion,
                numpy=np.__version__, structures=selected, population_by_stratum=population,
                selection={'size_edges_inclusive': [8, 16, 24], 'aromatic': 'any aromatic atom in P-SMILES',
                           'flexible': 'Lipinski.NumRotatableBonds(P-SMILES) >= 3',
                           'ordering': 'round-robin sorted strata; SHA256(schema/cohort/key) within stratum',
                           'selected_fields_from_source': ['key', 'smiles']},
                attempts=plan, attempt_budget=len(plan), deadline_epoch=deadline_epoch,
                embed=dict(method='ETKDGv3', timeout_seconds=EMBED_TIMEOUT_SECONDS, num_threads=1,
                           max_iterations=EMBED_ITERATIONS, use_random_coordinates=False,
                           enforce_chirality=True, prune_rms_threshold=-1.0),
                force_field=dict(method='MMFF94s', max_iterations=MMFF_ITERATIONS,
                                 force_tolerance=MMFF_FORCE_TOL, energy_tolerance=MMFF_ENERGY_TOL,
                                 non_bonded_threshold=100.0), capping=CAPPING,
                hard_attempt_timeout_seconds=ATTEMPT_TIMEOUT_SECONDS, max_workers=MAX_WORKERS,
                host_admission=HOST_ADMISSION,
                common_support=dict(usable_per_length=MIN_SUPPORTED, lengths=list(LENGTHS)),
                measurements=dict(clash_vdw_ratio=CLASH_RATIO, clash_min_covalent_hops=3,
                                  valid_bond_angstrom=[0.5, 3.0], contact_max_angstrom=CONTACT_CUTOFF,
                                  contact_min_covalent_hops=4, contact_min_ru_separation=2,
                                  directions='ordered heavy-atom RU centroid steps',
                                  crop='same frame; all atoms with |RU offset| <= 1 and induced bonds',
                                  alignment='proper Kabsch on mapped central three-RU heavy atoms'),
                resume='consume each admission once; resume only never-admitted IDs with this manifest')


def attempt_name(entry):
    return f'{entry["key"]}.n{entry["length"]}.s{entry["start"]}'


def archive_path(out, entry):
    return out / 'archives' / f'{attempt_name(entry)}.npz'


def record_path(out, entry):
    return out / 'records' / f'{attempt_name(entry)}.json'


def run_attempt(out, entry):
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    started = time.monotonic()
    report = dict(attempt=entry, pid=os.getpid(), process_group=os.getpgrp(),
                  started_epoch=time.time(), usable=False, embed_called=False, embedded=False,
                  mmff_called=False, converged=False)
    try:
        arrays = create_conformer(entry, report)
        if arrays is not None:
            path = archive_path(out, entry)
            publish(path, lambda stream: np.savez_compressed(stream, **arrays))
            report['archive_sha256'] = sha_file(path)
    except Exception:
        report.update(status='FATAL', traceback=traceback.format_exc(), usable=False)
    report.update(finished_epoch=time.time(), seconds=time.monotonic() - started,
                  cpu_seconds=time.process_time())
    write_json(record_path(out, entry), report)
    if report['status'] == 'FATAL':
        raise SystemExit(1)


def checked_archive(out, report):
    path = archive_path(out, report['attempt'])
    require(sha_file(path) == report['archive_sha256'], f'archive SHA256 mismatch: {path}')
    with np.load(path, allow_pickle=False) as source:
        archive = {name: source[name] for name in source.files}
    xyz = archive['coordinates_angstrom']
    require(xyz.dtype == np.dtype('<f8') and xyz.shape == (report['atoms'], 3) and
            np.isfinite(xyz).all() and sha256(xyz.tobytes()).hexdigest() == report['coordinate_sha256'],
            f'coordinate identity mismatch: {path}')
    for name, values in crop_payload(xyz, archive).items():
        require(np.array_equal(archive[name], values), f'crop differs from source frame: {path} {name}')
    return archive


def consume_result(out, entry, absent_status, exit_code=None):
    path = record_path(out, entry)
    if not path.exists():
        report = dict(attempt=entry, status=absent_status, usable=False, embed_called=None,
                      embedded=None, mmff_called=None, converged=None, observed_worker_exit=exit_code,
                      finished_epoch=time.time())
        archive = archive_path(out, entry)
        if archive.exists():
            report['uncommitted_archive_sha256'] = sha_file(archive)
        write_json(path, report)
        return report
    report = read_json(path)
    require(report['attempt'] == entry, f'attempt receipt identity mismatch: {path}')
    require(report['usable'] == (report['status'] == 'VALID'), f'candidate status mismatch: {path}')
    if 'archive_sha256' in report:
        checked_archive(out, report)
    else:
        require(not report['usable'], f'missing archive: {path}')
    return report


def coverage(plan, reports):
    states = [reports.get(attempt_name(x), {'status': 'NOT_ADMITTED'}) for x in plan]
    n = len(plan)
    status = dict(sorted(Counter(value['status'] for value in states).items()))
    result = dict(registered=n, admitted=n - status.get('NOT_ADMITTED', 0), status=status)
    for label in ('embed_called', 'embedded', 'mmff_called', 'converged', 'usable'):
        count = sum(state.get(label) is True for state in states)
        unknown = sum(label in state and state[label] is None for state in states)
        result[label] = dict(count=count, fraction_of_registered=count / n, unknown=unknown)
    result['converged_fraction_of_confirmed_mmff_calls'] = (
        result['converged']['count'] / result['mmff_called']['count'] if result['mmff_called']['count'] else None)
    return result


def comparisons_for_key(out, key_results):
    usable = {n: [x for x in key_results if x['attempt']['length'] == n and x['usable']] for n in LENGTHS}
    counts = {n: len(usable[n]) for n in LENGTHS}
    common = min(counts.values()) >= MIN_SUPPORTED
    result = dict(usable_by_length=counts, common_support=common, comparison_groups={})
    if not common:
        return result
    local = {n: [(x['attempt']['start'], local_geometry(checked_archive(out, x))) for x in usable[n]]
             for n in LENGTHS}
    for a, b in combinations_with_replacement(LENGTHS, 2):
        pairs = combinations(local[a], 2) if a == b else product(local[a], local[b])
        result['comparison_groups'][f'{a}/{b}'] = [dict(left_start=i, right_start=j, **compare_frames(x, y))
                                                 for (i, x), (j, y) in pairs]
    return result


def paired_statistics(key_info):
    names = ('window_rmsd_angstrom', 'central_rmsd_angstrom', 'bond_absolute_difference_angstrom',
             'angle_absolute_difference_degrees', 'seam_torsion_absolute_difference_degrees')
    metrics = {name: defaultdict(list) for name in names}
    within_comparison = {name: defaultdict(list) for name in names}
    for info in key_info:
        arrays = {}
        for group, pairs in info['comparison_groups'].items():
            for name in names:
                values = [x[name]['mean'] if isinstance(x[name], dict) else x[name]
                          for x in pairs if x[name] is not None]
                if values:
                    arrays[group, name] = value = float(np.median(values))
                    metrics[name][group].append(value)
        for a, b in combinations(LENGTHS, 2):
            for name in names:
                same_a, cross, same_b = (arrays.get((group, name)) for group in (f'{a}/{a}', f'{a}/{b}', f'{b}/{b}'))
                if None not in (same_a, cross, same_b):
                    within_comparison[name][f'{a}/{b}'].append(cross - (same_a + same_b) / 2)
    return dict(key_equal_median_pair_statistics={name: {group: describe(v) for group, v in items.items()}
                                                  for name, items in metrics.items()},
                key_equal_cross_length_minus_mean_of_within_length_medians={
                    name: {group: describe(v) for group, v in items.items()}
                    for name, items in within_comparison.items()})


def full_crop_statistics(reports, common_keys):
    output = {}
    for length in LENGTHS:
        by_key = defaultdict(lambda: defaultdict(list))
        for x in reports.values():
            entry = x['attempt']
            if not x['usable'] or entry['key'] not in common_keys or entry['length'] != length:
                continue
            stats = by_key[entry['key']]
            frame = x['metrics']
            full, crop = frame['full'], frame['crop']
            stats['full_minus_crop_contacts'].append(full['contacts']['contacts'] - crop['contacts']['contacts'])
            stats['full_minus_crop_contact_opportunities'].append(
                full['contacts']['opportunities'] - crop['contacts']['opportunities'])
            for scope, region in (('full', full), ('crop', crop)):
                for label in ('contacts', 'center_contacts'):
                    if region[label]['fraction'] is not None:
                        stats[f'{scope}_{label}_fraction'].append(region[label]['fraction'])
                for separation, contact in region['contacts_by_ru_separation'].items():
                    if contact['fraction'] is not None:
                        stats[f'{scope}_contact_fraction_ru_separation_{separation}'].append(contact['fraction'])
                for lag, correlations in region['direction'].items():
                    if correlations['cosine'] is not None:
                        stats[f'{scope}_direction_cosine_lag_{lag}'].append(correlations['cosine']['mean'])
            for lag in set(full['direction']) & set(crop['direction']):
                c_long = full['direction'][lag]['cosine']
                c_crop = crop['direction'][lag]['cosine']
                if c_long is not None and c_crop is not None:
                    stats[f'full_minus_crop_direction_cosine_lag_{lag}'].append(c_long['mean'] - c_crop['mean'])
        aggregate = defaultdict(list)
        for stats in by_key.values():
            for metric, values in stats.items():
                aggregate[metric].append(float(np.mean(values)))
        output[length] = dict(keys=len(by_key), key_equal=dict(sorted(
            (metric, describe(values)) for metric, values in aggregate.items())))
    return output


def summaries(out, registration, reports):
    plan, structures = registration['attempts'], registration['structures']
    per_key = defaultdict(list)
    for result in reports.values():
        per_key[result['attempt']['key']].append(result)
    info = {row['key']: comparisons_for_key(out, per_key[row['key']]) for row in structures}
    groups = defaultdict(list)
    for row in structures:
        groups[row['stratum']].append(row['key'])
    common = {key for key, entry in info.items() if entry['common_support']}
    summary = dict(coverage=coverage(plan, reports), common_support=dict(keys=len(common),
                   registered=len(structures), fraction=len(common) / len(structures),
                   by_stratum={s: {'keys': len(common.intersection(keys)), 'registered': len(keys)}
                               for s, keys in groups.items()}),
                   by_length={}, by_stratum={}, pair_statistics=paired_statistics(info.values()),
                   full_crop_statistics=full_crop_statistics(reports, common))
    for n in LENGTHS:
        matching = [x for x in reports.values() if x['attempt']['length'] == n and 'metrics' in x]
        summary['by_length'][n] = dict(coverage([e for e in plan if e['length'] == n], reports),
            frames_with_measured_clashes=len(matching),
            frames_with_clashes=sum(x['metrics']['clash_pairs'] > 0 for x in matching),
            clash_pairs=sum(x['metrics']['clash_pairs'] for x in matching),
            invalid_bond_lengths=sum(x['metrics']['invalid_bond_lengths'] for x in matching),
            keys_with_minimum_usable_starts=sum(e['usable_by_length'][n] >= MIN_SUPPORTED for e in info.values()))
    for s, stratum_keys in groups.items():
        keys = set(stratum_keys)
        summary['by_stratum'][s] = {n: coverage([e for e in plan if e['key'] in keys and e['length'] == n], reports)
                                    for n in LENGTHS}
    return summary, info


def resume_inventory(out, plan):
    expected = {attempt_name(x): x for x in plan}
    admissions = {p.stem: p for p in (out / 'admissions').glob('*.json')}
    records = {p.stem for p in (out / 'records').glob('*.json')}
    archives = {p.stem for p in (out / 'archives').glob('*.npz')}
    require((records | archives) <= admissions.keys() <= expected.keys(), 'unexpected or unadmitted slot in output')
    reports = {}
    for name, path in sorted(admissions.items()):
        entry = expected[name]
        require(read_json(path)['attempt'] == entry, f'admission identity mismatch: {path}')
        reports[name] = consume_result(out, entry, 'INTERRUPTED_UNRECONCILED')
    return deque(x for name, x in expected.items() if name not in admissions), reports


def stop_process(process):
    if process.is_alive():
        process.terminate()
        process.join(1)
    if process.is_alive():
        process.kill()
        process.join(2)
    require(not process.is_alive(), f'cannot stop worker {process.pid}')


def reap(out, entry, process, status, run_id):
    process.join()
    exit_code = process.exitcode
    write_json(out / 'exits' / f'{attempt_name(entry)}.json',
               dict(attempt=entry, pid=process.pid, observed_worker_exit=exit_code,
                    reason=status, run_id=run_id, observed_epoch=time.time()))
    process.close()
    return consume_result(out, entry, 'WORKER_EXIT' if status == 'EXIT_OBSERVED' else status, exit_code)


def sample_host_resources(out):
    meminfo = Path('/proc/meminfo').read_text().splitlines()
    available = int(next(line for line in meminfo if line.startswith('MemAvailable:')).split()[1]) * 1024
    pressure = Path('/proc/pressure/io').read_text().splitlines()
    full = next(line for line in pressure if line.startswith('full '))
    avg10 = float(next(token for token in full.split() if token.startswith('avg10=')).split('=')[1])
    return dict(observed_epoch=time.time(), memory_free_bytes=available, disk_free_bytes=shutil.disk_usage(out).free,
                cpu_load1=os.getloadavg()[0], cpu_affinity=len(os.sched_getaffinity(0)), io_full_avg10_pct=avg10)


def host_blockers(sample):
    checks = {
        'memory': sample['memory_free_bytes'] > HOST_ADMISSION['memory_free_min_bytes'],
        'disk': sample['disk_free_bytes'] > HOST_ADMISSION['disk_free_min_bytes'],
        'cpu': sample['cpu_load1'] < sample['cpu_affinity'] * HOST_ADMISSION['cpu_load_fraction_max'],
        'io': sample['io_full_avg10_pct'] < HOST_ADMISSION['io_full_avg10_pct_max'],
    }
    return [resource for resource, ready in checks.items() if not ready]


def dispatch(out, registration, workers, stop_signal):
    plan = registration['attempts']
    deadline = registration['deadline_epoch']
    pending, reports = resume_inventory(out, plan)
    run_id = f'{time.time_ns()}-{os.getpid()}'
    write_json(out / 'runs' / f'{run_id}.json', dict(pid=os.getpid(), process_group=os.getpgrp(),
               workers=workers, started_epoch=time.time(), pending=len(pending), inherited=len(reports)))
    active = {}
    reasons = {'FATAL', 'WORKER_EXIT', 'LAUNCH_FAILED'}
    state = 'FATAL_RECORDED' if any(r['status'] in reasons for r in reports.values()) else None
    last_progress = 0.0
    high_water = 0
    sample_after = 0.0
    host = None
    blocked_by = []
    context = mp.get_context('fork')

    def progress():
        write_json(out / 'progress.json', dict(run_id=run_id, state=state or 'RUNNING',
                   registered=len(plan), settled=len(reports), awaiting_admission=len(pending),
                   active=[dict(attempt=e, pid=p.pid) for e, p, _ in active.values()],
                   statuses=dict(Counter(r['status'] for r in reports.values())),
                   host_admission=dict(sample=host, blocked_by=blocked_by),
                   peak_active=high_water, observed_epoch=time.time()), replace=True)

    try:
        while state is None and (pending or active):
            if stop_signal:
                state = 'INTERRUPTED'
                break
            if deadline is not None and time.time() >= deadline:
                state = 'DEADLINE'
                break
            for name, (entry, process, started) in list(active.items()):
                if process.exitcode is not None:
                    exit_status = process.exitcode
                    del active[name]
                    reports[name] = reap(out, entry, process, 'EXIT_OBSERVED' if exit_status == 0 else 'WORKER_EXIT', run_id)
                    if exit_status != 0 or reports[name]['status'] in reasons:
                        state = 'WORKER_FAILURE'
                        break
                elif time.monotonic() - started >= ATTEMPT_TIMEOUT_SECONDS:
                    stop_process(process)
                    del active[name]
                    reports[name] = reap(out, entry, process, 'TIMEOUT', run_id)
                    if reports[name]['status'] in reasons:
                        state = 'WORKER_FAILURE'
                        break
            if pending and state is None and not stop_signal and time.monotonic() >= sample_after:
                host = sample_host_resources(out)
                blocked_by = host_blockers(host)
                sample_after = time.monotonic() + HOST_ADMISSION['sample_period_seconds']
            while (pending and len(active) < workers and state is None and not stop_signal and
                   not blocked_by and time.monotonic() < sample_after):
                if deadline is not None and time.time() >= deadline:
                    break
                entry = pending.popleft()
                name = attempt_name(entry)
                write_json(out / 'admissions' / f'{name}.json', dict(attempt=entry, run_id=run_id,
                           admitted_epoch=time.time(), host_sample=host))
                process = context.Process(target=run_attempt, name=f'P4-{name[:12]}-{entry["length"]}-{entry["start"]}',
                                          args=(out, entry))
                started = time.monotonic()
                try:
                    process.start()
                except Exception:
                    reports[name] = consume_result(out, entry, 'LAUNCH_FAILED')
                    raise
                active[name] = (entry, process, started)
            high_water = max(high_water, len(active))
            if time.monotonic() - last_progress >= 5:
                progress()
                last_progress = time.monotonic()
            if state is None and (pending or active):
                time.sleep(0.15 if active else 0.5)
        if state is None:
            state = 'COMPLETE_WITH_INTERRUPTED_ATTEMPTS' if any(
                r['status'].startswith('INTERRUPTED') for r in reports.values()) else 'COMPLETE'
    finally:
        for _, process, _ in active.values():
            if process.is_alive():
                process.terminate()
        for name, (entry, process, _) in list(active.items()):
            stop_process(process)
            reports[name] = reap(out, entry, process, state or 'CONTROLLER_ERROR', run_id)
            del active[name]
        if state is None:
            state = 'CONTROLLER_ERROR'
        progress()
        summary, paired = summaries(out, registration, reports)
        summary.update(state=state, run_id=run_id, manifest_sha256=sha_file(out / 'manifest.json'),
                       peak_active=high_water, observed_epoch=time.time())
        write_json(out / 'runs' / f'{run_id}.comparisons.json', paired)
        write_json(out / 'comparisons.json', paired, replace=True)
        write_json(out / 'runs' / f'{run_id}.summary.json', summary)
        write_json(out / 'summary.json', summary, replace=True)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=MAX_WORKERS)
    parser.add_argument('--deadline-epoch', type=float)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.workers <= MAX_WORKERS:
        parser.error(f'--workers must be in [1, {MAX_WORKERS}]')
    if args.deadline_epoch is not None and not np.isfinite(args.deadline_epoch):
        parser.error('--deadline-epoch must be finite')
    out = args.out.resolve()
    data = (ROOT / 'data').resolve()
    if out == data or data in out.parents:
        parser.error('the data directory is read-only')
    out.mkdir(parents=True, exist_ok=True)
    lock = os.open(out / '.geometry.lock', os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(lock, 'r+b') as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = out / 'manifest.json'
        saved = read_json(path) if path.exists() else None
        deadline = saved['deadline_epoch'] if saved is not None and args.deadline_epoch is None else args.deadline_epoch
        registration = manifest(deadline)
        if saved is None:
            require(not any(p.name != '.geometry.lock' for p in out.iterdir()), 'choose a dedicated empty P4 output directory')
            write_json(path, registration)
        else:
            require(saved == registration, 'P4 protocol, deadline, source or code changed since registration')
        for name in ('admissions', 'archives', 'records', 'exits', 'runs'):
            directory = out / name
            require(not directory.is_symlink(), f'output directory must not be a symlink: {directory}')
            directory.mkdir(exist_ok=True)
        if args.prepare_only:
            print(f'P4 registered {len(registration["structures"])} structures and {len(registration["attempts"])} attempts', flush=True)
            return 0
        stopped = []

        def on_stop(signum, _frame):
            if not stopped:
                stopped.append(signum)

        signal.signal(signal.SIGINT, on_stop)
        signal.signal(signal.SIGTERM, on_stop)
        torch.set_num_threads(1)
        with threadpool_limits(limits=1):
            state = dispatch(out, registration, args.workers, stopped)
        print(f'P4 ended with {state}. Summary at {out / "summary.json"}', flush=True)
        if stopped:
            return 128 + stopped[0]
        return 0 if state.startswith('COMPLETE') else 1


if __name__ == '__main__':
    raise SystemExit(main())
