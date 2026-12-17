"""Register a P6 long-chain campaign and materialize paired label-free features."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import shutil
import signal
import time
from zlib import crc32

import fcntl
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.special import expit
from threadpoolctl import threadpool_limits
import torch

from scripts import add_response_geometry as pilot
from scripts.periodic_opt_features import _measure
from src.dataset.canonical_periodic import build_canonical_periodic_topology


SCHEMA = 'add_response_long_p6_v1'
KEY_COUNT = 3654
PILOT_MIN_SUPPORT = 0.90
ARMS = ('T3S', 'T3M', 'T5C', 'T5F', 'T7C', 'T7F', 'T5J', 'T5X')
RADIAL_BINS = 48
RADIAL_CENTERS = np.array([1.4, 2.4, 3.4, 4.5, 6.0, 8.0, 11.0, 16.0])
RADIAL_WIDTHS = np.array([0.20, 0.28, 0.38, 0.50, 0.75, 1.0, 1.5, 2.5])
HOP_EDGES = (1, 2, 3, 4, 6, 9, 12)
RADIAL_DIM = RADIAL_BINS * len(RADIAL_CENTERS)
JOINT_BINS = 64
FEATURE_DIM = RADIAL_DIM + 2 * JOINT_BINS
CONTACT_WIDTH_ANGSTROM = 0.5
SUPPORT_MIN = pilot.MIN_SUPPORTED
SLOT_COUNT = KEY_COUNT * len(pilot.LENGTHS) * len(pilot.STARTS)
TOPOLOGY_FIELDS = ('atomic_number', 'isotope', 'formal_charge', 'canonical_atom_id', 'ru_offset',
                   'physical_bonds', 'crop_full_atom_index', 'crop_physical_bonds')


def require(condition, message):
    if not condition:
        raise pilot.GeometryInvariantError(message)


@contextmanager
def geometry_lock(path, write=False):
    flags = (os.O_RDWR | os.O_CREAT) if write else os.O_RDONLY
    fd = os.open(path / '.geometry.lock', flags | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'r+b' if write else 'rb') as handle:
        mode = fcntl.LOCK_EX if write else fcntl.LOCK_SH
        fcntl.flock(handle, mode | fcntl.LOCK_NB)
        yield


def check_pilot_gate(summary, reference_sha, expected_slots=128 * 3 * 4):
    require(summary['manifest_sha256'] == reference_sha, 'P4 summary manifest SHA256 mismatch')
    coverage = summary['coverage']
    require(summary['state'] in ('COMPLETE', 'COMPLETE_WITH_INTERRUPTED_ATTEMPTS') and
            coverage['registered'] == expected_slots and coverage['admitted'] == expected_slots and
            sum(coverage['status'].values()) == expected_slots,
            'P4 must have a settled receipt for every registered slot')
    support = summary['common_support']
    require(support['registered'] == expected_slots // 12 and 0 <= support['keys'] <= support['registered'] and
            support['fraction'] == support['keys'] / support['registered'], 'P4 coverage denominator mismatch')
    require(support['fraction'] >= PILOT_MIN_SUPPORT,
            f'P4 common support {support["keys"]}/{support["registered"]} is below the registered 90% threshold')


def source_manifest(p4_dir):
    reference_path = p4_dir / 'manifest.json'
    report_path = p4_dir / 'summary.json'
    reference_sha = pilot.sha_file(reference_path)
    summary = pilot.read_json(report_path)
    check_pilot_gate(summary, reference_sha)
    reference = pilot.read_json(reference_path)
    require(reference == pilot.manifest(reference['deadline_epoch']), 'current P4 method or inputs differ from the frozen pilot')
    return reference, {'path': str(p4_dir), 'manifest_sha256': reference_sha,
                       'summary_sha256': pilot.sha_file(report_path), 'common_support': summary['common_support']}


def make_manifest(p4_dir, deadline):
    reference, provenance = source_manifest(p4_dir)
    structures, population = pilot.select_structures(pilot.read_json(pilot.ROWS), size=KEY_COUNT)
    require(sum(population.values()) == KEY_COUNT and
            reference['source_sha256'] == pilot.sha_file(pilot.ROWS), 'registered complete structure cohort differs')
    plan = pilot.attempts(structures)
    require(len(plan) == len({pilot.attempt_name(x) for x in plan}) == SLOT_COUNT, 'P6 candidate inventory mismatch')
    require(all(len({entry['seed'] for entry in plan[i:i + 12]}) == 12
                for i in range(0, SLOT_COUNT, 12)), 'duplicate seed within a structure')
    inherited_ids = {pilot.attempt_name(entry) for entry in reference['attempts']}
    require([x for x in plan if pilot.attempt_name(x) in inherited_ids] == reference['attempts'],
            'P4 reuse changed a slot identity or seed')
    worst_seconds = ((len(plan) - len(inherited_ids) + pilot.MAX_WORKERS - 1) // pilot.MAX_WORKERS
                     * pilot.ATTEMPT_TIMEOUT_SECONDS)
    config = dict(reference)
    config.update(schema=SCHEMA, structures=structures, attempts=plan, attempt_budget=SLOT_COUNT,
                  deadline_epoch=deadline, population_by_stratum=population,
                  pilot=dict(provenance, registered_slots=len(inherited_ids),
                             reused_slots=sorted(inherited_ids)),
                  maximum_new_slots=SLOT_COUNT - len(inherited_ids),
                  new_slot_hard_time_bound_at_max_workers_seconds=worst_seconds,
                  code_sha256=dict(reference['code_sha256'], **{
                      'scripts/add_response_long.py': pilot.sha_file(Path(__file__))}),
                  feature_spec=dict(arms=list(ARMS), width=FEATURE_DIM, radial_dim=RADIAL_DIM,
                      radial_centers_angstrom=RADIAL_CENTERS.tolist(), radial_widths_angstrom=RADIAL_WIDTHS.tolist(),
                      covalent_hop_edges=list(HOP_EDGES), radial_bins=RADIAL_BINS, joint_bins=JOINT_BINS,
                      joint_contact_cutoff_angstrom=pilot.CONTACT_CUTOFF,
                      joint_contact_width_angstrom=CONTACT_WIDTH_ANGSTROM,
                      joint_min_covalent_hops=4, joint_contact_repeat_separation=2,
                      joint_shift='1 + SHA256(schema/joint/key) modulo (usable 5-mer frames - 1)',
                      radial_scope='all real mapped heavy-atom pairs in the reported physical view',
                      feature_masks='shared across all arms; structurally absent joint channels are zero'))
    return config, reference['attempts']


def copy_archived_file(source, destination, expected_sha):
    require(pilot.sha_file(source) == expected_sha, f'changed input: {source}')
    if not destination.exists():
        def copy_to(handle):
            with source.open('rb') as stream:
                shutil.copyfileobj(stream, handle)
        pilot.publish(destination, copy_to)
    require(pilot.sha_file(destination) == expected_sha, f'copy differs: {destination}')


def adopt_pilot(p4_dir, out, plan, stopped, deadline=None):
    """Copy settled slots before dispatch, including unusable consumed starts."""
    for entry in plan:
        if stopped or (deadline is not None and time.time() >= deadline):
            return False
        name = pilot.attempt_name(entry)
        source_record = pilot.record_path(p4_dir, entry)
        reference_report = pilot.read_json(source_record)
        reference_admission = pilot.read_json(p4_dir / 'admissions' / f'{name}.json')
        require(reference_report['attempt'] == reference_admission['attempt'] == entry,
                f'P4 slot receipt mismatch: {name}')
        record_sha = pilot.sha_file(source_record)
        admission = dict(reference_admission, inherited_from=str(p4_dir), inherited_record_sha256=record_sha)
        target_admission = out / 'admissions' / f'{name}.json'
        if not target_admission.exists():
            pilot.write_json(target_admission, admission)
        require(pilot.read_json(target_admission) == admission, f'P6 inherited admission changed: {name}')
        archive_sha = reference_report.get('archive_sha256', reference_report.get('uncommitted_archive_sha256'))
        if archive_sha is not None:
            copy_archived_file(pilot.archive_path(p4_dir, entry), pilot.archive_path(out, entry), archive_sha)
        source_exit = p4_dir / 'exits' / f'{name}.json'
        if source_exit.exists():
            copy_archived_file(source_exit, out / 'exits' / source_exit.name, pilot.sha_file(source_exit))
        copy_archived_file(source_record, pilot.record_path(out, entry), record_sha)
    return True


def heavy_coordinates(archives, length):
    first = archives[0]
    for archive in archives[1:]:
        require(all(np.array_equal(first[k], archive[k]) for k in TOPOLOGY_FIELDS),
                'physical topology differs between starts of one length')
    atom_ids = first['canonical_atom_id']
    offsets = first['ru_offset']
    indices = np.flatnonzero(first['atomic_number'] > 1)
    indices = indices[np.lexsort((atom_ids[indices], offsets[indices]))]
    atom_ids, offsets = atom_ids[indices], offsets[indices]
    half = length // 2
    require(np.array_equal(np.unique(offsets), np.arange(-half, half + 1)), 'unexpected heavy-atom RU offsets')
    center = atom_ids[offsets == 0]
    require(np.all(center >= 0) and len(center) == len(np.unique(center)) and
            all(np.array_equal(atom_ids[offsets == i], center) for i in range(-half, half + 1)),
            'canonical heavy atom identity must be bijective in every repeat')
    chemistry = np.column_stack([first[k][indices] for k in ('atomic_number', 'isotope', 'formal_charge')])
    require(all(np.array_equal(chemistry[offsets == i], chemistry[offsets == 0]) for i in range(-half, half + 1)),
            'canonical heavy atom chemistry differs across repeats')
    require(np.array_equal(np.sort(indices[np.abs(offsets) <= 1]),
                           np.intersect1d(indices, first['crop_full_atom_index'])), 'crop changed heavy-atom membership')
    remap = np.full(len(first['atomic_number']), -1, dtype=np.int32)
    remap[indices] = np.arange(len(indices))
    bonds = first['physical_bonds']
    nodes = remap[bonds[:, :2]]
    good = np.all(nodes >= 0, axis=1)
    nodes = np.sort(nodes[good], axis=1)
    bonds = np.column_stack((nodes, bonds[good, 2]))
    bonds = bonds[np.lexsort((bonds[:, 2], bonds[:, 1], bonds[:, 0]))]
    xyz = np.stack([archive['coordinates_angstrom'][indices] for archive in archives])
    require(np.isfinite(xyz).all(), 'nonfinite heavy-atom coordinates')
    return atom_ids, offsets, chemistry, bonds, xyz


def periodic_atom_environment(smiles, frame):
    atom_ids, offsets, chemistry, bonds, _ = frame
    canonical = build_canonical_periodic_topology(smiles, max_hops=1)
    canonical_z = canonical.atomic_numbers.numpy()
    require(canonical.normalized_canonical_smiles == smiles and
            np.array_equal(canonical_z[atom_ids], chemistry[:, 0]), '2D/3D canonical atom agreement failed')
    expected = {(int(a), int(b), int(shift)) for (a, b), shift, hops in zip(
        canonical.lga_edge_index.T.tolist(), canonical.lga_source_image_shift.tolist(), canonical.lga_spd.tolist())
        if hops == 1 and canonical_z[a] > 1 and canonical_z[b] > 1}
    neighbors = {int(i): [] for i in np.flatnonzero(offsets == 0)}
    observed = set()
    for a, b, bond in bonds:
        for source, target in ((a, b), (b, a)):
            if offsets[target] == 0:
                observed.add((int(atom_ids[source]), int(atom_ids[target]), int(offsets[source])))
                neighbors[target].append((abs(int(offsets[source])), int(bond), *map(int, chemistry[source])))
    require(observed == expected, 'archive physical bonds disagree with lifted 2D adjacency')
    return {int(atom_ids[i]): (tuple(map(int, chemistry[i])), tuple(sorted(values)))
            for i, values in neighbors.items()}


def graph_hops(frame):
    atom_ids, offsets, _, bonds, _ = frame
    i, j = bonds[:, :2].T
    graph = csr_matrix((np.ones(len(bonds)), (i, j)), shape=(len(atom_ids), len(atom_ids)))
    hops = shortest_path(graph, directed=False, unweighted=True)
    require(np.isfinite(hops).all() and np.all((np.abs(offsets[i] - offsets[j])) <= 1),
            'disconnected or nonlocal physical bond in archive')
    return hops


@lru_cache(maxsize=32768)
def chemistry_bucket(tokens, count):
    return crc32(repr(tokens).encode('ascii')) % count


def radial_vectors(frame, environments, hops, crop=False):
    atom_ids, offsets, _, _, xyz = frame
    i, j = np.triu_indices(len(atom_ids), 1)
    if crop:
        keep = (np.abs(offsets[i]) <= 1) & (np.abs(offsets[j]) <= 1)
        i, j = i[keep], j[keep]
    separation = offsets[j] - offsets[i]
    hop_group = np.searchsorted(HOP_EDGES, hops[i, j])
    physical_relation = np.column_stack((atom_ids[i], atom_ids[j], separation))
    _, inverse, translated_counts = np.unique(physical_relation, axis=0, return_inverse=True, return_counts=True)
    translate_weight = 1.0 / translated_counts[inverse]
    bucket = np.asarray([chemistry_bucket((tuple(sorted((environments[a], environments[b]))), int(gap), int(hop)),
                                          RADIAL_BINS)
                         for (a, b, gap), hop in zip(physical_relation, hop_group, strict=True)], dtype=np.int32)
    support = np.bincount(bucket, weights=translate_weight, minlength=RADIAL_BINS)
    denominator = np.where(support > 0, support, 1.0)
    distances = np.linalg.norm(xyz[:, i] - xyz[:, j], axis=-1)
    rbf = np.exp(-0.5 * ((distances[..., None] - RADIAL_CENTERS) / RADIAL_WIDTHS)**2)
    output = np.empty((len(xyz), RADIAL_DIM), dtype=np.float64)
    for index, frame_rbf in enumerate(rbf):
        output[index] = (np.stack([np.bincount(bucket, values * translate_weight, minlength=RADIAL_BINS)
                                   for values in frame_rbf.T], axis=1) / denominator[:, None]).ravel()
    return output


def joint_moments(key, tor, contact, bucket):
    """Fixed within-key contact derangement with unchanged torsion/contact marginals."""
    require(tor.ndim == 3 and tor.shape[-1] == 2 and tor.shape[:-1] == contact.shape and
            len(tor) >= SUPPORT_MIN and contact.shape[1] == len(bucket), 'joint moment shape mismatch')
    digest = sha256(f'{SCHEMA}/joint/{key}'.encode()).digest()
    shift = 1 + int.from_bytes(digest[:8], 'big') % (len(tor) - 1)
    donors = (np.arange(len(tor)) + shift) % len(tor)
    counts = np.maximum(1, np.bincount(bucket, minlength=JOINT_BINS))
    observed = (tor * contact[:, :, None]).mean(axis=0)
    scrambled = (tor * contact[donors, :, None]).mean(axis=0)

    def pool(values):
        bins = np.column_stack([np.bincount(bucket, weights=block, minlength=JOINT_BINS) for block in values.T])
        return (bins / counts[:, None]).ravel()

    return pool(observed), pool(scrambled), donors


def joint_vectors(key, frame, environments, hops):
    atom_ids, offsets, _, bonds, xyz = frame
    _, _, sites = pilot.local_sites(bonds, offsets)
    sites = sites[np.all(np.abs(offsets[sites]) <= 1, axis=1)]
    components, valid = _measure(xyz, sites)
    torsion_by_site = np.stack(components, axis=-1)
    site_idx, anchors, partners, bins = [], [], [], []
    for index in np.flatnonzero(valid):
        site = sites[index]
        chemistry = tuple(environments[i] for i in atom_ids[site])
        for position in np.flatnonzero(offsets[site] == 0):
            anchor = site[position]
            remote = np.flatnonzero((np.abs(offsets) == 2) & (hops[anchor] >= 4))
            for partner in remote:
                relative = int(offsets[partner])
                direction = (chemistry, int(position), relative)
                reverse = (chemistry[::-1], 3 - int(position), -relative)
                hop_bin = int(np.searchsorted(HOP_EDGES, hops[anchor, partner]))
                bucket = chemistry_bucket((min(direction, reverse), environments[atom_ids[partner]], hop_bin), JOINT_BINS)
                site_idx.append(index)
                anchors.append(anchor)
                partners.append(partner)
                bins.append(bucket)
    if not bins:
        return np.zeros(2 * JOINT_BINS), np.zeros(2 * JOINT_BINS), dict(pairs=0, donors=[])
    distance = np.linalg.norm(xyz[:, anchors] - xyz[:, partners], axis=-1)
    contact = expit((pilot.CONTACT_CUTOFF - distance) / CONTACT_WIDTH_ANGSTROM)
    joint, scrambled, donors = joint_moments(key, torsion_by_site[:, site_idx], contact, np.asarray(bins))
    return joint, scrambled, dict(pairs=len(bins), donors=donors.tolist())


def encode_key(key, smiles, archives):
    """Return all eight vectors on exactly the same key-level geometry support."""
    available_starts = np.asarray([[start in archives[length] for start in pilot.STARTS] for length in pilot.LENGTHS],
                                  dtype=bool)
    support = bool(np.all(available_starts.sum(axis=1) >= SUPPORT_MIN))
    data = {arm: np.zeros(FEATURE_DIM, dtype=np.float32) for arm in ARMS}
    info = dict(available=support, joint_available=False, usable_starts=available_starts,
                single_start=-1, joint_pairs=0, joint_contact_donor_start=np.full(len(pilot.STARTS), -1, dtype=np.int8))
    if not support:
        return data, info
    starts = {n: sorted(archives[n]) for n in pilot.LENGTHS}
    ordered = {n: [archives[n][start] for start in starts[n]] for n in pilot.LENGTHS}
    reference_signature, reference_bonds, _ = pilot.heavy_window(ordered[3][0])
    for length in (5, 7):
        signature, bonds, _ = pilot.heavy_window(ordered[length][0])
        require(np.array_equal(signature, reference_signature) and np.array_equal(bonds, reference_bonds),
                'canonical central-window identities disagree across lengths')
    frame = {n: heavy_coordinates(ordered[n], n) for n in pilot.LENGTHS}
    environments = periodic_atom_environment(smiles, frame[3])
    hops = {n: graph_hops(frame[n]) for n in pilot.LENGTHS}
    trimer = radial_vectors(frame[3], environments, hops[3], crop=True)
    data['T3S'][:RADIAL_DIM] = trimer[0]
    data['T3M'][:RADIAL_DIM] = trimer.mean(axis=0)
    info['single_start'] = starts[3][0]
    for length in (5, 7):
        data[f'T{length}C'][:RADIAL_DIM] = radial_vectors(frame[length], environments, hops[length], crop=True).mean(axis=0)
        data[f'T{length}F'][:RADIAL_DIM] = radial_vectors(frame[length], environments, hops[length]).mean(axis=0)
    joint, scrambled, sites = joint_vectors(key, frame[5], environments, hops[5])
    data['T5J'][:RADIAL_DIM] = data['T5X'][:RADIAL_DIM] = data['T5F'][:RADIAL_DIM]
    data['T5J'][RADIAL_DIM:] = joint
    data['T5X'][RADIAL_DIM:] = scrambled
    info.update(joint_available=sites['pairs'] > 0, joint_pairs=sites['pairs'])
    for start, donor in zip(starts[5], sites['donors']):
        info['joint_contact_donor_start'][start] = starts[5][donor]
    require(all(np.isfinite(values).all() for values in data.values()), 'nonfinite representation')
    return data, info


def validate_feature_arrays(arrays, registration, manifest_sha, summary_sha):
    structures = registration['structures']
    n = len(structures)
    require(arrays['source_manifest_sha256'].item() == manifest_sha and
            arrays['source_summary_sha256'].item() == summary_sha and
            arrays['keys'].tolist() == [row['key'] for row in structures], 'P6 vector provenance mismatch')
    available, joint = arrays['available'], arrays['joint_available']
    starts = arrays['usable_starts']
    require(available.shape == joint.shape == (n,) and available.dtype == joint.dtype == np.dtype(bool) and
            starts.shape == (n, 3, 4) and starts.dtype == np.dtype(bool) and
            np.array_equal((starts.sum(axis=-1) >= SUPPORT_MIN).all(axis=1), available) and
            np.array_equal(joint, arrays['joint_pairs'] > 0) and not np.any(joint & ~available), 'P6 support mismatch')
    single = arrays['single_start']
    require(single.shape == (n,) and np.all(single[~available] == -1) and
            np.array_equal(single[available], np.argmax(starts[available, 0], axis=1)), 'P6 single-start selection mismatch')
    donor = arrays['joint_contact_donor_start']
    require(donor.shape == (n, 4) and np.all(donor[~joint] == -1), 'P6 donor shape or missing mask mismatch')
    for mask, ids in zip(starts[joint, 1], donor[joint], strict=True):
        require(np.all(ids[~mask] == -1) and np.array_equal(np.sort(ids[mask]), np.flatnonzero(mask)) and
                np.all(ids[mask] != np.flatnonzero(mask)), 'P6 donor does not derange all and only own frames')
    for arm in ARMS:
        block = arrays[arm]
        require(block.shape == (n, FEATURE_DIM) and block.dtype == np.float32 and np.isfinite(block).all() and
                not np.any(block[~available]), f'P6 vector shape, values or shared mask: {arm}')
    require(np.array_equal(arrays['T5J'][:, :RADIAL_DIM], arrays['T5F'][:, :RADIAL_DIM]) and
            np.array_equal(arrays['T5X'][:, :RADIAL_DIM], arrays['T5F'][:, :RADIAL_DIM]) and
            not np.any(arrays['T5J'][~joint, RADIAL_DIM:]) and not np.any(arrays['T5X'][~joint, RADIAL_DIM:]),
            'P6 joint and scrambled controls do not preserve the common base representation')


def settled_summary(out, manifest_sha):
    path = out / 'summary.json'
    if not path.exists():
        return None
    summary = pilot.read_json(path)
    require(summary['manifest_sha256'] == manifest_sha, 'P6 scheduler summary manifest SHA256 mismatch')
    coverage = summary['coverage']
    if (summary['state'].startswith('COMPLETE') and coverage['registered'] == coverage['admitted'] == SLOT_COUNT and
            sum(coverage['status'].values()) == SLOT_COUNT):
        return summary
    return None


def materialize(out, registration, stopped):
    manifest_sha = pilot.sha_file(out / 'manifest.json')
    summary_path = out / 'summary.json'
    summary = settled_summary(out, manifest_sha)
    require(summary is not None, 'P6 generation inventory is not settled')
    summary_sha = pilot.sha_file(summary_path)
    output = out / 'vectors.npz'
    if output.exists():
        with np.load(output, allow_pickle=False) as stored:
            arrays = {k: stored[k] for k in stored.files}
    else:
        structures, plan = registration['structures'], registration['attempts']
        arrays = {arm: np.empty((len(structures), FEATURE_DIM), dtype=np.float32) for arm in ARMS}
        arrays.update(keys=np.asarray([row['key'] for row in structures]),
                      source_manifest_sha256=np.asarray(manifest_sha), source_summary_sha256=np.asarray(summary_sha),
                      available=np.zeros(len(structures), dtype=bool), joint_available=np.zeros(len(structures), dtype=bool),
                      usable_starts=np.zeros((len(structures), 3, 4), dtype=bool),
                      single_start=np.full(len(structures), -1, dtype=np.int8),
                      joint_pairs=np.zeros(len(structures), dtype=np.int32),
                      joint_contact_donor_start=np.full((len(structures), 4), -1, dtype=np.int8))
        counted = Counter()
        stride = len(pilot.LENGTHS) * len(pilot.STARTS)
        for i, row in enumerate(structures):
            if stopped or time.time() >= registration['deadline_epoch']:
                return False
            archives = {n: {} for n in pilot.LENGTHS}
            for entry in plan[i * stride:(i + 1) * stride]:
                require(entry['key'] == row['key'], 'P6 materialization slot order mismatch')
                report = pilot.read_json(pilot.record_path(out, entry))
                require(report['attempt'] == entry and report['usable'] == (report['status'] == 'VALID'),
                        'P6 materialization receipt identity mismatch')
                counted[report['status']] += 1
                if report['usable']:
                    require(report['converged'] and report['archive_sha256'], 'usable nonconverged or unaudited archive')
                    archives[entry['length']][entry['start']] = pilot.checked_archive(out, report)
            vectors, meta = encode_key(row['key'], row['smiles'], archives)
            for field, value in (vectors | meta).items():
                arrays[field][i] = value
        require(dict(counted) == summary['coverage']['status'], 'P6 archive receipts disagree with scheduler summary')
        if stopped or time.time() >= registration['deadline_epoch']:
            return False
        validate_feature_arrays(arrays, registration, manifest_sha, summary_sha)
        pilot.publish(output, lambda stream: np.savez_compressed(stream, **arrays))
    validate_feature_arrays(arrays, registration, manifest_sha, summary_sha)
    report = dict(schema=SCHEMA, keys=len(registration['structures']), common=int(arrays['available'].sum()),
                  joint=int(arrays['joint_available'].sum()), arms=list(ARMS), feature_dim=FEATURE_DIM,
                  source_manifest_sha256=manifest_sha, source_summary_sha256=summary_sha,
                  vectors_sha256=pilot.sha_file(output))
    report_path = out / 'features.json'
    if report_path.exists():
        require(pilot.read_json(report_path) == report, 'P6 feature receipt mismatch')
    else:
        pilot.write_json(report_path, report)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--pilot', type=Path, required=True, help='Completed P4 output with a passing coverage gate.')
    parser.add_argument('--workers', type=int, default=pilot.MAX_WORKERS)
    parser.add_argument('--deadline-epoch', type=float, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare-only', action='store_true', help='Register P6 without running or copying attempts.')
    mode.add_argument('--features-only', action='store_true', help='Read a settled P6 geometry ledger and write vectors.')
    args = parser.parse_args()
    if not 1 <= args.workers <= pilot.MAX_WORKERS:
        parser.error(f'--workers must be between 1 and {pilot.MAX_WORKERS}')
    if not np.isfinite(args.deadline_epoch) or time.time() >= args.deadline_epoch:
        parser.error('--deadline-epoch must be finite and in the future')
    out, p4_dir = args.out.resolve(), args.pilot.resolve()
    data = (pilot.ROOT / 'data').resolve()
    if data in (out, *out.parents) or p4_dir in (out, *out.parents) or out in p4_dir.parents:
        parser.error('P6 output must be an independent writable directory')
    if args.features_only and not (out / 'manifest.json').is_file():
        parser.error('--features-only requires an existing P6 manifest')
    stopped = []

    def on_stop(signum, _frame):
        if not stopped:
            stopped.append(signum)

    signal.signal(signal.SIGINT, on_stop)
    signal.signal(signal.SIGTERM, on_stop)
    with geometry_lock(p4_dir):
        registration, inherited = make_manifest(p4_dir, args.deadline_epoch)
        if stopped:
            return 128 + stopped[0]
        out.mkdir(parents=True, exist_ok=True)
        with geometry_lock(out, write=True):
            path = out / 'manifest.json'
            if path.exists():
                require(pilot.read_json(path) == registration, 'P6 protocol, source, pilot, environment or deadline mismatch')
            else:
                require(not any(p.name != '.geometry.lock' for p in out.iterdir()), 'choose a dedicated P6 output directory')
                pilot.write_json(path, registration)
            if args.prepare_only:
                return 0
            if not args.features_only and settled_summary(out, pilot.sha_file(path)) is None:
                for name in ('admissions', 'archives', 'records', 'exits', 'runs'):
                    directory = out / name
                    require(not directory.is_symlink(), f'P6 directory is a symlink: {directory}')
                    directory.mkdir(exist_ok=True)
                if not adopt_pilot(p4_dir, out, inherited, stopped, args.deadline_epoch):
                    return 128 + stopped[0] if stopped else 1
                torch.set_num_threads(1)
                with threadpool_limits(limits=1):
                    state = pilot.dispatch(out, registration, args.workers, stopped)
                if stopped:
                    return 128 + stopped[0]
                if not state.startswith('COMPLETE'):
                    return 1
            with threadpool_limits(limits=1):
                complete = materialize(out, registration, stopped)
            if stopped:
                return 128 + stopped[0]
            return 0 if complete else 1


if __name__ == '__main__':
    raise SystemExit(main())
