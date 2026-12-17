"""Measure mapped heavy-atom geometry from the production open Trimer."""

from contextlib import contextmanager
from itertools import combinations
import os
import resource
import threading
import time
from unittest.mock import patch

import numpy as np
from rdkit import Chem

from scripts.periodic_opt_features import _measure
from src.dataset import trimer_mcl
from src.dataset.canonical_periodic import build_canonical_periodic_topology
from src.dataset.graph_data import build_periodic_multimer_mol


P = trimer_mcl.TRIMER_BUILD_SPEC['parameters']
STARTS = (0, 1, 2)
CANDIDATE_SEED = trimer_mcl._candidate_seed


def rss_kib():
    with open('/proc/self/statm') as stream:
        return int(stream.read().split()[1]) * os.sysconf('SC_PAGE_SIZE') // 1024


@contextmanager
def measure_cost(record):
    rss = rss_kib()
    record.update(pid=os.getpid(), rss_start_kib=rss, rss_sampled_peak_kib=rss)
    ended = threading.Event()

    def sample():
        while not ended.wait(0.05):
            record['rss_sampled_peak_kib'] = max(record['rss_sampled_peak_kib'], rss_kib())

    monitor = threading.Thread(target=sample, daemon=True)
    clock, cpu = time.monotonic(), time.process_time()
    monitor.start()
    try:
        yield
    finally:
        ended.set()
        monitor.join()
        rss = rss_kib()
        record.update(seconds=time.monotonic() - clock, cpu_seconds=time.process_time() - cpu,
                      rss_end_kib=rss, rss_sampled_peak_kib=max(rss, record['rss_sampled_peak_kib']),
                      process_high_water_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def mapped_trimer(identity):
    top = build_canonical_periodic_topology(identity)
    if top.normalized_canonical_smiles != identity:
        raise ValueError('canonical P-SMILES identity mismatch')
    mol, meta = build_periodic_multimer_mol(
        identity, 3, close_periodic=False,
        terminal_capping=P['seed_policy']['geometry_seed_spec']['terminal_capping'])
    mapping = top.canonical_to_trimer_base_atom_id.numpy().astype(np.int64)
    base_count = meta['base_atom_count']
    if sorted(mapping.tolist()) != list(range(base_count)):
        raise ValueError('canonical 2D to Trimer base mapping is not a permutation')
    inverse = np.argsort(mapping)
    indices = np.asarray(meta['unit_atoms']).flatten()
    base = np.tile(np.arange(base_count), 3)
    canonical = np.tile(inverse, 3)
    offsets = np.repeat(np.arange(-1, 2), base_count)
    atomic = np.array([mol.GetAtomWithIdx(int(i)).GetAtomicNum() for i in indices])
    isotope = np.array([mol.GetAtomWithIdx(int(i)).GetIsotope() for i in indices])
    if not np.array_equal(top.atomic_numbers.numpy()[canonical], atomic):
        raise ValueError('2D/3D element identity mismatch')
    xyz_to_heavy = {int(i): compact for compact, i in enumerate(indices[atomic > 1])}
    pos_index = indices[atomic > 1]
    base, canonical, offsets, isotope, atomic = [
        a[atomic > 1] for a in (base, canonical, offsets, isotope, atomic)
    ]
    bonds = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if i in xyz_to_heavy and j in xyz_to_heavy:
            a, b = sorted((xyz_to_heavy[i], xyz_to_heavy[j]))
            bonds.append((a, b, trimer_mcl._bond_code(bond)))
    bonds = np.asarray(sorted(bonds), dtype=np.int64)
    neighbors = [set() for _ in pos_index]
    for a, b, _ in bonds:
        neighbors[a].add(int(b))
        neighbors[b].add(int(a))
    one_hop = {
        (a, b, shift) for (a, b), shift, hops in zip(
            top.lga_edge_index.T.tolist(), top.lga_source_image_shift.tolist(), top.lga_spd.tolist()
        ) if hops == 1 and int(top.z[a]) > 1 and int(top.z[b]) > 1
    }
    incident = {
        (int(canonical[a]), int(canonical[b]), int(offsets[a]))
        for b in np.flatnonzero(offsets == 0) for a in neighbors[b]
    }
    if incident != one_hop:
        raise ValueError('central heavy adjacency differs from lifted 2D topology')
    seam = {(int(a), int(b)) for a, b, _ in bonds if offsets[a] != offsets[b]}
    if seam != {tuple(sorted((xyz_to_heavy[a], xyz_to_heavy[b]))) for a, b in meta['inter_unit_edges']}:
        raise ValueError('mapped polymer seam mismatch')
    angle = [(a, b, c) for b in np.flatnonzero(offsets == 0)
             for a, c in combinations(sorted(neighbors[b]), 2)]
    torsion = set()
    for b, c, _ in bonds:
        for a in neighbors[b] - {c}:
            for d in neighbors[c] - {a, b}:
                path = (a, int(b), int(c), d)
                shift = offsets[list(path)]
                if (shift == 0).any() and shift.min() != shift.max():
                    torsion.add(min(path, path[::-1]))
    payload = dict(
        trimer_atom_index=pos_index, base_atom_id=base, canonical_atom_id=canonical, ru_offset=offsets,
        atomic_number=atomic, isotope=isotope, physical_bonds=bonds,
        incident_bond_sites=bonds[(offsets[bonds[:, :2]] == 0).any(axis=1), :2],
        central_angle_sites=np.asarray(angle, dtype=np.int64).reshape(-1, 3),
        cross_seam_torsion_sites=np.asarray(sorted(torsion), dtype=np.int64).reshape(-1, 4),
    )
    return mol, meta, top, payload


def one_start(identity, key, slot, top, mapped):
    full_seeds = [
        [CANDIDATE_SEED(identity, slot * P['max_rounds'] + r, k)
         for k in range(P['num_candidates_per_round'])]
        for r in range(P['max_rounds'])
    ]
    record = dict(start=slot, candidate_seeds=full_seeds)
    data = top.clone()
    xyz = None
    with measure_cost(record):
        def independent_seed(smiles, round_id, candidate_id):
            if smiles != identity:
                raise ValueError('candidate seed identity mismatch')
            return full_seeds[round_id][candidate_id]

        # Each worker makes one synchronous call at a time. The scoped
        # replacement changes only the candidate seed for starts one and two.
        try:
            if slot == 0:
                trimer_mcl.attach_finite_trimer_mcl(data, identity, sample_key=key)
            else:
                with patch.object(trimer_mcl, '_candidate_seed', independent_seed):
                    trimer_mcl.attach_finite_trimer_mcl(data, identity, sample_key=key)
        except trimer_mcl.TrimerGeometryRejection as exc:
            record.update(outcome=exc.code, ledger=exc.ledger_entry(key, identity),
                          diagnostics=exc.diagnostics)
        else:
            idx = mapped['trimer_atom_index']
            for field, graph_field in (
                ('atomic_number', 'trimer_atomic_numbers'), ('isotope', 'trimer_isotope'),
                ('base_atom_id', 'trimer_base_ru_atom_id'), ('ru_offset', 'trimer_ru_offset'),
            ):
                if not np.array_equal(mapped[field], getattr(data, graph_field).numpy()[idx]):
                    raise ValueError(f'generator geometry mapping mismatch for {field}')
            for canonical, i in zip(mapped['canonical_atom_id'][mapped['ru_offset'] == 0],
                                    idx[mapped['ru_offset'] == 0]):
                if int(data.mips_to_trimer_central_index[canonical]) != i:
                    raise ValueError('central position mapping mismatch')
            xyz = data.trimer_pos.numpy().copy()
            if xyz.shape != (len(data.trimer_atomic_numbers), 3) or not np.isfinite(xyz).all():
                raise FloatingPointError('nonfinite or malformed emitted Trimer coordinates')
            record.update(outcome='valid', diagnostics=data.generation_diagnostics,
                          selected_seed=int(data.trimer_conformer_seed),
                          selected_round=int(data.trimer_conformer_round_id),
                          selected_candidate=int(data.trimer_conformer_candidate_id),
                          mmff_converged=bool(data.selected_converged))
            if record['selected_seed'] != full_seeds[record['selected_round']][record['selected_candidate']]:
                raise ValueError('selected start was not registered')
        diagnostics = record.get('diagnostics') or {}
        for round_record in diagnostics.get('rounds', []):
            for cand in round_record['candidates']:
                if 'NONFINITE' in cand['rejection']:
                    raise FloatingPointError(f'nonfinite candidate for {identity}, start {slot}')
    return record, xyz


def displacements(x, y):
    a, b = x - x.mean(axis=0), y - y.mean(axis=0)
    left, _, right = np.linalg.svd(a.T @ b)
    direction = np.eye(3)
    direction[-1, -1] = np.linalg.det(left @ right)
    aligned = a @ (left @ direction @ right)
    return np.linalg.norm(aligned - b, axis=-1)


def summary_stats(values):
    arr = np.asarray(values)
    if len(arr) == 0:
        return None
    return dict(n=len(arr), mean=float(np.mean(arr)), median=float(np.median(arr)),
                q10=float(np.quantile(arr, 0.1)), q90=float(np.quantile(arr, 0.9)),
                maximum=float(np.max(arr)))


def compare_pair(left, right, mapping):
    xyz = np.stack((left, right)).astype(np.float64)
    aligned = displacements(xyz[0], xyz[1])
    central = mapping['ru_offset'] == 0
    results = dict(
        mapped_window_rmsd_angstrom=float(np.sqrt(np.mean(aligned**2))),
        central_after_window_alignment_rmsd_angstrom=float(np.sqrt(np.mean(aligned[central]**2))),
        central_displacements_angstrom=aligned[central].tolist(),
    )
    pair_values = {'aligned_displacement_angstrom': aligned}
    for field, name in (
        ('incident_bond_sites', 'bond_angstrom'), ('central_angle_sites', 'angle_degrees'),
        ('cross_seam_torsion_sites', 'torsion_circular_degrees'),
    ):
        sites = mapping[field]
        measured, valid = _measure(xyz, sites)
        if sites.shape[1] == 2:
            delta = np.abs(measured[0][1] - measured[0][0])
        elif sites.shape[1] == 3:
            angles = np.degrees(np.arccos(measured[0]))
            delta = np.abs(angles[1] - angles[0])
        else:
            angles = np.arctan2(measured[1], measured[0])
            delta = np.degrees(np.abs(np.angle(np.exp(1j * (angles[1] - angles[0])))))
        results[name] = dict(sites=len(valid), valid_sites=int(valid.sum()),
                             absolute_difference=summary_stats(delta[valid]))
        pair_values[f'{name}_absolute_difference'] = np.where(valid, delta, 0.)
        pair_values[f'{name}_valid'] = valid
    return results, pair_values


def measure_structure(entry):
    identity, key = entry['smiles'], entry['key']
    mol, meta, top, mapped = mapped_trimer(identity)
    result = dict(entry, terminal_caps=meta['terminal_cap_hydrogens'],
                  source_atom_count=mol.GetNumAtoms(), starts=[], comparisons=[])
    points, full_points = {}, {}
    for slot in STARTS:
        outcome, full = one_start(identity, key, slot, top, mapped)
        result['starts'].append(outcome)
        if full is not None:
            full_points[slot] = full
            points[slot] = full[mapped['trimer_atom_index']]
    arrays = dict(mapped, starts=np.array(list(points), dtype=np.int64))
    for slot, xyz in points.items():
        arrays[f'heavy_xyz_{slot}'] = xyz
        arrays[f'full_xyz_{slot}'] = full_points[slot]
    for a, b in combinations(points, 2):
        stats, values = compare_pair(points[a], points[b], mapped)
        result['comparisons'].append(dict(starts=[a, b], **stats))
        arrays.update({f'pair_{a}_{b}_{field}': value for field, value in values.items()})
    result['sites'] = {name: len(mapped[name]) for name in
                       ('incident_bond_sites', 'central_angle_sites', 'cross_seam_torsion_sites')}
    return result, arrays
