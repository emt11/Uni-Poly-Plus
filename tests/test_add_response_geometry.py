"""Topology, paired metrics, and accounting without generating conformers."""

from hashlib import sha256

import numpy as np
import pytest
from rdkit import Chem

from scripts import add_response_geometry as pilot
from src.dataset.canonical_periodic import build_canonical_periodic_topology


def row(smiles, **extra):
    normalized = Chem.MolToSmiles(Chem.MolFromSmiles(smiles), canonical=True)
    return dict(smiles=normalized, key=sha256(normalized.encode()).hexdigest(), **extra)


def synthetic_chain(smiles, length):
    identity = row(smiles)['smiles']
    canonical = build_canonical_periodic_topology(identity, max_hops=1)
    _, with_h, topology = pilot.mapped_chain(identity, length, canonical)
    i = np.arange(len(topology['atomic_number']), dtype=float)
    xyz = np.column_stack((1.1 * i, np.sin(i), np.cos(i)))
    return with_h, dict(topology, coordinates_angstrom=xyz, **pilot.crop_payload(xyz, topology))


def test_cohort_ignores_property_membership_and_freezes_unique_starts():
    structures = [row(s, available=False, label=float(i)) for i, s in enumerate(
        ('*C*', '*CC*', '*CCC*', '*CO*', '*c1ccccc1*', '*CCCCCCCCCCC*'))]
    first, population = pilot.select_structures({'a': structures, 'b': [structures[0]]}, size=5)
    shuffled = [dict(item, available=True, label=17.0) for item in reversed(structures[1:])]
    second, same_population = pilot.select_structures({'c': [structures[0]], 'd': shuffled}, size=5)
    assert first == second and population == same_population
    assert len({item['key'] for item in first}) == 5
    assert sum(population.values()) == 6
    assert all('label' not in item and 'available' not in item for item in first)
    manifest = pilot.manifest(None)
    assert len(manifest['structures']) == 128
    assert len(manifest['attempts']) == len({e['seed'] for e in manifest['attempts']}) == 1536


@pytest.mark.parametrize('length', (3, 5, 7))
def test_canonical_atom_and_real_h_mapping(length):
    mol, archive = synthetic_chain('*C([2H])C*', length)
    source = archive['canonical_atom_id'] >= 0
    assert source.sum() == length * 3
    assert len(archive['seam_bonds']) == length - 1
    assert len({tuple(pair) for pair in zip(archive['ru_offset'][source], archive['canonical_atom_id'][source])}) == length * 3
    isotope = archive['isotope'] == 2
    assert isotope.sum() == length and source[isotope].all()
    assert (archive['atomic_number'][~source] == 1).all()
    h = archive['hydrogen_parent'] >= 0
    np.testing.assert_array_equal(archive['ru_offset'][h], archive['ru_offset'][archive['hydrogen_parent'][h]])
    atoms = archive['crop_full_atom_index']
    np.testing.assert_array_equal(archive['crop_coordinates_angstrom'], archive['coordinates_angstrom'][atoms])
    assert set(archive['ru_offset'][atoms]) == {-1, 0, 1}
    bonds = archive['crop_physical_bonds']
    assert set(map(tuple, np.column_stack((atoms[bonds[:, :2]], bonds[:, 2])))) <= set(map(tuple, archive['physical_bonds']))
    assert not mol.GetNumConformers()


def test_same_frame_full_and_crop_contact_opportunities():
    mol, archive = synthetic_chain('*C*', 7)
    xyz = np.empty_like(archive['coordinates_angstrom'])
    heavy = archive['atomic_number'] > 1
    xyz[heavy] = np.array([[0, 0, 0], [1.5, 0, 0], [3, 0, 0], [4.5, 0, 0], [4.5, 1.5, 0],
                           [3, 1.5, 0], [1.5, 1.5, 0]])
    xyz[~heavy] = xyz[archive['hydrogen_parent'][~heavy]] + [0, 0, 1]
    metrics = pilot.frame_metrics(xyz, mol, archive)
    assert metrics['full']['contacts']['opportunities'] == 6
    assert metrics['full']['contacts']['contacts'] == 5
    assert metrics['crop']['contacts']['opportunities'] == 0
    assert metrics['full']['center_contacts']['opportunities'] == 0
    assert metrics['clash_pairs'] >= 1
    assert metrics['invalid_bond_lengths'] == 0
    assert list(metrics['crop']['direction']) == ['1']
    assert list(metrics['full']['direction']) == ['1', '2', '3', '4', '5']


def test_mapped_pair_and_proper_rotation():
    _, archive = synthetic_chain('*CC*', 5)
    xyz = archive['coordinates_angstrom']
    rigid = xyz[:, [1, 2, 0]] + [2, -1, 3]
    other = dict(archive, coordinates_angstrom=rigid, **pilot.crop_payload(rigid, archive))
    a, b = pilot.local_geometry(archive), pilot.local_geometry(other)
    pair = pilot.compare_frames(a, b)
    assert pair['window_rmsd_angstrom'] < 1e-12
    assert pair['central_rmsd_angstrom'] < 1e-12
    assert pair['seam_torsion_sites'] == 2
    assert pair['seam_torsion_absolute_difference_degrees']['maximum'] < 1e-10
    bent = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3]], dtype=float)
    assert pilot.kabsch_errors(bent, bent * [-1, 1, 1]).mean() > 0.1


def test_etkdg_failed_is_a_single_attempt_without_fallback(monkeypatch):
    requested = []

    def fail(mol, params):
        requested.append((mol.GetNumAtoms(), params.randomSeed, params.numThreads,
                          params.maxIterations, params.timeout, params.useRandomCoords))
        return -1

    monkeypatch.setattr(pilot.AllChem, 'EmbedMolecule', fail)
    monkeypatch.setattr(pilot.AllChem, 'MMFFGetMoleculeForceField', lambda *a, **k: pytest.fail('unexpected MMFF call'))
    entry = pilot.attempts([row('*CC*')])[-1]
    result = {}
    assert pilot.create_conformer(entry, result) is None
    assert requested == [(44, entry['seed'], 1, pilot.EMBED_ITERATIONS, pilot.EMBED_TIMEOUT_SECONDS, False)]
    assert result['embed_called'] is True and result['embedded'] is False
    assert result['status'] == 'ETKDG_FAILED'


def test_admitted_slot_is_consumed_even_without_a_receipt(tmp_path):
    for name in ('admissions', 'archives', 'records'):
        (tmp_path / name).mkdir()
    plan = pilot.attempts([row('*CC*')])[:3]
    one, two, three = plan
    for e in (one, two):
        pilot.write_json(tmp_path / 'admissions' / f'{pilot.attempt_name(e)}.json', {'attempt': e})
    pilot.archive_path(tmp_path, one).write_bytes(b'already published before interruption')
    pilot.write_json(pilot.record_path(tmp_path, two), dict(attempt=two, status='ETKDG_FAILED', usable=False))
    queue, records = pilot.resume_inventory(tmp_path, plan)
    assert list(queue) == [three]
    interrupted = records[pilot.attempt_name(one)]
    assert interrupted['status'] == 'INTERRUPTED_UNRECONCILED'
    assert interrupted['embedded'] is None and not interrupted['usable']
    assert interrupted['uncommitted_archive_sha256'] == pilot.sha_file(pilot.archive_path(tmp_path, one))
    assert records[pilot.attempt_name(two)]['status'] == 'ETKDG_FAILED'
    coverage = pilot.coverage(plan, records)
    assert coverage['admitted'] == 2 and coverage['embedded']['unknown'] == 1
    _, replay = pilot.resume_inventory(tmp_path, plan)
    assert replay == records


@pytest.mark.parametrize(('resource', 'field', 'boundary'), [
    ('memory', 'memory_free_bytes', 60 * 2**30),
    ('disk', 'disk_free_bytes', 128 * 2**30),
    ('cpu', 'cpu_load1', 50 * 0.82),
    ('io', 'io_full_avg10_pct', 2.0),
])
def test_host_gate_pauses_admission_at_resource_boundary(resource, field, boundary):
    ready = dict(memory_free_bytes=61 * 2**30, disk_free_bytes=129 * 2**30,
                 cpu_affinity=50, cpu_load1=40.0, io_full_avg10_pct=1.9)
    assert pilot.host_blockers(ready) == []
    assert pilot.host_blockers(dict(ready, **{field: boundary})) == [resource]
