"""Readout and admission checks on synthetic arrays, with no conformer generation."""

from hashlib import sha256

import numpy as np
import pytest

from scripts import add_response_geometry as pilot
from scripts import add_response_long as p6


SMILES = '*CC*'
KEY = sha256(SMILES.encode()).hexdigest()


def synthetic_archive(length, local=0.0, remote=0.0):
    offsets = np.repeat(np.arange(length) - length // 2, 2)
    atom_ids = np.tile(np.arange(2), length)
    idx = np.arange(len(offsets) - 1)
    bonds = np.column_stack((idx, idx + 1, np.ones_like(idx)))
    t = 2 * offsets + atom_ids
    xyz = np.column_stack((1.25 * t, np.sin(0.91 * t), np.cos(0.69 * t)))
    xyz[offsets == 0, 1] += local
    xyz[np.abs(offsets) > 1, 2] += remote
    topology = dict(atomic_number=np.full(len(offsets), 6), isotope=np.zeros_like(offsets),
                    formal_charge=np.zeros_like(offsets), canonical_atom_id=atom_ids, ru_offset=offsets,
                    physical_bonds=bonds)
    return dict(topology, coordinates_angstrom=xyz, **pilot.crop_payload(xyz, topology))


def frames(remote):
    return {length: {3: synthetic_archive(length, local=0.9, remote=remote),
                     1: synthetic_archive(length, local=0.0, remote=-remote)}
            for length in pilot.LENGTHS}


def test_same_frame_crops_and_matched_joint_controls():
    ordinary, first = p6.encode_key(KEY, SMILES, frames(remote=0.0))
    perturbed, second = p6.encode_key(KEY, SMILES, frames(remote=3.0))
    assert first['available'] and first['joint_available'] and second['joint_available']
    for arm in ('T3S', 'T3M', 'T5C', 'T7C'):
        np.testing.assert_array_equal(ordinary[arm], perturbed[arm])
    for arm in ('T5F', 'T7F'):
        assert not np.array_equal(ordinary[arm], perturbed[arm])
    assert not np.array_equal(ordinary['T3S'], ordinary['T3M'])
    assert first['single_start'] == 1
    np.testing.assert_array_equal(first['joint_contact_donor_start'], [-1, 3, -1, 1])
    for arm in ('T5J', 'T5X'):
        assert perturbed[arm].dtype == np.float32 and perturbed[arm].shape == (512,)
        np.testing.assert_array_equal(perturbed[arm][:p6.RADIAL_DIM], perturbed['T5F'][:p6.RADIAL_DIM])


def test_common_missing_rows_are_zero_across_all_arms():
    archive = frames(remote=0.0)
    del archive[7][1]
    vectors, meta = p6.encode_key(KEY, SMILES, archive)
    assert not meta['available'] and not meta['joint_available']
    assert meta['single_start'] == -1
    np.testing.assert_array_equal(meta['usable_starts'].sum(axis=1), [2, 2, 1])
    assert all(not np.any(vector) for vector in vectors.values())


def test_joint_moments_preserve_marginals_and_separate_same_frame_products():
    angular = np.array([[[1.0, 0.0]], [[-1.0, 0.0]]])
    contact = np.array([[1.0], [0.0]])
    joint, scrambled, donors = p6.joint_moments(KEY, angular, contact, np.array([4]))
    np.testing.assert_array_equal(donors, [1, 0])
    np.testing.assert_array_equal(contact[donors].mean(axis=0), contact.mean(axis=0))
    assert joint[8] == 0.5 and scrambled[8] == -0.5
    assert np.count_nonzero(joint) == np.count_nonzero(scrambled) == 1


def test_cross_length_physical_bond_identity_is_checked():
    archive = frames(remote=0.0)
    for conformer in archive[7].values():
        conformer['physical_bonds'][6, 2] = 2
    with pytest.raises(pilot.GeometryInvariantError, match='central-window identities'):
        p6.encode_key(KEY, SMILES, archive)


def test_p4_gate_rejects_completed_pilot_with_insufficient_common_support():
    summary = dict(manifest_sha256='abc', state='COMPLETE',
                   coverage=dict(registered=1536, admitted=1536, status={'VALID': 568, 'ETKDG_FAILED': 597,
                                                                        'MMFF_NONCONVERGED': 371}),
                   common_support=dict(keys=22, registered=128, fraction=22 / 128))
    with pytest.raises(pilot.GeometryInvariantError, match='below the registered 90% threshold'):
        p6.check_pilot_gate(summary, 'abc')
    summary['common_support'].update(keys=116, fraction=116 / 128)
    p6.check_pilot_gate(summary, 'abc')
    with pytest.raises(pilot.GeometryInvariantError, match='manifest SHA256 mismatch'):
        p6.check_pilot_gate(summary, 'changed')


def test_pilot_failure_slots_are_copied_once_and_never_queued_again(tmp_path):
    first, second = [tmp_path / name for name in ('p4', 'p6')]
    for directory in (first, second):
        for name in ('admissions', 'records', 'archives', 'exits'):
            (directory / name).mkdir(parents=True)
    plan = pilot.attempts([dict(key=KEY, smiles=SMILES)])[:2]
    entry = plan[0]
    name = pilot.attempt_name(entry)
    pilot.write_json(first / 'admissions' / f'{name}.json', dict(attempt=entry, run_id='old'))
    source = pilot.record_path(first, entry)
    pilot.write_json(source, dict(attempt=entry, status='ETKDG_FAILED', usable=False))
    digest = pilot.sha_file(source)
    assert p6.adopt_pilot(first, second, [entry], [])
    target = pilot.record_path(second, entry)
    receipt_timestamp = target.stat().st_mtime_ns
    assert p6.adopt_pilot(first, second, [entry], [])
    assert target.stat().st_mtime_ns == receipt_timestamp and pilot.sha_file(target) == pilot.sha_file(source) == digest
    pending, reports = pilot.resume_inventory(second, plan)
    assert list(pending) == [plan[1]] and reports[name]['status'] == 'ETKDG_FAILED'
