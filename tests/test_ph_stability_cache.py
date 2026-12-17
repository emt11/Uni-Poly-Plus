import hashlib
import json

import numpy as np
import pytest

from src.dataset import ph_stability_cache as cache


def test_selection_uses_unique_keys_and_is_order_independent():
    keys = np.array([hashlib.sha256(bytes([i])).digest() for i in range(12)], dtype='V32')
    selected = cache.selected_slots(keys, 5)
    shuffled = keys[::-1]
    assert {k.tobytes() for k in keys[selected]} == {
        k.tobytes() for k in shuffled[cache.selected_slots(shuffled, 5)]}
    with pytest.raises(ValueError, match='duplicate'):
        cache.selected_slots(np.append(keys, keys[:1]), 5)


def test_normalize_valid_targets_only():
    raw = np.array([[1, 7, np.nan], [3, np.nan, np.nan]], dtype='f4')
    vals, means, scales, counts = cache.normalized_targets(raw, np.isfinite(raw))
    np.testing.assert_equal(vals, [[-1, 0, 0], [1, 0, 0]])
    np.testing.assert_equal(means, [2, 7, 0])
    np.testing.assert_equal(scales, [1, 1, 1])
    np.testing.assert_equal(counts, [2, 1, 0])


def test_registered_slots_and_sparse_masks(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, 'N_ROWS', 7)
    monkeypatch.setattr(cache, 'N_SELECTED', 2)
    monkeypatch.setattr(cache, 'WIDTHS', {'geometry': 1})
    slots = np.array([1, 4], dtype=np.int64)
    meta = dict(schema=cache.SCHEMA, status='COMPLETE', selected=2, rows=7,
                widths={'geometry': 1}, slot_digest=hashlib.sha256(slots.tobytes()).hexdigest(),
                sha256=dict.fromkeys(cache.bundle_files(), 'unused'))
    (tmp_path / 'manifest.json').write_text(json.dumps(meta))
    np.save(tmp_path / 'slots.npy', slots)
    np.save(tmp_path / 'geometry_values.npy', np.array([[0], [3]], dtype=np.float32))
    np.save(tmp_path / 'geometry_mask.npy', np.ones((2, 1), dtype=bool))
    values, mask = cache.TargetCache(tmp_path).lookup([1, 6, 4, 1])
    assert values['geometry'].flatten().tolist() == [0, 0, 3, 0]
    assert mask['geometry'].flatten().tolist() == [True, False, True, True]
    np.save(tmp_path / 'slots.npy', [1, 5])
    with pytest.raises(ValueError, match='registered sampling'):
        cache.TargetCache(tmp_path)
