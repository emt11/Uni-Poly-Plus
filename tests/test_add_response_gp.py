import numpy as np
import pytest

from scripts.add_response_gp import FT_SEEDS, SEEDS, groups, keys, score_file, task_folds
from scripts.response_common import dump


def test_registered_gp_cells_and_partitions_have_exact_coverage():
    inventory = keys()
    assert len(inventory) == len(set(inventory)) == 1260
    for parent in SEEDS:
        for seed in FT_SEEDS:
            cells = groups(parent, seed)
            assert cells[:3] == [('O', parent), ('D', parent), ('L', parent)]
            assert cells[3:] == ([('D', root) for root in SEEDS if root != parent] if seed == 42 else [])
    folds = [fold for part in range(4) for fold in task_folds(part)]
    assert len(folds) == len(set(folds)) == 35


def test_formal_gp_csv_readback_checks_labels_identity_coverage_and_order(tmp_path):
    source = [{'key': f'key{i}', 'available': available} for i, available in enumerate((True, True, False))]
    cohort = {'folds': {0: {'test': [0, 2]}},
              'rows': [{'label': truth, 'sample_key': f'key{i}', 'geometry_status': status}
                       for i, (truth, status) in enumerate(((1., 'PASS'), (0., 'PASS'), (3., 'MISSING')))]}
    path = tmp_path / 'predictions.csv'
    dump(path, source, [0, 2], np.array([1., 3.]), [1.5, 2.5])
    scores = score_file(path, cohort, 0)
    assert scores == {'r2': .75, 'rmse': .5, 'mae': .5, 'rows': 2, 'geometry_missing': 1}

    reversed_path = tmp_path / 'reversed.csv'
    dump(reversed_path, source, [2, 0], [3., 1.], [2.5, 1.5])
    with pytest.raises(ValueError, match='row order'):
        score_file(reversed_path, cohort, 0)

    wrong_truth = tmp_path / 'wrong.csv'
    dump(wrong_truth, source, [0, 2], [1., 5.], [1.5, 2.5])
    with pytest.raises(ValueError, match='truth mismatch'):
        score_file(wrong_truth, cohort, 0)
