"""Exercise the reduced matrix, pairing, and formal coverage without training."""

from pathlib import Path

import pytest

from scripts import ph_stability_reduced_eval as reduced
from scripts.ph_stability_eval import FOLDS, HISTORICAL_BASE, PERFORMANCE_GAIN, TASKS, load_cohort


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def scores():
    cohort, _ = load_cohort(ROOT)
    treatment = {'A05': 0, 'A03': .004, 'C03': .006, 'D03': .010, 'E03': .020, 'E05': .012}
    pt_effect = {42: -.018, 142: 0., 242: .018}
    result = {}
    for arm, seeds in reduced.CELLS.items():
        for pt, ft in seeds:
            variation = pt_effect[pt] / (2 if arm == 'E03' else 1)
            ft_effect = (.014 if arm == 'E03' else .004) * (ft - 42)
            for task in TASKS:
                for fold in FOLDS:
                    task_cohort = cohort[task]
                    rows = task_cohort['folds'][fold]['test']
                    missing = sum(task_cohort['rows'][row]['geometry_status'] != 'PASS' for row in rows)
                    result[arm, pt, ft, task, fold] = {
                        'r2': .805 + treatment[arm] + variation + ft_effect + .001 * (fold - 2),
                        'rmse': .3 - treatment[arm] + .01 * (ft - 42),
                        'mae': .125 - treatment[arm],
                        'rows': len(rows),
                        'geometry_missing': missing,
                    }
    return result


def test_reduced_cells_and_pairing(scores):
    assert {arm: len(seeds) for arm, seeds in reduced.CELLS.items()} == {
        'A05': 3, 'A03': 6, 'C03': 3, 'D03': 1, 'E03': 6, 'E05': 3,
    }
    assert len(scores) == 770
    result = reduced.analyze(scores, ROOT)
    assert result['formal_status'] == 'COMPLETE'
    assert result['confirmation']['expected_cells'] == 6
    assert result['formal']['E03']['mean'] == pytest.approx(.832)
    assert result['formal']['E03']['same_pt_ft_macro_absolute_difference'] == pytest.approx(
        {'42': .014, '142': .014, '242': .014})
    assert result['formal']['D03']['sample_std_across_pt'] is None
    assert result['formal']['D03']['sample_std_across_cells'] is None
    assert result['formal']['C03']['same_pt_ft_macro_absolute_difference'] == {}

    matched = result['matched']
    assert {pair: summary['cell_count'] for pair, summary in matched.items()} == {
        'E03-D03': 1, 'E03-C03': 3, 'E03-A03': 6, 'E03-A05': 3,
        'D03-C03': 1, 'A03-A05': 3, 'E03-E05': 3,
    }
    assert {pair: summary['mean'] for pair, summary in matched.items()} == pytest.approx({
        'E03-D03': .019, 'E03-C03': .014, 'E03-A03': .021, 'E03-A05': .020,
        'D03-C03': .004, 'A03-A05': .004, 'E03-E05': .008,
    })
    assert matched['E03-D03']['sample_std_across_pt'] is None
    assert list(matched['E03-C03']['cells']) == ['42/42', '142/42', '242/42']
    assert matched['E03-C03']['cells']['42/42']['original_unit_metrics']['eps'][0] == pytest.approx({
        'r2': .023, 'rmse': -.014, 'mae': -.014,
    })
    interaction = result['dropout_interaction']
    assert interaction['mean'] == pytest.approx(.004)
    assert set(interaction['cells']) == {'42/42', '142/42', '242/42'}
    assert set(result['stability']) == {'E03-A03'}
    assert result['stability']['E03-A03']['passes'] is True
    assert result['performance_pass'] and result['target_met']
    assert result['paper_comparison']['tasks']['egb']['paper_model'] == 'Periodic-TDL (+Chem, +RC)'
    assert result['independent_review'] == 'PENDING'

    lineage = 'UA3D-PH-STABILITY-20261210/r1'
    expected_title = '# UA3D-PH-STABILITY-20261210 / r2 · 精简矩阵\n'
    report = reduced.render_report(dict(result, plan=lineage, matrix_revision='r2'))
    assert report.startswith(expected_title)
    assert '|E03-D03|+0.019|+0.019|—|—|1/1|1/1|' in report
    assert '|E03−A03 ΔR²|' in report
    assert '[论文数据表]' in report
    pending_report = reduced.render_report({'formal_status': 'PENDING', 'plan': lineage, 'matrix_revision': 'r2'})
    assert pending_report.startswith(expected_title) and '未完成/不可比较' in pending_report


@pytest.mark.parametrize(('operation', 'key', 'message'), (
    ('pop', ('D03', 42, 42, 'egb', 3), 'missing=1'),
    ('add', ('D03', 42, 43, 'egb', 3), 'extra=1'),
    ('add', ('B03', 42, 42, 'egb', 3), 'extra=1'),
    ('swap', ('E03', 242, 43, 'eat', 3), 'missing=1.*extra=1'),
    ('swap', ('E03', 242, 43, 'egb', 5), 'missing=1.*extra=1'),
    ('alias', ('E03', 242, 43, 'egb', True), 'invalid key types'),
))
def test_rejects_missing_extra_and_aliased_folds(scores, operation, key, message):
    invalid = dict(scores)
    original = ('E03', 242, 43, 'egb', 1)
    if operation == 'pop':
        invalid.pop(key)
    else:
        source = invalid.pop(original) if operation in ('swap', 'alias') else invalid[original]
        invalid[key] = source
    with pytest.raises(ValueError, match=message):
        reduced.analyze(invalid, ROOT)


@pytest.mark.parametrize('field', ('rows', 'geometry_missing'))
def test_rejects_fold_coverage_swap_with_same_cell_totals(scores, field):
    key = ('E03', 42, 42, 'egb')
    incremented = (*key, 0)
    decremented = next((*key, fold) for fold in range(1, 5) if scores[(*key, fold)][field] > 0)
    invalid = dict(scores)
    invalid[incremented] = {**scores[incremented], field: scores[incremented][field] + 1}
    invalid[decremented] = {**scores[decremented], field: scores[decremented][field] - 1}
    with pytest.raises(ValueError, match='row or missing-geometry coverage mismatch'):
        reduced.analyze(invalid, ROOT)


def test_gate_uses_unrounded_macro(scores):
    marginal = HISTORICAL_BASE + PERFORMANCE_GAIN - 1e-7
    modified = {key: dict(score, r2=marginal) if key[0] == 'E03' else score for key, score in scores.items()}
    result = reduced.analyze(modified, ROOT)
    assert f'{result["historical_reference"]["primary_minus_reference"]:.3f}' == '0.010'
    assert not result['performance_pass'] and not result['target_met']
