"""CPU audit and matched analysis for the registered PH stability experiment."""

import csv
import hashlib
import json
import math
from collections import Counter
from statistics import fmean, stdev

from src.training.split_protocol import resolve_fold, split_indices


TASKS = ('eea', 'egb', 'egc', 'ei', 'eps', 'nc', 'xc')
TASK_LABELS = dict(zip(TASKS, ('Eea', 'Egb', 'Egc', 'Ei', 'EPS', 'Nc', 'Xc')))
PT_SEEDS = (42, 142, 242)
FT_ROOTS = (42, 43)
FOLDS = range(5)
ARMS = ('A05', 'A03', 'B03', 'C03', 'D03', 'E03', 'E05')
PAIRS = (('E03', 'D03'), ('E03', 'C03'), ('E03', 'A03'), ('E03', 'A05'),
         ('D03', 'C03'), ('C03', 'B03'), ('B03', 'A03'), ('A03', 'A05'), ('E03', 'E05'))
PRIMARY = 'E03'
HISTORICAL_BASE = 0.804675462276949
PERFORMANCE_GAIN = 0.010
RETENTION_GAIN = 0.003
SOURCE = 'data/processed/mcl_ph_r4_20260930/downstream_direct_01.staging'
SPLITS = 'data/splits/mips_paper5_outer'


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load_cohort(root):
    """Bind the paper5_outer row IDs to the published frozen source and raw labels."""
    source = root / SOURCE
    metadata = source / 'direct_source.json'
    meta = read_json(metadata)
    if (not (source / '.frozen').is_file() or
            (meta.get('schema'), meta.get('kind'), meta.get('protocol'), meta.get('conclusion'),
             meta.get('coordinate_generation_calls')) !=
            ('mcl-ph-direct-source-v1', 'downstream', 'paper5_outer', 'PASS', 0)):
        raise ValueError('downstream source identity differs from the frozen cohort')
    fingerprints = {str(metadata.relative_to(root)): sha256(metadata)}
    cohort = {}
    for task in TASKS:
        split_path = root / SPLITS / f'{task}.json'
        split = read_json(split_path)
        raw_path = root / 'data' / 'raw' / f'smi_{task}.csv'
        source_path = source / f'{task}.jsonl'
        if split['source_csv'] != str(raw_path.relative_to(root)):
            raise ValueError(f'{task}: split raw source path mismatch')
        with raw_path.open(newline='', encoding='utf-8') as handle:
            records = csv.DictReader(handle)
            label = TASK_LABELS[task]
            if records.fieldnames != ['smiles', label]:
                raise ValueError(f'{task}: raw label schema mismatch')
            raw = [(r['smiles'], float(r[label])) for r in records]
        rows = [json.loads(line) for line in source_path.read_text(encoding='utf-8').splitlines()]
        if len(raw) != len(rows) or len(raw) != meta['task_rows'][task]:
            raise ValueError(f'{task}: raw, split and frozen row counts disagree')
        if [entry['fold'] for entry in split['folds']] != list(FOLDS):
            raise ValueError(f'{task}: invalid fold inventory')
        folds, roles = {}, {}
        for fold, entry in enumerate(split['folds']):
            train, validation, _ = resolve_fold(split, task, fold, cohort_rows=len(raw))
            test = split_indices(entry, 'test', len(raw))
            folds[fold] = {'train': train, 'validation': validation, 'test': sorted(test)}
            roles[fold] = {row: name for name, values in folds[fold].items() for row in values}
        if Counter(row for f in folds.values() for row in f['test']) != Counter(range(len(raw))):
            raise ValueError(f'{task}: outer TEST does not partition the cohort')
        for index, ((smiles, truth), row) in enumerate(zip(raw, rows, strict=True)):
            if (not math.isfinite(truth) or (row['task'], row['original_row'], row['source_smiles'], row['label'])
                    != (task, index, smiles, truth) or
                    row['fold_membership'] != [{'fold': fold, 'role': roles[fold][index]} for fold in FOLDS] or
                    len(row['sample_key']) != 64 or len(bytes.fromhex(row['sample_key'])) != 32):
                raise ValueError(f'{task}/{index}: raw or split identity differs from frozen source')
        cohort[task] = {'folds': folds, 'rows': rows}
        for path in (split_path, raw_path, source_path):
            fingerprints[str(path.relative_to(root))] = sha256(path)
    count = sum(len(item['rows']) for item in cohort.values())
    missing = sum(row['geometry_status'] != 'PASS' for item in cohort.values() for row in item['rows'])
    if (count, missing) != (5875, 15):
        raise ValueError('downstream sample or original geometry coverage differs')
    return cohort, fingerprints


def prediction_scores(path, task_cohort, fold):
    """Recompute fold metrics from finite, original-unit predictions and exact row identities."""
    expected = task_cohort['folds'][fold]['test']
    expected_rows = set(expected)
    values = {}
    with path.open(newline='', encoding='utf-8') as handle:
        predictions = csv.DictReader(handle)
        fields = predictions.fieldnames or []
        required = {'row', 'y_true', 'y_pred', 'sample_key', 'geometry_available'}
        if not required <= set(fields) or len(set(fields)) != len(fields):
            raise ValueError(f'{path}: prediction columns missing or duplicated')
        for record in predictions:
            index = int(record['row'])
            if index in values or index not in expected_rows:
                raise ValueError(f'{path}: unexpected or repeated prediction row {index}')
            source = task_cohort['rows'][index]
            truth = float(record['y_true'])
            estimate = float(record['y_pred'])
            if truth != source['label'] or not math.isfinite(estimate):
                raise ValueError(f'{path}: nonfinite prediction or original-unit truth mismatch at {index}')
            if record['sample_key'] != source['sample_key']:
                raise ValueError(f'{path}: sample key mismatch at {index}')
            mask = record['geometry_available'].lower()
            if mask not in ('0', '1', 'false', 'true') or ((mask in ('1', 'true')) !=
                                                          (source['geometry_status'] == 'PASS')):
                raise ValueError(f'{path}: original geometry availability mismatch at {index}')
            values[index] = (truth, estimate)
    if values.keys() != expected_rows:
        raise ValueError(f'{path}: formal TEST coverage incomplete')
    truth, estimate = zip(*(values[row] for row in expected), strict=True)
    residuals = [y - p for y, p in zip(truth, estimate, strict=True)]
    mean = fmean(truth)
    denominator = math.fsum((y - mean) ** 2 for y in truth)
    numerator = math.fsum(error ** 2 for error in residuals)
    if denominator <= 0:
        raise ValueError(f'{path}: formal R² undefined for this fold')
    return {'r2': 1.0 - numerator / denominator, 'rmse': math.sqrt(numerator / len(truth)),
            'mae': fmean(map(abs, residuals)), 'rows': len(truth),
            'geometry_missing': sum(task_cohort['rows'][row]['geometry_status'] != 'PASS' for row in expected)}


def cell_summary(scores):
    tasks = {task: {'folds': scores[task], 'mean': fmean(scores[task]), 'std': stdev(scores[task])}
             for task in TASKS}
    return {'tasks': tasks, 'macro': fmean(entry['mean'] for entry in tasks.values())}


def seed_summary(cells):
    by_pt = {str(pt): fmean(cells[f'{pt}/{ft}']['macro'] for ft in FT_ROOTS) for pt in PT_SEEDS}
    by_ft = {str(ft): fmean(cells[f'{pt}/{ft}']['macro'] for pt in PT_SEEDS) for ft in FT_ROOTS}
    ft_abs_delta = {str(pt): abs(cells[f'{pt}/{FT_ROOTS[0]}']['macro'] - cells[f'{pt}/{FT_ROOTS[1]}']['macro'])
                    for pt in PT_SEEDS}
    values = list(by_pt.values())
    return {'cells': cells, 'mean': fmean(c['macro'] for c in cells.values()),
            'pt_mean_across_ft': by_pt, 'mean_by_ft_root': by_ft,
            'same_pt_ft_macro_absolute_difference': ft_abs_delta,
            'minimum_pt_mean': min(values), 'maximum_pt_mean': max(values),
            'range_across_pt': max(values) - min(values), 'sample_std_across_pt': stdev(values),
            'minimum_cell': min(c['macro'] for c in cells.values()),
            'maximum_cell': max(c['macro'] for c in cells.values()),
            'sample_std_across_cells': stdev(c['macro'] for c in cells.values())}


def paired_summary(candidate, control):
    cells = {}
    for seed in candidate['cells']:
        left, right = candidate['cells'][seed], control['cells'][seed]
        cells[seed] = cell_summary({task: [x - y for x, y in zip(left['tasks'][task]['folds'],
                                                                 right['tasks'][task]['folds'], strict=True)]
                                    for task in TASKS})
    result = seed_summary(cells)
    result['positive_cells'] = sum(c['macro'] > 0 for c in cells.values())
    result['positive_pt_means'] = sum(value > 0 for value in result['pt_mean_across_ft'].values())
    result['retention_gain_pass'] = result['mean'] > RETENTION_GAIN
    return result


def stability(candidate, control):
    observations = {'mean_not_lower': candidate['mean'] >= control['mean'],
                    'minimum_pt_mean_higher': candidate['minimum_pt_mean'] > control['minimum_pt_mean'],
                    'across_pt_sample_std_lower': candidate['sample_std_across_pt'] < control['sample_std_across_pt']}
    return {'passes': all(observations.values()), **observations}


def paper_comparison(root, candidate):
    paper = root / 'SOTA_RESULT.md'
    table = paper.read_text(encoding='utf-8').split('## 各任务最佳 R²', 1)[1]
    rows = {}
    for line in table.splitlines():
        if not line.startswith('| '):
            continue
        task, model, result = (part.strip() for part in line.strip('|').split('|'))
        if task.lower() not in TASKS:
            continue
        mean, std = map(float, result.strip('*').split('±'))
        cells = [cell['tasks'][task.lower()] for cell in candidate['cells'].values()]
        project = fmean(cell['mean'] for cell in cells)
        rows[task.lower()] = {'project_mean': project, 'paper_mean': mean, 'paper_std': std,
                             'paper_model': model, 'project_minus_paper': project - mean}
    if set(rows) != set(TASKS):
        raise ValueError('paper comparison does not cover all seven tasks')
    return {'tasks': rows, 'paper_macro_best_value_envelope': fmean(row['paper_mean'] for row in rows.values()),
            'scope': 'numerical_reference_only', 'evidence': str(paper)}


def analyze(fold_scores, root):
    formal = {}
    for arm in ARMS:
        cells = {}
        for pt in PT_SEEDS:
            for ft in FT_ROOTS:
                metrics = {task: [fold_scores[arm, pt, ft, task, fold] for fold in FOLDS] for task in TASKS}
                if (sum(unit['rows'] for units in metrics.values() for unit in units),
                        sum(unit['geometry_missing'] for units in metrics.values() for unit in units)) != (5875, 15):
                    raise ValueError(f'{arm}/{pt}/{ft}: complete formal coverage required')
                cell = cell_summary({task: [unit['r2'] for unit in units] for task, units in metrics.items()})
                cell['original_unit_metrics'] = metrics
                cells[f'{pt}/{ft}'] = cell
        formal[arm] = seed_summary(cells)
    matched = {f'{left}-{right}': paired_summary(formal[left], formal[right]) for left, right in PAIRS}
    interaction = paired_summary(matched['E03-E05'], matched['A03-A05'])
    interaction.pop('retention_gain_pass')
    primary = formal[PRIMARY]
    delta = primary['mean'] - HISTORICAL_BASE
    return {'formal_status': 'COMPLETE', 'primary': PRIMARY, 'formal': formal, 'matched': matched,
            'dropout_interaction': {'contrast': '(E03-E05)-(A03-A05)', **interaction},
            'confirmation': {'pt_seeds': list(PT_SEEDS), 'ft_roots': list(FT_ROOTS),
                             'expected_cells': len(PT_SEEDS) * len(FT_ROOTS),
                             'primary_cells_at_or_above_historical_base': sum(
                                 cell['macro'] >= HISTORICAL_BASE for cell in primary['cells'].values())},
            'stability': {f'{PRIMARY}-{control}': stability(primary, formal[control])
                          for control in ('A03', 'A05')},
            'historical_reference': {'macro': HISTORICAL_BASE, 'primary_minus_reference': delta,
                                     'gain_threshold': PERFORMANCE_GAIN},
            'performance_pass': delta >= PERFORMANCE_GAIN,
            'target_met': delta >= PERFORMANCE_GAIN,
            'paper_comparison': paper_comparison(root, primary), 'independent_review': 'PENDING'}
