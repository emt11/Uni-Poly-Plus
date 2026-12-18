"""Check the published OVERLAP aggregates. Requires only Python 3.11+."""
import csv
import hashlib
import json
import math
from datetime import datetime
from itertools import product
from pathlib import Path
from statistics import fmean, stdev

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TASKS = dict(eea=368, egb=561, egc=3380, ei=370, eps=382, nc=382, xc=432)
ARMS = ('AS', 'XS', 'AD', 'XD', 'XR', 'XT', 'XN', 'XQ')
SEEDS = list(product((42, 142, 242), (42, 43)))


def check(condition, label):
    if not condition:
        raise ValueError(label)


def near(x, y):
    check(math.isclose(x, y, rel_tol=0, abs_tol=1e-10), (x, y))


def read(name):
    return json.loads((HERE / name).read_text(encoding='utf-8'))


def records(name):
    with (HERE / name).open(encoding='utf-8', newline='') as stream:
        yield from csv.DictReader(stream)


def main():
    manifest = read('manifest.json')
    for path, sha in manifest['public_sha256'].items():
        check(hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == sha, path)
    times = [datetime.fromisoformat(manifest['timestamps_utc'][k]) for k in
             ('registered', 'pilot', 'features', 'fit_exit', 'sealed', 'freeze_exit', 'test_start', 'test_exit', 'audit_exit')]
    check(all(a < b for a, b in zip(times, times[1:])), 'freeze and TEST order')
    closeout = read('closeout.json')
    summary = read('summary.json')
    check(closeout['independent_review'] == summary['independent_review'] == 'PASS', 'review')
    check(closeout['formal_test'] == 'COMPLETE' and closeout['controller_exit'] == 0, 'execution')
    check(sum(r['n'] for r in read('physical_correlations.json')['calls']) ==
          read('physics_audit.json')['calls'] == closeout['singlepoints'] == 79387, 'single points')
    scores = {}
    counts = {}
    for r in records('folds.csv'):
        k = r['arm'], int(r['pt']), int(r['ft']), r['task'], int(r['fold'])
        check(k not in scores and all(math.isfinite(float(r[m])) for m in ('r2', 'mae', 'rmse')), k)
        scores[k] = float(r['r2'])
        counts[k] = int(r['n'])
    check(len(scores) == 1890, 'eight arms and historical B')
    check(sum(n for k, n in counts.items() if k[0] != 'B') == 282000, 'new TEST rows')
    expected = {}
    for r in records('tasks.csv'):
        key = r['arm'], int(r['pt']), int(r['ft']), r['task']
        check(key not in expected, key)
        expected[key] = float(r['mean']), float(r['sd'])
    check(len(expected) == 378, 'task count')
    cells = {}
    for r in records('cells.csv'):
        key = r['arm'], int(r['pt']), int(r['ft'])
        check(key not in cells, key)
        cells[key] = float(r['macro'])
    check(len(cells) == 54, 'cell count')
    macros = {}
    task_scores = {}
    for arm in (*ARMS, 'B'):
        values = []
        for pt, ft in SEEDS:
            by_task = []
            for task, n in TASKS.items():
                k = arm, pt, ft, task
                folds = [scores[k + (f,)] for f in range(5)]
                check(sum(counts[k + (f,)] for f in range(5)) == n, k)
                near(fmean(folds), expected[k][0])
                near(stdev(folds), expected[k][1])
                task_scores[k] = fmean(folds)
                by_task.append(fmean(folds))
            values.append(fmean(by_task))
            near(values[-1], cells[arm, pt, ft])
        ref = summary['arms'][arm]
        for op, field in [(fmean, 'mean'), (stdev, 'sd'), (min, 'minimum'), (max, 'maximum')]:
            near(op(values), ref[field])
        check(sum(x > .810 for x in values) == ref['over'], arm)
        macros[arm] = values

    intervals = read('bootstrap.json')['intervals']
    check(len(summary['contrasts']) == len(intervals) == 10, 'contrasts')
    for name, ref in summary['contrasts'].items():
        def delta(get):
            if name == 'interaction':
                return (get('XD') - get('AD')) - (get('XS') - get('AS'))
            a, b = name.split('-')
            return get(a) - get(b)

        paired = [delta(lambda a: macros[a][j]) for j in range(6)]
        near(fmean(paired), ref['mean'])
        near(ref['common'] + ref['variation'], ref['mean'])
        check(sum(v > 0 for v in paired) == ref['positive'], name)
        check(ref['ci'] == intervals[name], name)
        for omit in TASKS:
            reduced = [delta(lambda a: task_scores[a, p, s, t])
                       for p, s in SEEDS for t in TASKS if t != omit]
            near(fmean(reduced), ref['without_task'][omit])

    primary = summary['contrasts']['XD-AD']
    xd = fmean(macros['XD'])
    targets = summary['targets']
    check(targets == closeout['targets'], 'target record')
    check(targets['performance_pass'] == (xd - .804675462276949 >= .010), 'BASE')
    check(targets['retention_pass'] == (primary['mean'] > .003), 'retention')
    fusion = (primary['mean'] > 0 and primary['positive'] >= 5 and min(primary['pt']) > 0
              and primary['without_task']['xc'] > 0 and intervals['XD-AD'][0] > 0)
    check(targets['fusion_pass'] == fusion, 'fusion')
    check(targets['representation_pass'] == all(xd > fmean(macros[a]) for a in
          ('XS', 'XR', 'XT', 'XN', 'XQ')), 'representation')
    print(f"Verified 1,680 new folds (282,000 rows), 210 historical B folds, "
          f"10 contrasts, XD {xd:.3f}, XR {fmean(macros['XR']):.3f}.")


if __name__ == '__main__':
    main()
