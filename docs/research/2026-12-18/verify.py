"""Verify the published REPEAT-POSE fold aggregates with the standard library."""
import csv
import hashlib
import json
import math
from datetime import datetime
from itertools import product
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
TASKS = ('eea', 'egb', 'egc', 'ei', 'eps', 'nc', 'xc')
ARMS = ('N0', 'N1', 'A', 'I', 'J', 'J0', 'J30', 'G0')


def check(ok, label):
    if not ok:
        raise ValueError(label)


def near(actual, expected):
    check(abs(actual - expected) <= 1e-10, (actual, expected))


def main():
    meta = json.loads((HERE / 'manifest.json').read_text())
    for name, sha in meta['public_sha256'].items():
        check(hashlib.sha256((HERE / name).read_bytes()).hexdigest() == sha, name)
    times = [datetime.fromisoformat(v) for v in meta['timestamps_utc'].values()]
    check(all(a < b for a, b in zip(times, times[1:])), 'evaluation order')
    report = json.loads((HERE / 'summary.json').read_text())
    scores = {}
    rows = missing = 0
    with (HERE / 'folds.csv').open() as stream:
        for r in csv.DictReader(stream):
            key = (r['arm'], r['pt'], r['ft'], r['task'], int(r['fold']))
            check(key not in scores and math.isfinite(float(r['r2'])), key)
            scores[key] = float(r['r2'])
            rows += int(r['n'])
            missing += int(r['missing'])
    check((len(scores), rows, missing) == (1575, 264375, 675), 'coverage')
    macros = {}
    for arm in ARMS:
        values = []
        for pt, ft in product(('42', '142', '242'), ('',) if arm == 'G0' else ('42', '43')):
            values.append(mean(mean(scores[arm, pt, ft, t, f] for f in range(5)) for t in TASKS))
        ref = report['arms'][arm]
        near(mean(values), ref['mean'])
        near(stdev(values), ref['sd'])
        check(sum(x > .810 for x in values) == ref['over'], arm)
        macros[arm] = mean(values)
    for item in report['comparisons']:
        pair = item['pair']
        if pair == 'B-G0':
            value = report['arms']['archive_B']['mean'] - macros['G0']
        elif pair == 'J-J0-N1+N0':
            value = macros['J'] - macros['J0'] - macros['N1'] + macros['N0']
        else:
            a, b = pair.split('-')
            value = macros[a] - macros[b]
        near(value, item['mean'])
    print(f"Verified {len(scores):,} folds, {rows:,} rows, J = {macros['J']:.3f}.")


if __name__ == '__main__':
    main()
