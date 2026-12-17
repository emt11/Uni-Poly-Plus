"""Recompute the published results from fold metrics without a checkout of the data."""

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import fmean, stdev

HERE = Path(__file__).resolve().parent
TASKS = {"Eea": 368, "Egb": 561, "Egc": 3380, "Ei": 370, "EPS": 382, "Nc": 382, "Xc": 432}
GRID = list(product((42, 142, 242), (42, 43)))
RUNS = {"CHAINMAP": 7, "ORDER-RESPONSE": 4, "FTDRIFT": 4, "CONTACTPH": 12, "TDRPH": 30}


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def equal(actual, expected, label):
    check(abs(actual - float(expected)) <= 1e-12, (label, actual, expected))


def read_table(name):
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def read_folds():
    folds = defaultdict(dict)
    counts = defaultdict(Counter)
    for row in read_table("folds.csv"):
        key = row["run"], row["arm"]
        seed = int(row["pt"]), int(row["ft"])
        task, fold = row["task"], int(row["fold"])
        n, missing = int(row["test_rows"]), int(row["missing_3d"])
        index = seed, task, fold
        check(key[0] in RUNS and seed in GRID and task in TASKS and fold in range(5), index)
        check(index not in folds[key] and 0 <= missing <= n and n > 0, (key, index))
        r2, rmse, mae = (float(row[k]) for k in ("r2", "rmse", "mae"))
        check(all(map(math.isfinite, (r2, rmse, mae))) and r2 <= 1 and 0 <= mae <= rmse, index)
        folds[key][index] = r2
        counts[key, seed, task].update(rows=n, missing=missing)
    check(Counter(k[0] for k in folds) == RUNS, "unexpected model counts")
    for key in folds:
        for seed, task in product(GRID, TASKS):
            c = counts[key, seed, task]
            check(c["rows"] == TASKS[task] and c["missing"] == {"Egb": 7, "Egc": 8}.get(task, 0),
                  (key, seed, task, c))
    return folds


def span(values):
    return max(values) - min(values)


def models(folds, manifest):
    scores = {}
    for row in read_table("models.csv"):
        run, arm = key = row["run"], row["arm"]
        check(key in folds and key not in scores and len(folds[key]) == 210, key)
        cells = {}
        for seed in GRID:
            tasks = {t: fmean(folds[key][seed, t, f] for f in range(5)) for t in TASKS}
            cells[seed] = dict(tasks, macro=fmean(tasks.values()))
            equal(cells[seed]["macro"], row["pt%d_ft%d" % seed], key)
        for task in TASKS:
            equal(fmean(x[task] for x in cells.values()), row[task], (key, task))
        values = [x["macro"] for x in cells.values()]
        mean = fmean(values)
        equal(mean, row["mean"], key)
        equal(stdev(values), row["sample_sd"], key)
        check(sum(v > .810 for v in values) == int(row["over_0810"]), key)
        stable = all(span([x[t] for x in cells.values()]) <= .020 for t in TASKS)
        for axis, levels in enumerate(((42, 142, 242), (42, 43))):
            for level in levels:
                subset = [v["macro"] for s, v in cells.items() if s[axis] == level]
                stable &= span(subset) <= .005 and (axis == 0 or stdev(subset) <= .003)
        if run == "CHAINMAP":
            stable &= min(values) > .810
        perf = mean - manifest["historical_base"] >= .010
        target = mean > .810
        if run in ("ORDER-RESPONSE", "FTDRIFT"):
            target = perf and stable and mean >= .815 and min(values) > .810
        info = manifest["runs"][run]
        if arm == info["primary"]:
            equal(mean, info["primary_mean"], key)
        for flag, result in (("stability_pass", stable), ("performance_pass", perf), ("target_met", target)):
            check(int(row[flag]) == result, (key, flag))
            if arm == info["primary"]:
                check(info[flag] == result, (key, flag, "manifest"))
        scores[key] = cells
    check(scores.keys() == folds.keys(), "incomplete model table")
    return scores


def coefficients(run, kind, label):
    if kind == "pair":
        first, second = label.split("-")
        return {first: 1, second: -1}
    if kind == "interaction":
        check(label == "interaction" and run in ("ORDER-RESPONSE", "FTDRIFT"), label)
        if run == "FTDRIFT":
            return {"F11": 1, "F10": -1, "F01": -1, "F00": 1}
        return {"TRUE_CROSS": 1, "TRUE_SEP": -1, "SORT_CROSS": -1, "SORT_SEP": 1}
    check(run == "TDRPH" and kind == "factor" and label and
          label == "".join(t for t in "TWHS" if t in label), label)
    # Take a difference for each selected bit and average over the others.
    indices = ["TWHS".index(t) for t in label]
    return {"F" + bits: (-1) ** sum(bits[i] == "0" for i in indices) / 2 ** (4 - len(label))
            for bits in map("".join, product("01", repeat=4))}


def contrasts(scores, runs):
    seen = set()
    for row in read_table("contrasts.csv"):
        run, kind, label = key = row["run"], row["kind"], row["contrast"]
        check(key not in seen, key)
        seen.add(key)
        weights = coefficients(*key)

        def differences(column):
            return [math.fsum(w * scores[run, arm][s][column] for arm, w in weights.items())
                    for s in GRID]

        delta = differences("macro")
        equal(fmean(delta), row["delta"], key)
        check(sum(v > 0 for v in delta) == int(row["positive_cells"]), (key, "positive cells"))
        tasks = {t: fmean(differences(t)) for t in TASKS}
        for t, v in tasks.items():
            equal(v, row[t], (key, t))
        equal(fmean(v for t, v in tasks.items() if t != "Xc"), row["without_Xc"], key)
    check(len(seen) == 102, "incomplete contrasts")
    for run, info in runs.items():
        check(sum(k[0] == run for k in seen) == info["contrasts"], run)
        check((run, "pair", info["primary"] + "-" + info["control"]) in seen, run)


def main():
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    check(manifest["historical_base"] == 0.804675462276949, "BASE")
    check(set(manifest["runs"]) == set(RUNS), "campaigns")
    for name in ("folds.csv", "models.csv", "contrasts.csv"):
        sha = hashlib.sha256((HERE / name).read_bytes()).hexdigest()
        check(sha == manifest["published_sha256"][name], name)
    scores = models(read_folds(), manifest)
    contrasts(scores, manifest["runs"])
    for run, n in RUNS.items():
        info = manifest["runs"][run]
        check(info["formal_test"] == "COMPLETE" and info["controller_exit"] == 0, run)
        check(info["arms"] == n and info["test_jobs"] == 210 and info["arm_folds"] == n * 210, run)
        check(info["predictions"] == n * 6 * 5875 and info["missing_3d"] == n * 6 * 15, run)
        check(info["seal_exit_utc"] < info["test_first_start_utc"] < info["test_last_exit_utc"], run)
        print(run, info["primary"], f"{info['primary_mean']:.3f}")
    print("Verified 11,970 arm-folds, 57 configurations and 102 contrasts.")


if __name__ == "__main__":
    main()
