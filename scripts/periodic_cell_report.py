"""Freeze completed periodic-cell models and audit the paired seven-property TEST."""
from collections import Counter
from functools import lru_cache
import json
import math
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
PLAN = "UA3D-PERIODIC-CELL-20261121-01"
REL = Path("ua3d_periodic_cell_20261121/r1")
OUT, LOG = ROOT / "results" / REL, ROOT / "logs" / REL
TASKS = ("eea", "egb", "egc", "ei", "eps", "nc", "xc")
ARMS = ("TRIMER", "OPEN", "A", "B", "B_DIH", "B_PT")
REFERENCE, TARGET = 0.804675462276949, 0.805
PAIRS = (("OPEN", "TRIMER"), ("A", "OPEN"), ("B", "A"), ("B_DIH", "B"), ("B_PT", "B_DIH"), ("B_PT", "TRIMER"))
PAPER = dict(eea=(.934,.013), egb=(.923,.009), egc=(.911,.008), ei=(.839,.018),
             eps=(.787,.033), nc=(.856,.032), xc=(.423,.102))
CONFIG = json.loads((ROOT / "configs/ua3d_base_fpres_r1_gpu0.json").read_text())
SPLITS = ROOT / CONFIG["source_split"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def units():
    return [(a, t, f) for a in ARMS for t in TASKS for f in range(5)]


def key(arm, task, fold):
    return f"{arm}/{task}/{fold}"


@lru_cache(maxsize=None)
def split(task, fold):
    file = read(SPLITS / f"{task}.json")
    unit = file["folds"][fold]
    require(file["task"] == task and unit["fold"] == fold and file["validation_is_test"] is False, "split identity")
    rows = [row for role in ("train_indices", "validation_indices", "test_indices") for row in unit[role]]
    require(sorted(rows) == list(range(file["sample_count"])), "split membership")
    return unit


def expected_steps(task, fold):
    return 30 * math.ceil(len(split(task, fold)["train_indices"]) / 24)


def completed(jobs, phase):
    result = {}
    for j in jobs:
        if j["phase"] == phase and j.get("exit") == 0 and j.get("verified"):
            require(j["key"] not in result, f"duplicate completed unit {j['key']}")
            result[j["key"]] = j
    return result


def checkpoint_identity(path):
    st = Path(path).stat()
    require(st.st_size > 0 and Path(path).is_file(), f"empty/missing checkpoint {path}")
    return dict(bytes=st.st_size, mtime_ns=st.st_mtime_ns)


def freeze_units(jobs):
    fits = completed(jobs, "fit")
    require(len(fits) == len(units()), "fit matrix incomplete")
    parent = read(ROOT / CONFIG["parent"] / "selection/final_frozen.json")["units"]
    result = {}
    for arm, task, fold in units():
        k = key(arm, task, fold)
        job = fits[k]
        folder = Path(job["out"])
        info = read(folder / "metrics.json")
        src = parent[key("MID50", task, fold)]
        best = folder / "best.pt"
        require(Path(info["checkpoint"]).resolve() == best.resolve(), k + " unexpected BEST path")
        require(info["scaler"] == src["scaler"] and Path(info["source_checkpoint"]).resolve() ==
                Path(src["path"]).resolve(), k + " parent/scaler")
        ids = sorted(split(task, fold)["test_indices"])
        require(src["test_indices"] == ids and len(ids) == len(set(src["test_keys"])), k + " TEST manifest")
        result[k] = dict(arm=arm, task=task, fold=fold, epoch=info["epoch"], path=str(best),
                         best_step=info["best_step"], scaler=src["scaler"], source_checkpoint=src["path"],
                         indices=ids, keys=src["test_keys"], config=dict(seed=42, batch=24, epochs=30),
                         file=checkpoint_identity(best), fit_exit_unix=job["ended_unix"])
    return result


def geometry_masks(provenance):
    import numpy as np

    root = Path(provenance["path"])
    rows = read(provenance["input"])
    identities = read(root / "identities.json")
    require(set(rows) == set(TASKS) and sum(map(len, rows.values())) == 5875
            and len(identities) == len(set(identities)) == provenance["structures"] == 3654
            and set(identities) == {row["smiles"] for task in TASKS for row in rows[task]},
            "geometry source membership")
    flags = {}
    for i, s in enumerate(identities):
        with np.load(root / "structures" / f"{i:05d}.npz", allow_pickle=False) as pack:
            require(pack["smiles"].item() == s, "persisted geometry identity")
            flags[s] = {}
            for a in ("OPEN", "A", "B"):
                flag = pack[a + "__geometry_valid"]
                require(flag.dtype == np.bool_ and flag.ndim == 0, "persisted geometry validity schema")
                flags[s][a] = bool(flag)
    return rows, flags


def audit(jobs, frozen):
    import numpy as np
    from src.dataset.ua2d_a020_fp_fusion import source_rows
    from src.training.ua2d_p10k_nofp_align import metrics
    from src.training.ua3m_paperfuse import summary

    require(frozen["plan"] == PLAN and frozen["units"] == freeze_units(jobs), "freeze identity drift")
    tests = completed(jobs, "test")
    require(len(tests) == len(units()), "TEST matrix incomplete")
    source, flags = geometry_masks(frozen["geometry"])
    for j in jobs:
        if j["phase"] == "test":
            require(j["started_unix"] >= frozen["frozen_unix"], "TEST opened before freeze")
        elif j["phase"] == "fit":
            require(j["ended_unix"] <= frozen["frozen_unix"], "fit continued after freeze")
    scores = {a: {t: [] for t in TASKS} for a in ARMS}
    fold_metrics, coverage = {}, {}
    # Source rows and labels are read only here, after the full TEST matrix.
    for t in TASKS:
        coverage[t] = Counter()
        for f in range(5):
            ids = sorted(split(t, f)["test_indices"])
            keys, raw_y, smiles = source_rows(t, ids, ROOT / CONFIG["source_downstream"], SPLITS)
            legacy = [source[t][i] for i in ids]
            require(all((r["task"], r["row"], r["key"], r["smiles"]) == (t, i, k, s)
                        and type(r["available"]) is bool for r,i,k,s in zip(legacy, ids, keys, smiles)),
                    t + " TEST join to registered row/structure availability")
            coverage[t].update(ids)
            availability = {}
            predictions = {}
            for arm in ARMS:
                k = key(arm, t, f)
                folder = Path(tests[k]["out"])
                rec = read(folder / "metrics.json")
                unit = frozen["units"][k]
                require(frozen["frozen_unix"] <= rec["started_unix"] <= rec["ended_unix"]
                        and tests[k]["started_unix"] <= rec["started_unix"]
                        and rec["ended_unix"] <= tests[k]["ended_unix"]
                        and Path(rec["checkpoint"]).resolve() == Path(unit["path"]).resolve(), k + " chronology")
                with np.load(folder / "predictions.npz", allow_pickle=False) as p:
                    require(p["indices"].tolist() == ids and p["keys"].tolist() == keys.tolist() == unit["keys"]
                            and p["smiles"].tolist() == smiles and np.array_equal(p["y_true"], raw_y),
                            k + " identity/label")
                    mask = p["availability"]
                    require(mask.shape == (len(ids), 3) and mask.dtype == np.bool_ and mask[:, [0, 2]].all(),
                            k + " modality mask")
                    availability[arm] = mask[:, 1].copy()
                    if arm == "TRIMER":
                        expected = [r["available"] for r in legacy]
                    else:
                        source_arm = "B" if arm in ("B_DIH", "B_PT") else arm
                        expected = [flags[s][source_arm] for s in smiles]
                    require(np.array_equal(availability[arm], expected), k + " persisted geometry mask mismatch")
                    require(p["y_pred"].shape == (len(ids),), k + " predictions")
                    predictions[arm] = p["y_pred"].copy()
                    m = metrics(raw_y, predictions[arm])
                require(m == rec["metrics"], k + " recomputed metrics differ")
                scores[arm][t].append(m["r2"])
                fold_metrics[k] = dict(**m, rows=len(ids), available_3d=int(availability[arm].sum()))
            for arm in ARMS:
                both = availability["TRIMER"] & availability[arm]
                entry = fold_metrics[key(arm, t, f)]
                entry["common_geometry_rows"] = int(both.sum())
                entry["gained_geometry_rows"] = int((availability[arm] & ~availability["TRIMER"]).sum())
                entry["lost_geometry_rows"] = int((~availability[arm] & availability["TRIMER"]).sum())
                if both.sum() > 1 and np.ptp(raw_y[both]) > 0:
                    entry["common_geometry_r2"] = metrics(raw_y[both], predictions[arm][both])["r2"]
                    entry["matched_common_trimer_r2"] = metrics(raw_y[both], predictions["TRIMER"][both])["r2"]
        require(coverage[t] == Counter(range(read(SPLITS / f"{t}.json")["sample_count"])), t + " OOF coverage")
    results = {arm: summary(v) for arm, v in scores.items()}
    for arm, v in results.items():
        v.update(delta_base=v["macro"] - REFERENCE, matched_delta=v["macro"] - results["TRIMER"]["macro"],
                 performance_pass=v["macro"] - REFERENCE >= .010, target_met=v["macro"] >= TARGET)
    pairs = {}
    for a, b in PAIRS:
        pairs[f"{a}-{b}"] = dict(macro=results[a]["macro"] - results[b]["macro"],
                                  folds={t: [x-y for x, y in zip(scores[a][t], scores[b][t])] for t in TASKS})
    return dict(plan=PLAN, revision="r1", reference=REFERENCE, target=TARGET, primary="B_PT",
                arms=results, paired=pairs, fold_metrics=fold_metrics, formal_status="COMPLETE",
                rows=sum(sum(v.values()) for v in coverage.values()) * len(ARMS), independent_review="PENDING")


def markdown(result):
    lines = [f"# {PLAN} / r1", "", "共享开发正式 TEST。全部已冻结单模型各自完成七任务五折。"
             "共用 MID50 同折来源与 FT seed 42。各任务报告五折均值和样本标准差，七任务等权。", "",
             "|模型|macro R²|Δ历史 BASE|Δ匹配 Trimer|≥0.805|Δ≥0.010|", "|---|---:|---:|---:|---|---|"]
    for a, v in result["arms"].items():
        lines.append(f"|{a}|{v['macro']:.3f}|{v['delta_base']:+.3f}|{v['matched_delta']:+.3f}|"
                     f"{v['target_met']}|{v['performance_pass']}|")
    for a, v in result["arms"].items():
        lines.extend(["", f"## {a}", "", "|任务|项目 R²|论文最佳 R²|项目−论文|论文模型|", "|---|---:|---:|---:|---|"])
        for t, (mu, sd) in PAPER.items():
            row = v["tasks"][t]
            model = "Periodic-TDL (+Chem, +RC)" if t in ("egb", "egc") else "Periodic-TDL"
            lines.append(f"|{t}|{row['mean']:.3f}±{row['std']:.3f}|{mu:.3f}±{sd:.3f}|"
                         f"{row['mean']-mu:+.3f}|{model}|")
    lines.extend(["", "论文数字为各任务最佳配置包络。论文实际 TEST 清单及训练 seed 等价性未核实。"
                  "本轮只检验有限 Trimer 预训练来源的下游替换，纯周期预训练、跨 seed 稳定性与独立验收另计。",
                  "逐行预测见各 TEST 作业 predictions.npz。完整精度的配对差、几何覆盖与各折结果见 results.json。"])
    return "\n".join(lines) + "\n"
