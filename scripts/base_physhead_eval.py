"""Fit and evaluate a single network with frozen BASE encoders and one physical readout."""
import argparse
from collections import Counter
import copy
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import base_modal_features as modal
from scripts.run_ua3d_base_ptmid_r1 import read, write
from src.dataset import ua3d_base_scratch3_r1 as data
from src.dataset.ua2d_a020_fp_fusion import source_rows
from src.modules import ua3d_base_ptmid_r1 as base
from src.modules.ua3d_stability import versions
from src.training.ua2d_a020_fp_fusion import transform
from src.training.ua2d_p10k_nofp_align import metrics
from src.training.ua3m_paperfuse import summary

PLAN = "UA3D-BASE-PHYSHEAD-20261121-01"
OUT = ROOT / "results/ua3d_base_physhead_20261121/r1"
INPUTS = modal.INPUTS
SOURCE = ROOT / INPUTS["source_downstream"]
SPLIT = ROOT / INPUTS["source_split"]
CACHE = ROOT / INPUTS["readonly_downstream_cache"]
PARENT = ROOT / INPUTS["parent"]
TASKS = ("eea", "egb", "egc", "ei", "eps", "nc", "xc")
REFERENCE = 0.804675462276949
TARGET = 0.805
SCHEMA = "ua3d-base-physhead-best-r1"
PAPER = dict(eea=(.934,.013), egb=(.923,.009), egc=(.911,.008), ei=(.839,.018),
             eps=(.787,.033), nc=(.856,.032), xc=(.423,.102))


def units():
    return ((t, f) for t in TASKS for f in range(5))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def split_for(task, fold):
    manifest = read(SPLIT / f"{task}.json")
    split = manifest["folds"][fold]
    parts = [split[f"{role}_indices"] for role in ("train", "validation", "test")]
    require(manifest["task"] == task and split["fold"] == fold and manifest["validation_is_test"] is False
            and sorted(row for part in parts for row in part) == list(range(manifest["sample_count"])),
            "Fold membership")
    return split


def directory(phase, task, fold):
    return OUT / phase / task / f"fold{fold}"


def seed_all():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)


def gpu_policy(phase):
    policy = modal.initialize()
    write(OUT / f"{phase}_numerical.json", dict(policy=policy, versions=versions(), seed=42, workers=0,
                                                 gpu_uuid=str(torch.cuda.get_device_properties(0).uuid)))


def audit():
    frozen = read(OUT / "frozen.json")
    scores = {task: [] for task in TASKS}
    paired = {task: [] for task in TASKS}
    parents = read(PARENT / "registry/formal.json")
    seen = {task: Counter() for task in TASKS}
    previous_end = frozen["frozen_unix"]
    total = 0
    for task, fold in units():
        unit = frozen["units"][f"{task}/{fold}"]
        folder = directory("formal", task, fold)
        record = read(folder / "metrics.json")
        require(previous_end <= record["started_unix"] <= record["ended_unix"]
                and record["checkpoint"] == unit["path"], "Freeze and inference chronology")
        previous_end = record["ended_unix"]
        rows = sorted(split_for(task, fold)["test_indices"])
        keys, raw_y, smiles = source_rows(task, rows, SOURCE, SPLIT)
        y = transform(transform(raw_y, unit["scaler"]).astype(np.float32), unit["scaler"], True)
        parent_folder = Path(parents[f"MID50/{task}/{fold}"]["folder"])
        with (np.load(folder / "predictions.npz", allow_pickle=False) as p,
              np.load(parent_folder / "predictions.npz", allow_pickle=False) as ctrl):
            require(p["indices"].tolist() == unit["indices"] == rows and p["sample_keys"].tolist() ==
                    unit["sample_keys"] == keys.tolist() and p["smiles"].tolist() == smiles
                    and np.array_equal(p["y_true"], y), "Stored row identity and scaler")
            require(all(np.array_equal(p[k], ctrl[k]) for k in ("indices", "sample_keys", "availability", "y_true")),
                    "Paired MID50 row identity")
            met = metrics(y, p["y_pred"])
            require(met == record["metrics"], "Metric audit")
            paired[task].append(metrics(y, ctrl["y_pred"])["r2"])
        scores[task].append(met["r2"])
        seen[task].update(rows)
        total += len(rows)
    require(total == 5875 and all(seen[t] == Counter(range(read(SPLIT / f"{t}.json")["sample_count"]))
                                  for t in TASKS), "OOF coverage")
    candidate = summary(scores)
    control = summary(paired)
    delta = candidate["macro"] - REFERENCE
    result = dict(plan=PLAN, candidate=candidate, control=control, reference_macro=REFERENCE, delta_base=delta,
                  matched_delta=candidate["macro"] - control["macro"], target=TARGET, target_met=candidate["macro"] >= TARGET,
                  performance_pass=delta >= .010, formal_status="COMPLETE", independent_review="PENDING")
    write(OUT / "results.json", result)
    lines = [f"# {PLAN} / r1", "", f"正式宏平均 R² {candidate['macro']:.3f}，配对 MID50 {control['macro']:.3f}，"
             f"配对差值 {result['matched_delta']:+.3f}，相对指定 BASE {delta:+.3f}。",
             f"目标达到 {result['target_met']}，默认性能通过 {result['performance_pass']}。",
             "", "|任务|模型 mean±std|MID50|论文最佳 mean±std|论文模型|Δ论文|",
             "|---|---:|---:|---:|---|---:|"]
    for task in TASKS:
        v, old = candidate["tasks"][task], control["tasks"][task]
        paper, sd = PAPER[task]
        label = "Periodic-TDL (+Chem, +RC)" if task in ("egb", "egc") else "Periodic-TDL"
        lines.append(f"|{task}|{v['mean']:.3f}±{v['std']:.3f}|{old['mean']:.3f}|{paper:.3f}±{sd:.3f}|"
                     f"{label}|{v['mean'] - paper:+.3f}|")
    lines.extend(["", "七任务各五折，PT/FT seed 42，折间标准差采用 ddof=1。每个测试样本仅使用所属折的整网 BEST。"
                  "论文数值取自 SOTA_RESULT.md 的逐任务最优模型包络。共享开发 TEST；数据及协议等价性尚未验证。"
                  "同 seed 重复与跨 seed 稳定性待验证，独立审查 PENDING。"])
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
