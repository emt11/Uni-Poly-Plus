"""Materialize label-free periodic cells by exact normalized repeat-unit identity."""
import argparse
from collections import Counter
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import threading
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BASE = ROOT / "results/ua3d_periodic_cell_20261121/r1"
LABEL_FREE_ROWS = ROOT / "artifacts/ua3d_pcgr_sources_20261111/r1/inputs/rows.json"
SCHEMA = "periodic_cell_geometry_v1"
ARMS = ("OPEN", "A", "B")


def save_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(temp, path)


def inspect_cell(cell, arm):
    if not isinstance(cell["geometry_valid"], (bool, np.bool_)):
        raise ValueError("Geometry validity type")
    if not cell["geometry_valid"]:
        if not cell.get("reason"):
            raise ValueError("Missing geometry reason")
        return
    xyz, bonds = cell["xyz"], cell["bonds"]
    n, e = len(xyz), len(bonds)
    if n == 0 or e == 0 or xyz.shape != (n, 3) or bonds.shape != (e, 3):
        raise ValueError("Invalid periodic cell size")
    if bonds.dtype.kind not in "iu" or np.any(bonds[:, :2] < 0) or np.any(bonds[:, :2] >= n):
        raise ValueError("Invalid bond endpoints")
    for key, shape in (("atomic_number", (n,)), ("base_atom", (n,)), ("bond_type", (e,)),
                       ("rotation", (3, 3)), ("translation", (3,)),
                       ("torsion", (e, 2)), ("transport", (e, 2))):
        if np.shape(cell[key]) != shape:
            raise ValueError(f"Invalid {key} shape")
    if not np.isin(bonds[:, 2], [-1, 0, 1]).all():
        raise ValueError("Invalid periodic bond shift")
    if (arm == "OPEN") != bool(np.all(bonds[:, 2] == 0)):
        raise ValueError("Open or periodic seam mismatch")
    for key, value in cell.items():
        if isinstance(value, np.ndarray) and (value.dtype.kind == "O" or
                                               (value.dtype.kind == "f" and not np.isfinite(value).all())):
            raise FloatingPointError(f"Invalid array {key}")
    rot = np.asarray(cell["rotation"])
    if not np.allclose(rot.T @ rot, np.eye(3), atol=2e-5) or abs(np.linalg.det(rot) - 1) > 2e-5:
        raise ValueError("Image transform is not a proper rotation")
    if arm == "A" and not np.allclose(rot, np.eye(3), atol=1e-6):
        raise ValueError("Translation-only arm has non-identity rotation")


class CellStore:
    def __init__(self, path):
        self.root = Path(path)
        manifest = json.loads((self.root / "complete.json").read_text())
        if manifest["status"] != "COMPLETE" or manifest["schema"] != SCHEMA:
            raise ValueError("Geometry preparation not qualified")
        identities = json.loads((self.root / "identities.json").read_text())
        self.lookup = {s: i for i, s in enumerate(identities)}
        if len(self.lookup) != manifest["structures"] or len(self.lookup) != len(identities):
            raise ValueError("Geometry lookup mismatch")

    def get(self, smiles, arm):
        arm = "B" if arm in ("B_DIH", "B_PT") else arm
        if arm not in ARMS:
            raise ValueError(f"Unknown geometry arm {arm}")
        with np.load(self.root / "structures" / f"{self.lookup[smiles]:05d}.npz",
                     allow_pickle=False) as pack:
            if pack["smiles"].item() != smiles:
                raise ValueError("Geometry structure join mismatch")
            prefix = arm + "__"
            result = {}
            for key in pack.files:
                if key.startswith(prefix):
                    x = pack[key]
                    result[key[len(prefix):]] = x.item() if x.ndim == 0 else x
        inspect_cell(result, arm)
        return result


def compute(item):
    from scripts.periodic_cell_geometry import generate_cells
    i, smiles, root = item
    try:
        cells = generate_cells(smiles)
    except Exception as exc:
        raise RuntimeError(f"Geometry worker failed for identity {i}: {smiles}") from exc
    if set(cells) != set(ARMS):
        raise ValueError("Geometry arm identity")
    out = {"smiles": smiles}
    reasons = {}
    for arm, cell in cells.items():
        inspect_cell(cell, arm)
        for key, value in cell.items():
            if isinstance(value, dict):
                value = json.dumps(value, allow_nan=False)
            x = np.asarray(value)
            if x.dtype.kind == "O":
                raise ValueError(f"Unsupported geometry field: {key}")
            out[arm + "__" + key] = x
        reasons[arm] = str(cell.get("reason") or "valid") if not cell["geometry_valid"] else "valid"
    with (root / "structures" / f"{i:05d}.npz").open("xb") as f:
        np.savez(f, **out)
    return reasons


def prepare(root, workers):
    from scripts import periodic_cell_geometry
    if not 1 <= workers <= 32:
        raise ValueError("CPU pool outside registration")
    rows = json.loads(LABEL_FREE_ROWS.read_text())
    identities = sorted({r["smiles"] for grp in rows.values() for r in grp})
    count = sum(map(len, rows.values()))
    if len(identities) != 3654 or count != 5875 or any(
        r["task"] != t or j != r["row"] or not r["key"]
        for t, grp in rows.items() for j, r in enumerate(grp)
    ):
        raise ValueError("Frozen geometry input membership")
    root.mkdir(parents=True, exist_ok=False)
    (root / "structures").mkdir()
    shutil.copyfile(periodic_cell_geometry.__file__, root / "generator_snapshot.py")
    shutil.copyfile(__file__, root / "prepare_snapshot.py")
    save_json(root / "identities.json", identities)
    counts = {arm: Counter() for arm in ARMS}
    start = time.time()
    lock = (root / "writer.lock").open("x")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    save_json(root / "start.json", dict(start=start, pid=os.getpid(), cwd=os.getcwd(),
                                       argv=sys.argv, executable=sys.executable, workers=workers,
                                       input=str(LABEL_FREE_ROWS), env={k: os.getenv(k) for k in
                                       ("CUDA_VISIBLE_DEVICES","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS")}))
    from scripts.run_base_countprior import sample
    sample(root, "geometry")
    end_monitor = threading.Event()

    def monitor():
        import _thread
        while not end_monitor.wait(15):
            try:
                sample(root, "geometry")
            except Exception:
                save_json(root / "guard_failure.json", {"detail":traceback.format_exc(), "time":time.time()})
                _thread.interrupt_main()
                return

    try:
        ctx = multiprocessing.get_context("fork")
        with ctx.Pool(processes=workers) as pool:
            # Fork the workers before starting a monitoring thread.
            watcher = threading.Thread(target=monitor, daemon=True)
            watcher.start()
            tasks = ((i, s, root) for i, s in enumerate(identities))
            for done, flags in enumerate(pool.imap_unordered(compute, tasks, chunksize=1), 1):
                for arm, reason in flags.items():
                    counts[arm][reason] += 1
                if done == 1 or done % 25 == 0 or done == len(identities):
                    save_json(root / "progress.json", dict(processed=done, total=len(identities),
                                                           elapsed=time.time()-start, reasons=counts))
        if any(cnt["valid"] == 0 for cnt in counts.values()):
            raise ValueError("No valid geometry in an entire arm")
        coverage = {arm: {} for arm in ARMS}
        for task, grp in rows.items():
            for arm in ARMS:
                coverage[arm][task] = Counter()
        validity = {}
        for i, smiles in enumerate(identities):
            with np.load(root / "structures" / f"{i:05d}.npz", allow_pickle=False) as pack:
                if pack["smiles"].item() != smiles:
                    raise ValueError("Persisted geometry identity")
                validity[smiles] = {a:bool(pack[a+"__geometry_valid"]) for a in ARMS}
        for task, grp in rows.items():
            for row in grp:
                for arm in ARMS:
                    key = f"old_{int(row['available'])}_new_{int(validity[row['smiles']][arm])}"
                    coverage[arm][task][key] += 1
        save_json(root / "complete.json", dict(schema=SCHEMA, status="COMPLETE", start=start,
                  ended=time.time(), structures=len(identities), sample_rows=count,
                  label_reads=0, old_coordinate_reads=0, reasons=counts, coverage=coverage))
    except BaseException:
        save_json(root / "failure.json", dict(ended=time.time(),traceback=traceback.format_exc()))
        raise
    finally:
        end_monitor.set()
        lock.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--geometry", type=Path, default=BASE/"geometry")
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    prepare(args.geometry, args.workers)
