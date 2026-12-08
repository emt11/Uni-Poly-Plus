"""Prepare fold-independent, label-free local periodic descriptors."""
import argparse
from collections import Counter
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/ua3d_periodic_opt_20261123/r1"
ROWS = ROOT / "artifacts/ua3d_pcgr_sources_20261111/r1/inputs/rows.json"
SCHEMA = "periodic_opt_features_v1"
WIDTH = dict(DIST2=256, PATH2=256, DIST4=256, PATH4=256, REPEAT=128, MEAN=128, DIST3=128)


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")
    temp.replace(path)


def validate(rec, smi):
    if rec["smiles"] != smi or not str(rec["schema"]):
        raise ValueError("feature identity")
    k = rec["valid_conformers"]
    if k not in range(4) or bool(rec["geometry_available"]) != (k >= 2):
        raise ValueError("conformer identity or coverage")
    n = len(rec["PATH4"])
    if n < 1:
        raise ValueError("no local atoms")
    for field, d in WIDTH.items():
        v = rec[field]
        if v.shape != (n, d) or v.dtype != np.float32 or not np.isfinite(v).all():
            raise ValueError(f"{field} schema")
    if any(np.any(rec[f][:,64:]) for f in ("REPEAT","MEAN")) or not np.array_equal(rec["MEAN"][:,:64],rec["DIST3"][:,:64]):
        raise ValueError("unequal geometry control")
    if not rec["geometry_available"] and any(np.any(rec[f]) for f in ("REPEAT","MEAN","DIST3")):
        raise ValueError("unavailable additional geometry not masked")


class FeatureStore:
    def __init__(self, path):
        self.root = Path(path)
        self.manifest = json.loads((self.root/"complete.json").read_text())
        if self.manifest["schema"] != SCHEMA or self.manifest["status"] != "COMPLETE":
            raise ValueError("feature cache incomplete")
        ids = json.loads((self.root/"identities.json").read_text())
        self.lookup = {s:i for i,s in enumerate(ids)}
        if len(ids) != len(self.lookup) or len(ids) != self.manifest["structures"]:
            raise ValueError("feature cache identities")

    def get(self, smiles):
        with np.load(self.root/"structures"/f"{self.lookup[smiles]:05d}.npz",allow_pickle=False) as p:
            r = {}
            for f in ("smiles","schema","geometry_available","valid_conformers",*WIDTH):
                x = p[f]
                r[f] = x.item() if x.ndim == 0 else x
        validate(r, smiles)
        return r


def compute(item):
    from scripts.periodic_opt_features import build_features
    i,smi,folder = item
    try:
        r = build_features(smi)
        validate(r, smi)
        packed = {f:(json.dumps(v,allow_nan=False) if isinstance(v,dict) else v) for f,v in r.items()}
        dest = folder/"structures"/f"{i:05d}.npz"
        with dest.open("xb") as stream:
            np.savez_compressed(stream,**packed)
        return i, int(r["valid_conformers"])
    except BaseException as exc:
        raise RuntimeError(f"periodic feature structure {i} {smi}") from exc


def prepare(folder,workers):
    from scripts import periodic_opt_features
    from scripts.run_base_countprior import sample
    if not 1 <= workers <= 24:
        raise ValueError("CPU workers")
    start = time.time()
    rows = json.loads(ROWS.read_text())
    ids = sorted({r["smiles"] for grp in rows.values() for r in grp})
    if (len(ids) != 3654 or sum(map(len,rows.values())) != 5875 or
        any(r["task"]!=task or r["row"]!=i or not r["key"] for task,g in rows.items() for i,r in enumerate(g))):
        raise ValueError("source membership")
    folder.mkdir(parents=True,exist_ok=False)
    (folder/"structures").mkdir()
    with (folder/"prepare.lock").open("x") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write_json(folder/"start.json",dict(start=start,argv=sys.argv,pid=os.getpid(),cwd=os.getcwd(),input=str(ROWS),workers=workers))
        write_json(folder/"identities.json",ids)
        shutil.copy2(__file__,folder/"prepare_snapshot.py")
        shutil.copy2(periodic_opt_features.__file__,folder/"feature_snapshot.py")
        kvals={}
        counts=Counter()
        try:
            sample(folder,"periodic_features")
            ctx=multiprocessing.get_context("fork")
            with ctx.Pool(workers) as pool:
                jobs=pool.imap_unordered(compute,((i,s,folder) for i,s in enumerate(ids)),chunksize=1)
                last=0.
                while len(kvals)<len(ids):
                    now=time.time()
                    if now-last>=15:
                        sample(folder,"periodic_features")
                        write_json(folder/"progress.json",dict(processed=len(kvals),total=len(ids),conformers=counts,elapsed=now-start))
                        last=now
                    try:
                        i,k=jobs.next(timeout=3)
                    except multiprocessing.TimeoutError:
                        continue
                    if i in kvals:
                        raise ValueError("duplicate preparation output")
                    kvals[i]=k
                    counts[k]+=1
            lookup = {s:kvals[i] for i,s in enumerate(ids)}
            coverage={}
            for t,grp in rows.items():
                coverage[t]=dict(Counter(f"native_{int(r['available'])}_extra_{int(lookup[r['smiles']]>=2)}" for r in grp))
            meta=dict(schema=SCHEMA,status="COMPLETE",structures=len(ids),sample_rows=5875,start=start,ended=time.time(),
                      sampled_conformer_slots=len(ids)*3,valid_conformers=counts,coverage=coverage,label_reads=0)
            write_json(folder/"progress.json",dict(processed=len(ids),total=len(ids),conformers=counts))
            write_json(folder/"complete.json",meta)
        except BaseException:
            write_json(folder/"failure.json",dict(time=time.time(),traceback=traceback.format_exc(),completed=len(kvals)))
            raise


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--geometry", type=Path, default=OUT/"features")
    parser.add_argument("--workers", type=int, default=24)
    options=parser.parse_args()
    prepare(options.geometry.resolve(),options.workers)
