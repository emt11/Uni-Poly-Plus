"""Recover the registered downstream tensors from frozen structures, without labels."""
import concurrent.futures as cf
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import lmdb
import numpy as np

from src.dataset import ua3d_pcgr_recovery_r1 as builder

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/ua3d_path_degree_20261124/r1"
SOURCE = ROOT / "data/processed/mcl_ph_r4_20260930/downstream_direct_01.staging"
FP_ARCHIVE = ROOT / "results/ua3d_base_fpres_20261120/r1/formal"
CYCLE = "UA3D-PATH-DEGREE-20261124-01"


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def inventory():
    rows, archived_fp = {}, {}
    for task, count in builder.COUNTS.items():
        entries = []
        with (SOURCE / f"{task}.jsonl").open() as stream:
            for line in stream:
                raw = json.loads(line)
                row = raw["original_row"]
                available = raw["geometry_status"] == "PASS"
                if row != len(entries) or available != (row not in builder.MISSING[task]):
                    raise ValueError("historical row or geometry membership mismatch")
                entries.append(dict(task=task, row=row, key=raw["sample_key"],
                                    smiles=raw["normalized_smiles"], available=available,
                                    cache_key=f"{task}:{row}"))
        if len(entries) != count:
            raise ValueError("incomplete task inventory")
        rows[task] = entries
        for fold in range(5):
            # NPZ reads individual named members. No prediction or label array is accessed.
            with np.load(FP_ARCHIVE / task / f"fold{fold}/predictions.npz", allow_pickle=False) as archive:
                indices, keys = archive["indices"], archive["sample_keys"]
                bits, valid = archive["query_bits_packed"], archive["availability"]
                if bits.shape != (len(indices), 256) or bits.dtype != np.uint8:
                    raise ValueError("historical FP schema")
                for i, key, fp, avail in zip(indices, keys, bits, valid, strict=True):
                    e = entries[int(i)]
                    if str(key) != e["key"] or (task, int(i)) in archived_fp:
                        raise ValueError("historical FP identity")
                    if list(avail) != [True, e["available"], True]:
                        raise ValueError("historical availability mismatch")
                    archived_fp[task, int(i)] = fp.tobytes()
    if len(archived_fp) != 5875:
        raise ValueError("historical FP coverage")
    return rows, archived_fp


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("input build must be CPU-only")
    pending = RUN / f"inputs.preparing.{os.getpid()}"
    final = RUN / "inputs"
    if final.exists():
        raise FileExistsError(final)
    pending.mkdir(parents=True, exist_ok=False)
    rows, archived = inventory()
    entries = [e for task in rows.values() for e in task]
    write_json(pending / "rows.json", rows)
    context = mp.get_context("spawn")
    counts = context.Array("q", 2)
    chunks = iter(entries[i:i+16] for i in range(0, len(entries), 16))
    with lmdb.open(str(pending / "graphs.lmdb"), map_size=16 * 1024**3, max_readers=128) as env:
        with cf.ProcessPoolExecutor(max_workers=5, mp_context=context, initializer=builder.build_initializer,
                                    initargs=(str(SOURCE), counts)) as pool:
            active = set()
            total = 0
            while True:
                while len(active) < 10:
                    chunk = next(chunks, None)
                    if chunk is None:
                        break
                    active.add(pool.submit(builder.build_chunk, chunk, "down"))
                if not active:
                    break
                done, active = cf.wait(active, return_when=cf.FIRST_COMPLETED)
                for job in done:
                    with env.begin(write=True) as txn:
                        for e, payload, bits in job.result():
                            if archived[e["task"], e["row"]] != bits:
                                raise ValueError(f"historical Morgan bits differ for {e['cache_key']}")
                            if not txn.put(e["cache_key"].encode(), payload, overwrite=False):
                                raise ValueError("duplicate LMDB key")
                            total += 1
                write_json(pending / "progress.json", dict(written=total, time=time.time()))
        if total != 5875 or env.stat()["entries"] != total or list(counts[:]) != [total, total]:
            raise ValueError("input generation count")
        env.sync()
    meta = dict(plan=builder.PLAN, restored_for=CYCLE, source=str(SOURCE), builder="src.dataset.ua3d_pcgr_recovery_r1.build_chunk",
                schema=builder.raw.CACHE_SCHEMA, status="COMPLETE", records=total, geometry_available=5860,
                geometry_missing=15, labels_cached=False, new_coordinates=0, fp_bytes_matched_rows=total,
                prior_cache_binary_comparison=False, started_by_pid=os.getpid())
    write_json(pending / "metadata.json", meta)
    cache = builder.InputCache(pending)
    try:
        for e in entries:
            sample = cache.get(e["task"], e["row"], e["key"], e["smiles"])
            if (sample["three_d"] is not None) != e["available"] or sample["two_d"].mips_x.shape[1] != 137:
                raise ValueError("physical graph schema mismatch")
            if np.packbits(sample["fp"].numpy().astype(np.uint8), bitorder="little").tobytes() != archived[e["task"], e["row"]]:
                raise ValueError("decoded FP mismatch")
            cache.memory.clear()
    finally:
        cache.close()
    meta.update(decoded_rows=total, finished=time.time())
    write_json(pending / "metadata.json", meta)
    pending.rename(final)
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
