"""Restore the registered PI1M inputs using only the immutable direct source."""
import concurrent.futures as cf
import fcntl
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sqlite3
import time

import lmdb
import numpy as np

from scripts.run_ua3d_base_ptmid_r1 import write
from src.dataset import ua3d_pcgr_recovery_r1 as builder
from src.dataset.ua2d_fast_pretrain import decode_template

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'results/ua3d_optimization_20261124/shared_pt/r1'
SOURCE = ROOT/'data/processed/mcl_ph_r4_20260930/pi1m_direct_01.staging'
REGISTRY = ROOT/'data/processed/mcl_ph_next_20260929/pi1m_geometry_full.staging/rows.sqlite'
TOTAL = 910756
WORKERS = 3


def registry():
    with sqlite3.connect(REGISTRY.as_uri()+'?mode=ro', uri=True) as db:
        statuses = dict(db.execute('SELECT sample_key, final_status FROM rows'))
    pool, excluded = [], []
    last = -1
    with (SOURCE/'records.jsonl').open() as raw:
        for line in raw:
            item = json.loads(line)
            if item['pretrain_role'] != 'train':
                continue
            row, key = item['source_index'], item['sample_key']
            if row <= last:
                raise ValueError('source row order')
            last = row
            state = statuses[key]
            if state == 'PASS':
                pool.append(dict(source_index=row, key=key, smiles=item['normalized_smiles'], available=True))
            else:
                excluded.append(dict(source_index=row, key=key, status=state))
    if (len(pool), len(excluded), len({item['key'] for item in pool})) != (TOTAL, 635, TOTAL):
        raise ValueError('PT membership differs from the registered pool')
    return pool, excluded


def headroom():
    free = shutil.disk_usage(RUN).free
    if free < 32*2**30:
        raise OSError('less than 32 GiB of filesystem space')
    available_kib = int(next(s for s in Path('/proc/meminfo').read_text().splitlines()
                             if s.startswith('MemAvailable')).split()[1])
    pressure = Path('/proc/pressure/io').read_text().splitlines()[-1].split()
    full = float(next(k for k in pressure if k.startswith('avg10=')).split('=')[1])
    return available_kib >= 32*2**20 and full < 10 and os.getloadavg()[0] < .8 * len(os.sched_getaffinity(0))


def run():
    final = RUN/'pt_templates'
    pending = RUN/'pt_templates.pending'
    if final.exists():
        raise FileExistsError(final)
    pending.mkdir(exist_ok=True)
    pool, excluded = registry()
    keys = np.array([bytes.fromhex(e['key']) for e in pool], dtype='V32')
    rows = np.array([e['source_index'] for e in pool], dtype=np.int64)
    for name, values in [('keys', keys), ('source_rows', rows)]:
        path = pending/(name+'.npy')
        if path.exists():
            if not np.array_equal(values, np.load(path, allow_pickle=False)):
                raise ValueError(name+' differs from previous attempt')
        else:
            np.save(path, values, allow_pickle=False)
    write(pending/'registry.json', dict(raw_train=len(pool)+len(excluded), eligible=TOTAL, excluded=excluded,
                                        order='source_index ascending; existing PASS only', source=str(SOURCE)))
    context = mp.get_context('spawn')
    counts = context.Array('q', 2)
    attempt = RUN/f'prepare_{time.time_ns()}'
    attempt.mkdir()
    shutil.copy2(__file__, attempt)
    started = time.time()
    with lmdb.open(str(pending/'templates.lmdb'), map_size=128*2**30, max_readers=128) as env:
        before = written = env.stat()['entries']
        if before:
            with env.begin() as txn:
                pool = [e for e in pool if txn.get(bytes.fromhex(e['key'])) is None]
            if len(pool)+before != TOTAL:
                raise ValueError('unregistered LMDB keys')
        chunks = iter(pool[i:i+32] for i in range(0,len(pool),32))
        exhausted = False
        active = set()
        last = 0.
        executor = cf.ProcessPoolExecutor(max_workers=WORKERS, mp_context=context,
                                          initializer=builder.build_initializer, initargs=(str(SOURCE),counts))
        try:
            while active or not exhausted:
                if headroom():
                    while len(active) < 2*WORKERS and not exhausted:
                        part = next(chunks, None)
                        if part is None:
                            exhausted = True
                        else:
                            active.add(executor.submit(builder.build_chunk, part, 'pt'))
                if not active and not exhausted:
                    time.sleep(5)
                done, active = cf.wait(active, timeout=5, return_when=cf.FIRST_COMPLETED)
                for job in done:
                    with env.begin(write=True) as txn:
                        for entry, payload, _ in job.result():
                            if not txn.put(bytes.fromhex(entry['key']),payload,overwrite=False):
                                raise ValueError('duplicate PT key')
                            written += 1
                if time.time()-last >= 10 or written == TOTAL:
                    write(RUN/'progress.json',dict(time=time.time(), started=started, completed=written,
                                                   total=TOTAL, prepared_this_attempt=counts[1], before=before,
                                                   active_cpu_chunks=len(active), training_updates=0))
                    last=time.time()
        finally:
            workers = list(executor._processes.values())
            executor.shutdown(wait=True, cancel_futures=True)
            write(attempt/'workers.json',dict(workers=[dict(pid=p.pid,exit=p.exitcode) for p in workers],
                                              fp_attempts=counts[0], template_attempts=counts[1]))
        if (written, env.stat()['entries'], counts[0], counts[1]) != (TOTAL, TOTAL, TOTAL-before, TOTAL-before):
            raise ValueError('materialization budget and inventory mismatch')
        with env.begin() as txn:
            for i, raw_key in enumerate(keys):
                key = raw_key.tobytes()
                payload = txn.get(key)
                if payload is None:
                    raise ValueError('missing physical template')
                if i % 4096 == 0 or i == TOTAL-1:
                    item = decode_template(payload)
                    if (item['sample_key'] != key or item['source_row'] != rows[i]
                            or not item['clean'].geometry_valid or item['fp_bits'].numel() != 256):
                        raise ValueError('decoded PT identity or schema')
        env.sync()
    write(pending/'metadata.json',dict(status='COMPLETE', plan='UA3D-OPT-12-20261124', records=TOTAL,
                                      schema='ua3d-pcgr-recovery-pt-input-r1', geometry_available=TOTAL,
                                      geometry_missing=0, labels_cached=False, new_coordinates=0,
                                      historical_binary_equivalence_verified=False, source=str(SOURCE),
                                      physical_keys_verified=TOTAL, finished=time.time()))
    pending.rename(final)


if __name__ == '__main__':
    with (RUN/'writer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
