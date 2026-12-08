"""Build immutable keyed PT side inputs under a bounded CPU writer."""
from collections import Counter
import concurrent.futures as cf
import fcntl
import multiprocessing as mp
from pathlib import Path
import shutil
import time

import lmdb
import numpy as np

from scripts.opt_prepare_pt import RUN as SHARED,TOTAL,headroom
from scripts.run_ua3d_base_ptmid_r1 import write


def materialize(folder,name,worker,source,limit_gib,*,pending=None,carry=None,workers=3):
    final=folder/(name+'.lmdb')
    if pending is None:
        pending=folder/(name+'.pending')
    if final.exists():
        raise FileExistsError(final)
    shared=next(x for x in (SHARED/'pt_templates',SHARED/'pt_templates.pending') if (x/'registry.json').exists())
    keys=np.load(shared/'keys.npy',mmap_mode='r',allow_pickle=False)
    rows=np.load(shared/'source_rows.npy',mmap_mode='r',allow_pickle=False)
    if len(keys)!=TOTAL or len(rows)!=TOTAL:
        raise ValueError('shared PT index')
    attempt=folder/f'{name}_attempt_{time.time_ns()}'
    attempt.mkdir()
    shutil.copy2(__file__,attempt)
    shutil.copy2(source,attempt)
    with (folder/(name+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        inherited=Counter() if carry is None else Counter(carry(pending,attempt,keys,rows))
        with lmdb.open(str(pending),map_size=limit_gib*2**30,max_readers=128) as env:
            written=env.stat()['entries']
            if carry is not None and sum(inherited.values())!=written:
                raise ValueError('carried side input count differs from working copy')
            if written:
                with env.begin(buffers=True) as txn:
                    todo=[i for i,key in enumerate(keys) if txn.get(key.tobytes()) is None]
                if len(todo)+written!=TOTAL:
                    raise ValueError('unregistered side input')
            else:
                todo=range(TOTAL)
            parts=iter(todo[i:i+32] for i in range(0,len(todo),32))
            pool=cf.ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'))
            done_reading=False
            pending_jobs=set()
            categories=Counter()
            last=0.
            try:
                while pending_jobs or not done_reading:
                    if headroom():
                        while len(pending_jobs)<2*workers and not done_reading:
                            chunk=next(parts,None)
                            if chunk is None:
                                done_reading=True
                            else:
                                pending_jobs.add(pool.submit(worker,[(keys[i].tobytes(),int(rows[i])) for i in chunk]))
                    if not done_reading and not pending_jobs:
                        time.sleep(5)
                    done,pending_jobs=cf.wait(pending_jobs,timeout=5,return_when=cf.FIRST_COMPLETED)
                    for future in done:
                        built=future.result()
                        with env.begin(write=True) as txn:
                            for key,payload,category in built:
                                if not txn.put(key,payload,overwrite=False):
                                    raise ValueError('side input duplicate key')
                                written+=1
                                categories[category]+=1
                    if time.time()-last>=15:
                        write(folder/(name+'_progress.json'),dict(written=written,total=TOTAL,time=time.time(),
                                categories_this_attempt=categories,categories_inherited=inherited))
                        last=time.time()
            finally:
                workers=list(pool._processes.values())
                pool.shutdown(wait=True,cancel_futures=True)
                write(attempt/'workers.json',dict(processes=[dict(pid=w.pid,exit=w.exitcode) for w in workers],
                                                  rows_by_category=categories))
            if env.stat()['entries']!=TOTAL or written!=TOTAL:
                raise ValueError('side input coverage')
            with env.begin(buffers=True) as txn:
                if any(txn.get(k.tobytes()) is None for k in keys):
                    raise ValueError('side input physical keys')
            env.sync()
        pending.rename(final)
        write(folder/(name+'_progress.json'),dict(status='COMPLETE',written=written,total=TOTAL,time=time.time(),
                                                 categories_this_attempt=categories,categories_inherited=inherited,
                                                 categories_total=categories+inherited))
