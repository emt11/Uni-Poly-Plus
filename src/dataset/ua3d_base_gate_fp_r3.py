"""SCRATCH3 PT stream with worker-local LMDB map lifetimes."""
import json
import os
import time
from pathlib import Path

import lmdb
import torch

from src.dataset.ua3d_base_scratch3_r1 import PTData

INTERVAL = 64
ROLLUP = ('Pss', 'Pss_Anon', 'Pss_File', 'Pss_Shmem', 'SwapPss')
PIN = ('VmLck', 'VmPin')


def _proc_kib(path, fields):
    values = {}
    names = {field + ':' for field in fields}
    for line in path.read_text().splitlines():
        key, _, tail = line.partition(':')
        if key + ':' in names:
            values[key] = int(tail.split()[0])
    if not all(field in values for field in fields):
        raise ValueError(f'incomplete memory accounting in {path}')
    return {key + '_bytes': value * 1024 for key, value in values.items()}


def process_memory(pid):
    proc = Path(f'/proc/{pid}')
    return dict(pid=pid, **_proc_kib(proc/'smaps_rollup', ROLLUP),
                **_proc_kib(proc/'status', PIN))


def mapping_memory(pid, data_mdb):
    """Sum only the concrete read-only LMDB data mapping in this worker."""
    record = dict(mappings=0, pss_bytes=0)
    selected = False
    with Path(f'/proc/{pid}/smaps').open() as smaps:
        for line in smaps:
            if line[0] in '0123456789abcdef' and '-' in line.split(maxsplit=1)[0]:
                parts = line.strip().split(maxsplit=5)
                selected = len(parts) == 6 and parts[5] == data_mdb
                record['mappings'] += int(selected)
            elif selected and line.startswith('Pss:'):
                record['pss_bytes'] += int(line.split()[1]) * 1024
    return record


class BoundedPTData(PTData):
    def __init__(self, root, prepared, telemetry, *, profile=False):
        super().__init__(root, prepared)
        self.telemetry = Path(telemetry)
        self.profile = profile
        self.source_micros = 0
        self.data_mdb = str((self.root/'templates.lmdb/data.mdb').resolve())

    def record(self, worker, index, phase, **extra):
        event = dict(worker=worker, micro_index=int(index), source_micros=self.source_micros,
                     phase=phase, time_unix=time.time(), **process_memory(os.getpid()), **extra)
        with (self.telemetry/f'worker{worker}.jsonl').open('a') as stream:
            stream.write(json.dumps(event, allow_nan=False) + '\n')

    def __getitem__(self, index):
        info = torch.utils.data.get_worker_info()
        if info is None:
            raise RuntimeError('bounded stream requires production loader workers')
        if self.source_micros and self.source_micros % INTERVAL == 0:
            before = mapping_memory(os.getpid(), self.data_mdb)
            self.env.close()
            self.env = None
            cleared = mapping_memory(os.getpid(), self.data_mdb)
            self.env = lmdb.open(str(self.root/'templates.lmdb'), readonly=True, lock=False,
                                 readahead=False, max_readers=128)
            reopened = mapping_memory(os.getpid(), self.data_mdb)
            self.record(info.id, index, 'reopen', before=before, cleared=cleared, reopened=reopened)
        value = super().__getitem__(index)
        self.source_micros += 1
        if self.profile and self.source_micros % 16 == 0:
            self.record(info.id, index, 'yield', mapped=mapping_memory(os.getpid(), self.data_mdb))
        return value
