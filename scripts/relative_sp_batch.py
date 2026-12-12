"""Bounded low-priority single points, with an explicit per-key receipt."""
import json
import os
import sys
import time
from pathlib import Path

from scripts.relative_physics import sp


def available():
    def pressure(name):
        line = Path('/proc/pressure/'+name).read_text().splitlines()[-1]
        return float(line.split()[1].split('=')[1])
    mem = next(int(l.split()[1]) for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:'))/2**20
    cpu = os.getloadavg()[0]/len(os.sched_getaffinity(0))
    io, ram = pressure('io'),pressure('memory')
    if mem<48 or cpu>.75 or io>5 or ram>1:
        return 0
    if mem<72 or cpu>.60 or io>2 or ram>.5:
        return 2
    return 8


def guard(root, rank):
    while True:
        if (root/'QUOTA_STOP').exists():
            raise SystemExit(130)
        if not (root/'PAUSE').exists() and rank<available():
            return
        time.sleep(2)


def run(root,rank):
    folder = root/'physics'
    rows = json.loads((folder/'all_atoms/index.json').read_text())
    pilot = json.loads((folder/'pilot.json').read_text())
    if len(pilot)!=32 or len(rows)!=3646 or set(pilot)!=set(sorted(rows)[:32]):
        raise ValueError('pilot manifest')
    todo = sorted(set(rows)-set(pilot), key=lambda k:(-rows[k][0],k))
    receipts = root/'physics'/f'part{rank}.jsonl'
    with receipts.open('x') as f:
        for k in todo[rank::8]:
            guard(root,rank)
            now = time.time()
            value,reason = sp(folder/'all_atoms'/(k+'.npz'),rows[k][1])
            item = dict(k=k,values=value,missing=reason,started=now,seconds=time.time()-now)
            print(json.dumps(item,allow_nan=False),file=f,flush=True)


def collect(root):
    folder = root/'physics'
    data = json.loads((folder/'pilot.json').read_text())
    for i in range(8):
        if (folder/f'part{i}.exit').read_text().strip()!='0':
            raise ValueError('worker failed')
        for line in (folder/f'part{i}.jsonl').read_text().splitlines():
            item = json.loads(line)
            k = item.pop('k')
            if k in data:
                raise ValueError('duplicate point')
            data[k] = item
    if set(data)!=set(json.loads((folder/'all_atoms/index.json').read_text())):
        raise ValueError('incomplete points')
    with (folder/'points.json').open('x') as f:
        json.dump(data,f,allow_nan=False,sort_keys=True)
    print('usable',sum(v['missing'] is None for v in data.values()),'total',len(data))


if __name__=='__main__':
    if sys.argv[2]=='collect':
        collect(Path(sys.argv[1]))
    else:
        run(Path(sys.argv[1]),int(sys.argv[2]))
