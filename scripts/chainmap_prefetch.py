"""Read-only sequential cache hint for the PI1M LMDB. No experiment calls."""
import os
from pathlib import Path
import sys
import time
from scripts.chainmap_common import (PI,ROOT,OUT,PLAN,CACHE,ADMIT,headroom,host,iso,
        protected,read_json,require,write,append,sha256)

MIB=2**20
# The first 59 GiB were already resident. This hint is local to a read-only fd.
SOURCE=PI/'data.lmdb/data.mdb'


def active():
    record=read_json(OUT/'status.json')
    return (record['revision']=='r1-01' and record['pid']==1635567 and
            record['status']=='RUNNING' and 'r1-01--prepare' in record['active']
            and b'scripts.chainmap_control' in Path('/proc/1635567/cmdline').read_bytes()
            and time.time()<ADMIT and not (OUT/'STOP').exists())


if __name__=='__main__':
    protected()
    require(not os.environ['CUDA_VISIBLE_DEVICES'] and active() and SOURCE.stat().st_size==124616347648,
            'wrong running preparation')
    start=59*1024*MIB
    dest=OUT/'read_hint2'
    dest.mkdir()
    (dest/'source.py').write_bytes(Path(__file__).read_bytes())
    rec=dict(plan=PLAN,revision='r1-01-io2',pid=os.getpid(),started=time.time(),utc=iso(),cpu=1,device=None,
        command=sys.argv,interpreter=sys.executable,cwd=str(ROOT),pane=os.environ['TMUX_PANE'],
        companion=1635581,controller=1635567,source=str(SOURCE),source_size=SOURCE.stat().st_size,start=start,
        code=sha256(Path(__file__)),peak_MiB_s=128,model_calls=0)
    write(dest/'start.json',rec)
    pos=start
    last=0.
    with SOURCE.open('rb',buffering=0) as f:
        size=os.fstat(f.fileno()).st_size
        while pos<size and active():
            snap=host()
            admit=headroom(snap)
            if time.monotonic()-last>10:
                progress=read_json(CACHE/'progress.json')
                append(dest/'events.jsonl',dict(t=iso(),pos=pos,host=snap,admit=admit,completed=progress['completed']))
                last=time.monotonic()
            if not admit:
                time.sleep(.25)
                continue
            limit=min(pos+16*MIB,size)
            while pos<limit:
                length=min(128*1024,limit-pos)
                os.posix_fadvise(f.fileno(),pos,length,os.POSIX_FADV_WILLNEED)
                pos+=length
                time.sleep(1./1024)
    write(dest/'end.json',dict(utc=iso(),ended=time.time(),until=pos,hinted=pos-start,model_calls=0))
    print(iso(),pos-start,'advised bytes',flush=True)
