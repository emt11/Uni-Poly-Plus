"""Sequential read-through of the existing PT cache. File data remains reclaimable."""
import ctypes
import mmap
import os
from pathlib import Path
import signal
import time

from scripts.add_response_cache import DB,MB,PAGE,pressure
from scripts.add_response_common import LOG,read_json,require,write
from scripts.add_response_controller import guard


def wait_safe():
    while True:
        guard()
        mem = int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])
        require(mem > 80*2**20,'insufficient host memory for read-through')
        if pressure()<2.:
            return
        time.sleep(1)


def readahead(fd,buf):
    # Probe in small ranges, then request only the cold blocks. Bounded single
    # stream, no data copies retained, read through the file descriptor twice
    # to mark the working set as referenced under page-cache replacement.
    libc = ctypes.CDLL(None,use_errno=True)
    addr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
    storage = bytearray(MB)
    cold = 0
    step = 8*MB
    last = time.monotonic()
    for i in range(0,len(buf),step):
        if i%(64*MB)==0:
            wait_safe()
        length = min(step,len(buf)-i)
        pages=ctypes.create_string_buffer((length+PAGE-1)//PAGE)
        if libc.mincore(ctypes.c_void_p(addr+i),ctypes.c_size_t(length),pages):
            raise OSError(ctypes.get_errno())
        info=pages.raw
        n=info.count(0)*PAGE
        cold += n
        if n:
            for j in range(0,len(info),32):
                if 0 in info[j:j+32]:
                    os.posix_fadvise(fd,i+j*PAGE,min(PAGE*32,length-j*PAGE),os.POSIX_FADV_WILLNEED)
            time.sleep(n/MB/96)
        for pos in range(i,i+length,MB):
            for _ in range(2):
                require(os.preadv(fd,[storage],pos)==min(MB,len(buf)-pos),'short read')
        time.sleep(.004)
        if time.monotonic()-last > 10:
            print('progress GiB',i/MB/1024,'cold MiB',cold/MB,'pressure',pressure(),flush=True)
            last=time.monotonic()
    return cold


def main():
    workers=read_json(LOG/'r3_pause.json')['workers']
    begin=time.time()
    wait_safe()
    with DB.open('rb') as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_COPY) as buf:
        cold=readahead(f.fileno(),buf)
    wait_safe()
    for pid,(parent,birth) in workers.items():
        stat=Path('/proc',pid,'stat').read_text().split()
        require(stat[1:4]==['(pt_data_worker)','T',str(parent)] and stat[21]==birth,'PT worker identity')
    for pid in workers:
        os.kill(int(pid),signal.SIGCONT)
    write(LOG/'r3_resume.json',dict(time=time.time(),start=begin,read_bytes=DB.stat().st_size,
                                   cold_bytes=cold,workers=workers,pressure=pressure()))


if __name__=='__main__':
    main()
