"""Rate-limited advisory prefetch for the two live PT loaders on a cold LMDB."""
import ctypes
import json
import mmap
import os
from pathlib import Path
import signal
import time
from scripts.add_response_common import ROOT, OUT, LOG, read_json, write, require

DB = ROOT/'results/ua3d_optimization_20261124/shared_pt/r1/pt_templates/templates.lmdb/data.mdb'
PAGE = os.sysconf('SC_PAGE_SIZE')
MB = 2**20


def pressure():
    return float(Path('/proc/pressure/io').read_text().split('full avg10=')[1].split()[0])


def resident(buf):
    pages = (len(buf) + PAGE - 1)//PAGE
    info = ctypes.create_string_buffer(pages)
    libc = ctypes.CDLL(None,use_errno=True)
    addr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
    if libc.mincore(ctypes.c_void_p(addr),ctypes.c_size_t(len(buf)),info):
        raise OSError(ctypes.get_errno())
    return info.raw


def warm():
    pause = read_json(LOG/'cold_cache_pause.json')
    def check():
        for pid,(parent,birth) in pause['workers'].items():
            fields = Path('/proc',pid,'stat').read_text().split()
            require(fields[1:4] == ['(pt_data_worker)','T',str(parent)] and fields[21]==birth,'loader changed')
    def ready():
        mem = int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])
        require(mem > 80*2**20 and not (LOG/'STOP').exists(), 'stop prefetch')
        return pressure() < 2.
    check()
    start = time.time()
    with DB.open('rb') as file, mmap.mmap(file.fileno(),0,access=mmap.ACCESS_COPY) as buf:
        for attempt in range(3):
            while not ready():
                time.sleep(1)
            info = resident(buf)
            missing = info.count(0)
            print('pass',attempt,'nonresident MiB',missing*PAGE/MB,'elapsed',time.time()-start,flush=True)
            if missing == 0:
                break
            total = last = 0
            for i in range(0,len(info),MB//8//PAGE):
                n = info[i:i+MB//8//PAGE].count(0)
                if not n:
                    continue
                if total >= last:
                    print('prefetched MiB',total/MB,'offset GiB',i*PAGE/2**30,'io',pressure(),flush=True)
                    last += 512*MB
                if total//(16*MB) != (total+n*PAGE)//(16*MB):
                    while not ready():
                        time.sleep(1)
                os.posix_fadvise(file.fileno(), i*PAGE, min(MB//8,len(buf)-i*PAGE), os.POSIX_FADV_WILLNEED)
                total += n*PAGE
                time.sleep(n*PAGE/(96*MB))
            time.sleep(3)
        print('remaining MiB',resident(buf).count(0)*PAGE/MB,flush=True)
    while not ready():
        time.sleep(1)
    check()
    for pid in pause['workers']:
        os.kill(int(pid),signal.SIGCONT)
    write(LOG/'cold_cache_resume.json',dict(start=start,end=time.time(),workers=pause['workers'],io=pressure()))


if __name__=='__main__':
    warm()
