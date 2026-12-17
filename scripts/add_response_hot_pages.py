"""Re-reference only currently resident template pages while replenishing the page cache."""
import ctypes
import mmap
import time
import numpy as np
from scripts.add_response_cache import DB, PAGE, MB, pressure
from scripts.add_response_common import LOG, require


def visit(view, libc):
    start = time.time()
    addr = ctypes.addressof(ctypes.c_char.from_buffer(view))
    used = skipped = 0
    for offset in range(0,len(view),32*MB):
        width = min(len(view)-offset, 32*MB)
        info = ctypes.create_string_buffer((width+PAGE-1)//PAGE)
        if libc.mincore(ctypes.c_void_p(addr+offset),ctypes.c_size_t(width),info):
            raise OSError(ctypes.get_errno())
        resident = np.frombuffer(info.raw,np.uint8).astype(bool)
        hits = np.frombuffer(view, np.uint8,count=width,offset=offset)[::PAGE][resident]
        used += len(hits)
        skipped += len(resident)-len(hits)
        if offset%(256*MB)==0:
            require(not (LOG/'STOP').exists(),'stopped')
            if pressure()>=2.:
                print('yield to host pressure',flush=True)
                return
            time.sleep(.015)
    print('resident MiB',used*PAGE/MB,'skipped MiB',skipped*PAGE/MB,'seconds',time.time()-start,flush=True)


if __name__=='__main__':
    with DB.open('rb') as handle, mmap.mmap(handle.fileno(),0,access=mmap.ACCESS_COPY) as view:
        view.madvise(mmap.MADV_RANDOM)
        libc = ctypes.CDLL(None,use_errno=True)
        for i in range(5):
            if (LOG/'cold_cache_resume.json').exists():
                break
            if i:
                time.sleep(25)
            visit(view,libc)
