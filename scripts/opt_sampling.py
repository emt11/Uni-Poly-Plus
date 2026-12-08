"""Build registered unlabelled sampling distributions and immutable position tables."""
from collections import Counter
import fcntl
import math
from pathlib import Path
import pickle
import time

import lmdb
import numpy as np
import torch

from scripts.opt_prepare_pt import ROOT,RUN,TOTAL,headroom
from scripts.run_ua3d_base_ptmid_r1 import read,write

OUT=ROOT/'results/ua3d_optimization_20261124/19/r1'
CACHE=RUN/'pt_templates'
PRESENTATIONS=10080000
ARMS=('ORDERED','UNIFORM','WEIGHTED')


def wait_headroom():
    while not headroom():
        time.sleep(5)


def collect(folder):
    keys=np.load(CACHE/'keys.npy')
    rows=np.load(CACHE/'source_rows.npy')
    index={k.tobytes():i for i,k in enumerate(keys)}
    if len(index)!=TOTAL or len(rows)!=TOTAL:
        raise ValueError('PI1M logical slot registry')
    bits=np.empty((TOTAL,256),dtype=np.uint8)
    sizes=np.zeros(TOTAL,dtype=np.int32)
    ident=np.empty(TOTAL,dtype=np.int32)
    ids={}
    with lmdb.open(str(CACHE/'templates.lmdb'),readonly=True,lock=False,readahead=False,max_readers=128) as env:
        with env.begin() as txn:
            for number,(key,value) in enumerate(txn.cursor(),1):
                slot=index[key]
                entry=pickle.loads(value)
                if sizes[slot]!=0 or entry['sample_key']!=key or entry['source_row']!=rows[slot]:
                    raise ValueError('PT sampling record identity')
                clean=entry['clean']
                n=len(clean['mips_x'])
                if n<=0 or not clean['geometry_valid']:
                    raise ValueError('PT geometry or repeat-unit size')
                sizes[slot]=n
                fp=np.asarray(entry['fp_bits'])
                if fp.shape!=(256,) or fp.dtype!=np.uint8:
                    raise ValueError('PT packed FP')
                bits[slot]=fp
                ident[slot]=ids.setdefault(entry['identity'],len(ids))
                if number%4096==0:
                    write(OUT/'input_progress.json',dict(phase='counting',rows=number,time=time.time()))
                    wait_headroom()
    if number!=TOTAL or (sizes<=0).any():
        raise ValueError('PT population coverage')
    bins=np.floor(np.log2(sizes)).astype(np.int32)
    np.save(folder/'size_bin.npy',bins)
    np.save(folder/'identity_index.npy',ident)
    return bits,bins,ident


def bit_chunks(bits):
    for start in range(0,TOTAL,4096):
        yield start,np.unpackbits(bits[start:start+4096],axis=1,bitorder='little')


def build(folder):
    bits,bins,ident=collect(folder)
    frequency=np.zeros(2048,dtype=np.int64)
    for _,block in bit_chunks(bits):
        frequency+=block.sum(axis=0,dtype=np.int64)
    surprisal=-np.log(frequency.clip(min=1)/TOTAL)
    fragment=np.empty(TOTAL)
    for start,block in bit_chunks(bits):
        n=block.sum(axis=1)
        if (n==0).any() or (n==2048).any():
            raise ValueError('invalid Morgan sample')
        fragment[start:start+len(n)]=(block@surprisal)/n
    terms=fragment-np.log(np.bincount(bins)[bins]/TOTAL)-np.log(np.bincount(ident)[ident]/TOTAL)
    weights=np.exp((terms-np.median(terms))/6).clip(.25,4.)
    if not np.isfinite(weights).all() or weights.min()<=0:
        raise ValueError('nonpositive or nonfinite sampling weight')
    np.save(folder/'weight.npy',weights)
    cdf=np.cumsum(weights,dtype=np.float64)
    cdf/=cdf[-1]
    cdf[-1]=1.
    tables={arm:np.lib.format.open_memmap(folder/(arm+'.npy'),mode='w+',dtype=np.int32,shape=(PRESENTATIONS,))
            for arm in ARMS}
    rng=np.random.Generator(np.random.PCG64(42))
    for start in range(0,PRESENTATIONS,TOTAL):
        wait_headroom()
        n=min(TOTAL,PRESENTATIONS-start)
        perm=torch.randperm(TOTAL,generator=torch.Generator().manual_seed(42+start//TOTAL))
        tables['ORDERED'][start:start+n]=perm[:n].numpy()
        u=rng.random(n)
        tables['UNIFORM'][start:start+n]=(u*TOTAL).astype(np.int32)
        tables['WEIGHTED'][start:start+n]=np.searchsorted(cdf,u,side='right')
    stats={}
    for arm,draws in tables.items():
        draws.flush()
        counts=np.bincount(draws,minlength=TOTAL)
        if len(counts)!=TOTAL or counts.sum()!=PRESENTATIONS:
            raise ValueError('registered position table budget')
        coverage=np.bincount(ident,weights=counts)
        bitcounts=np.zeros(2048,dtype=np.int64)
        for start,block in bit_chunks(bits):
            bitcounts+=counts[start:start+len(block)]@block
        stats[arm]=dict(presentations=PRESENTATIONS,rows_covered=int((counts>0).sum()),
                        identities_covered=int((coverage>0).sum()),row_exposures_hist=np.bincount(counts).tolist(),
                        size_counts=np.bincount(bins,weights=counts).astype(np.int64).tolist(),bit_counts=bitcounts.tolist())
        np.save(folder/(arm+'_row_counts.npy'),counts)
    write(folder/'inventory.json',dict(status='COMPLETE',time=time.time(),population=TOTAL,
          identities=int(ident.max())+1,population_bit_counts=frequency.tolist(),
          weight_min=float(weights.min()),weight_max=float(weights.max()),arms=stats))


def main():
    torch.set_num_threads(1)
    while not (CACHE/'metadata.json').is_file():
        time.sleep(10)
    if read(CACHE/'metadata.json')['records']!=TOTAL:
        raise ValueError('shared input inventory')
    wait_headroom()
    with (OUT/'sampling.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'sampling').exists():
            raise FileExistsError(OUT/'sampling')
        folder=OUT/f'sampling_{time.time_ns()}.pending'
        folder.mkdir()
        build(folder)
        folder.rename(OUT/'sampling')


if __name__=='__main__':
    main()
