"""Single writer for the registered BASE/ADD256 test campaign."""
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

from scripts.ph_stability_devices import GPU_UUIDS, resource_samples
from scripts.polyconfm_splits import LOG, OUT, ROOT, active_scope, digest, save


def read(path):
    return json.loads(path.read_text())


def launch(phase,index,unit,folder,gpu):
    event=LOG/unit['id']/folder.name
    event.mkdir(parents=True,exist_ok=True)
    exitfile=event/(phase+'.exit')
    if exitfile.exists():
        raise FileExistsError(exitfile)
    argv=[sys.executable,'-u','-m','scripts.polyconfm_worker',phase,str(index),str(folder)]
    # The shell writes the real child exit even if the controller is interrupted.
    shell=' '.join(map(shlex.quote,argv))+'; rc=$?; echo "$rc" > '+shlex.quote(str(exitfile))+'; exit "$rc"'
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=GPU_UUIDS[gpu],CUDA_DEVICE_ORDER='PCI_BUS_ID',
             CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONHASHSEED='20261028',OMP_NUM_THREADS='1',
             MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    with (event/(phase+'.log')).open('x') as stream:
        proc=subprocess.Popen(['bash','-c',shell],cwd=ROOT,env=env,stdout=stream,stderr=stream)
    meta=dict(stage=phase,index=index,id=unit['id'],gpu=gpu,uuid=GPU_UUIDS[gpu],pid=proc.pid,
              start=time.time(),folder=str(folder),command=argv,cwd=str(ROOT),exit_path=str(exitfile))
    save(event/(phase+'.json'),meta)
    return meta


def run():
    if 'TMUX' not in os.environ or read(OUT/'cpu.json')['status']!='PASS':
        raise RuntimeError('tmux / CPU verification')
    lock=(OUT/'writer.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    reg=read(OUT/'registration.json')
    units, tasks = active_scope(reg)
    snap=OUT/'source'
    snap.mkdir(exist_ok=True)
    for path in sorted((ROOT/'scripts').glob('polyconfm_*.py')):
        target=snap/path.name
        if target.exists() and digest(target)!=digest(path):
            target=snap/(path.stem+'-'+digest(path)[:12]+'.py')
        if not target.exists(): target.write_bytes(path.read_bytes())
    protocols=['regular','cluster_holdout','scaffold_holdout','cluster_cv','scaffold_cv']
    pending=[]; accepted=set(); fitted=set(); live={}; failed=[]
    for i,u in units.items():
        slot=OUT/'units'/u['id']
        if (slot/'accepted.json').exists():
            accepted.add(i);fitted.add(i);continue
        pending.append(i)
    pending.sort(key=lambda i:(protocols.index(units[i]['split'].split('/')[0]),i))
    # Reattach in-flight jobs or refuse ambiguous state instead of relaunching a duplicate.
    for meta_file in sorted(LOG.glob('*/*/*/*/*/attempt-*/*.json')):
        meta=read(meta_file);i=meta['index'];phase=meta['stage'];receipt=Path(meta['exit_path'])
        if i not in units or i in accepted: continue
        if receipt.exists() and int(receipt.read_text())==0 and phase=='fit':
            fitted.add(i); continue
        if not receipt.exists() and not Path(f"/proc/{meta['pid']}").is_dir():
            raise RuntimeError(f'orphan without receipt {meta_file}')
        if receipt.exists() and int(receipt.read_text())!=0:continue
        if i in live: raise RuntimeError('duplicate writer')
        live[i]=meta;pending.remove(i)
    last_monitor=0;last_status=0;disk=None
    while True:
        now=time.time()
        for i,meta in list(live.items()):
            path=Path(meta['exit_path'])
            if not path.exists():
                if not Path(f"/proc/{meta['pid']}").exists():
                    raise RuntimeError('worker missing receipt '+meta['id'])
                continue
            rc=int(path.read_text())
            del live[i]
            folder=Path(meta['folder'])
            if rc:
                failed.append(dict(**meta,exit=rc))
                continue
            if meta['stage']=='fit':
                if not (folder/'frozen.json').is_file():raise RuntimeError('missing freeze')
                fitted.add(i);pending.insert(0,i)
            else:
                if not (folder/'metrics.json').is_file() or not (folder/'predictions.npz').is_file():
                    raise RuntimeError('missing formal output')
                save(folder.parent/'accepted.json',dict(folder=str(folder),exit=rc,time=now))
                accepted.add(i)
        if failed and not live:
            save(OUT/'status.json',dict(status='FAILED',failed=failed,ft=len(fitted),test=len(accepted)))
            raise RuntimeError('worker failure; receipts retained')
        if len(accepted)==len(units):
            break
        resources=resource_samples(OUT,LOG)
        if now-last_monitor>=1800:
            usage=subprocess.check_output(['du','-s','-B1','--','logs','results'],cwd=ROOT,text=True)
            disk=sum(int(row.split()[0]) for row in usage.splitlines())
            with (OUT/'monitor.jsonl').open('a') as f:
                f.write(json.dumps(dict(time=now,disk_bytes=disk,resources=resources,ft=len(fitted),test=len(accepted)))+'\n')
            last_monitor=now
        for gpu in range(4):
            current=[x for x in live.values() if x['gpu']==gpu]
            r=resources[gpu]; gb=2**30
            max_workers=4
            # Limit concurrent imports before workers have an allocator footprint.
            warm=sum(now-x['start']<15 for x in current)
            if (failed or len(current)>=max_workers or r['gpu_free']<(5+4*warm)*gb
                or r['host_available']<(20+2*len(live))*gb or r['disk_free']<10*gb
                or r['cpu_load_1m']>.9*r['cpu_count'] or r['io_full_avg10']>15):
                continue
            candidates=(i for i in pending if (i//2)%4==gpu)
            i=next(candidates,None)
            if i is None:continue
            pending.remove(i)
            unit=units[i];slot=OUT/'units'/unit['id']
            folders=sorted(slot.glob('attempt-*'))
            if i in fitted:
                folder=next(f for f in reversed(folders) if (f/'frozen.json').exists())
                phase='test'
            else:
                folder=slot/f'attempt-{len(folders)+1:03d}';folder.mkdir(parents=True,exist_ok=False)
                phase='fit'
            live[i]=launch(phase,i,unit,folder,gpu)
        if now-last_status>8:
            save(OUT/'status.json',dict(status='DRAINING_FAILURE' if failed else 'RUNNING',time=now,
                 ft=len(fitted),test=len(accepted),total=len(units),tasks=tasks,running=list(live.values()),
                 failed=failed,resources=resources,disk_bytes_at_monitor=disk,independent_review='PENDING'))
            last_status=now
        time.sleep(3)
    subprocess.run([sys.executable,'-m','scripts.polyconfm_audit','summary'],cwd=ROOT,check=True)
    save(OUT/'status.json',dict(status='COMPLETE',time=time.time(),ft=len(fitted),test=len(accepted),
                                total=len(units),tasks=tasks,running=[],independent_review='PENDING'))


if __name__=='__main__':
    run()
