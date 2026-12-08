#!/usr/bin/env python3
"""Unique validation controller; real worker exits, production-only ETA/admission."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.bootstrap_ua3d_pcgr_r1 import OUT,LOG,CONFIG,read,write,clock,budget,update_plan,Stop,identity

def gpu_memory():
    result=subprocess.check_output(['nvidia-smi','--id=2','--query-gpu=memory.used,memory.total','--format=csv,noheader,nounits'],text=True,timeout=10)
    used,total=[int(s.strip())*1024**2 for s in result.strip().split(',')]
    return used,total

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--worker',nargs=3);args=parser.parse_args()
    if args.worker:
        from src.training.ua3d_pcgr_r1 import worker
        arm,task,fold=args.worker;worker(arm,task,int(fold));return
    from src.training.ua3d_pcgr_r1 import summarize,folder,worker_receipt
    cfg=read(CONFIG)
    if not (OUT/'geometry/complete.json').exists():raise Stop('STOPPED_SOURCE','cache incomplete')
    cohort=read(OUT/'inputs/cohort.json');active={};complete=[];costs={};last_status=0;stopping=None
    registry=read(OUT/'geometry/query_manifest.json')['registry'];atoms={e['id']:e['atoms'] for e in registry}
    mapping=read(OUT/'geometry/mapping.json')
    task_max_atoms={task:max(atoms[e['structure_id']] for e in mapping if e['task']==task) for task in cfg['tasks']}
    # Largest native and geometric cohort first supplies ordinary production telemetry.
    task_order=sorted(cfg['tasks'],key=lambda t:-cohort['tasks'][t]['rows'])
    queue=[(arm,task,fold) for arm in cfg['arms'] for task in task_order for fold in range(5)]
    admitted=0;head=0;cap=None
    def jobs():
        write(OUT/'jobs.json',dict(active=[dict(arm=k[0],task=k[1],fold=k[2],pid=p.pid) for p,k,log in active.values()],
            completed=complete,remaining=len(queue)-admitted,admitted=admitted,concurrency=cap,stopping=stopping,time_unix=time.time()))
    try:
        while active or admitted<len(queue):
            now=time.time()
            if (OUT/'STOP.json').exists():raise Stop('STOPPED_REQUEST',str(read(OUT/'STOP.json')))
            if now>=clock()['training_deadline_unix']:raise Stop('STOPPED_CLOCK','training deadline')
            if now-last_status>=10:
                b=budget();jobs();last_status=now
                # Estimate by observed normal epochs at matching arm/task scale.
                epochs={};observed=[]
                for p,key,log in active.values():
                    dest=folder(*key);progress=dest/'progress.json'
                    if progress.exists():
                        rec=read(progress);epochs['/'.join(map(str,key))]=rec['epoch'];observed.append((key,rec))
                        old=costs.get(key[:2]);costs[key[:2]]=max(old or 0.,rec['seconds'])
                # Warmup CPU input materialization and checkpoint I/O are included.
                remaining_by_arm={a:0. for a in cfg['arms']};unknown=[]
                for key in queue:
                    if key in complete:continue
                    cost=costs.get(key[:2])
                    if cost is None:unknown.append('/'.join(map(str,key)));continue
                    e=epochs.get('/'.join(map(str,key)),0)
                    remaining_by_arm[key[0]]+=(70-e)*cost*1.35
                estimate=sum(v/(4 if a=='B0_MATCH' else 2) for a,v in remaining_by_arm.items())
                write(OUT/'eta.json',dict(time_unix=now,known_remaining_seconds=estimate,unknown_units=unknown,
                    estimated_finish_unix=None if unknown else now+estimate,deadline_unix=clock()['training_deadline_unix'],costs={str(k):v for k,v in costs.items()}))
                if not unknown and now+estimate>=clock()['training_deadline_unix']:raise Stop('STOPPED_ETA_GATE','conservative production ETA exceeds training84h')
            for pid,(p,key,log) in list(active.items()):
                if p.poll() is None:continue
                code=p.wait();log.close();del active[pid]
                dest=folder(*key);write(worker_receipt(*key),dict(pid=p.pid,exit=code,receipt='Popen.wait',time_unix=time.time()))
                if code:
                    state=read(dest/'consumption.json') if (dest/'consumption.json').exists() else {}
                    raise Stop(state.get('failure_status','STOPPED_ENGINEERING'),f'{key}: exit={code}; {state.get("error", "worker failed before state")}')
                state=read(dest/'consumption.json')
                if state.get('ft_complete')!=1 or state.get('completed_epochs')!=70:raise Stop('STOPPED_INCOMPLETE','worker exit0 without canonical completion')
                complete.append(key)
                # A finished fit needs no resumable optimizer. Never retire failed evidence.
                resume=dest/'resume.pt'
                if resume.exists():
                    write(dest/'resume_retirement.json',dict(reason='canonical fit COMPLETE with Popen.wait exit=0; active-only resume storage',
                        bytes=resume.stat().st_size,best_retained=True,completed_epochs=70,time_unix=time.time()))
                    resume.unlink()
                costs[key[:2]]=max(costs.get(key[:2],0),state['elapsed_seconds']/70)
            if admitted<len(queue):
                key=queue[admitted];arm=key[0]
                # Complete the current arm before the next arm. No intermediate selection.
                if active and any(k[0]!=arm for p,k,l in active.values()):
                    time.sleep(1);continue
                cap=4 if arm=='B0_MATCH' else 2
                if arm!='B0_MATCH' and len(active)>=2:
                    telemetry=[]
                    for p,k,l in active.values():
                        progress=folder(*k)/'progress.json'
                        if progress.exists():telemetry.append(read(progress))
                    # A complete heavy-task production epoch is required for promotion.
                    if len(telemetry)>=2 and all(r['epoch']>=1 for r in telemetry) and task_max_atoms[key[1]]<=max(r['max_atoms_observed'] for r in telemetry):
                        used,total=gpu_memory();peak=max(r['gpu_peak_reserved'] for r in telemetry)
                        if used+1.25*peak+cfg['min_gpu_free_bytes']<=total:cap=min(4,len(active)+1)
                if len(active)<cap:
                    b=budget()
                    if b['ft_starts']>=214:raise Stop('STOPPED_BUDGET','FT starts')
                    dest=folder(*key)
                    if dest.exists():raise Stop('STOPPED_WRITER','canonical destination occupied')
                    argv=[sys.executable,str(Path(__file__).resolve()),'--worker',key[0],key[1],str(key[2])]
                    label=f'{key[0]}-{key[1]}-{key[2]}'
                    attempt_root=worker_receipt(*key).parents[1]
                    write(attempt_root/'commands'/f'{label}.json',dict(argv=argv,cwd=str(ROOT),time_unix=time.time(),physical_gpu=2,world_size=1))
                    log_path=LOG/worker_receipt(*key).relative_to(OUT).parent.parent/f'{label}.log'
                    log_path.parent.mkdir(parents=True,exist_ok=True)
                    log=log_path.open('x');p=subprocess.Popen(argv,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                    active[p.pid]=(p,key,log);admitted+=1;jobs()
            if now-last_status<2:time.sleep(1)
            if complete and len(complete)%5==0 and now-last_status>=5:
                update_plan('RUNNING','validation',f'完整FT {len(complete)}/210；当前 {queue[admitted-1] if admitted else None}')
        jobs();value=summarize();update_plan('VALIDATION_MATRIX_COMPLETE','final_verification','已汇总保存预测；待最终集中CPU suite')
    except BaseException:
        error=traceback.format_exc();write(OUT/'controller_failure.json',dict(traceback=error,time_unix=time.time()))
        stopping=error.splitlines()[-1];write(OUT/'STOP.json',dict(reason=stopping,time_unix=time.time()));jobs()
        # Stop only owned workers; each preserves the last exact resume and consumption.
        for p,key,log in active.values():
            code=p.wait();log.close();write(worker_receipt(*key),dict(pid=p.pid,exit=code,receipt='Popen.wait',time_unix=time.time(),stopped_due_to_peer=True))
        raise

if __name__=='__main__':main()
