#!/usr/bin/env python3
"""Single canonical FT scheduler with normal-production resource/ETA admission."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.bootstrap_ua3d_pcgr_recovery_r1 import OUT,LOG,ASSET,CONFIG,read,write,budget,check_clock,clock,Stop

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--worker',nargs=3);args=parser.parse_args()
    if args.worker:
        from src.training.ua3d_pcgr_recovery_r1 import worker
        a,t,f=args.worker;worker(a,t,int(f));return
    from src.training.ua3d_pcgr_recovery_r1 import folder,summarize
    cfg=read(CONFIG);cohort=read(ASSET/'inputs/cohort.json');mapping=read(ASSET/'geometry/mapping.json');registry=read(ASSET/'geometry/query_manifest.json')['registry']
    provenance=read(ASSET/'source_registry.json')['pt_downstream_overlap']
    if not provenance.get('normalized_smiles_checked_before_FT') or provenance['normalized_smiles_overlap']!=len(provenance['normalized_smiles_identities']):raise Stop('STOPPED_SOURCE','normalized identity overlap report incomplete')
    query_paths=read(ASSET/'geometry/canonical.json')['paths']
    atoms={e['id']:read(Path(query_paths[e['id']]).with_name('end.json'))['atoms'] for e in registry}
    task_atoms={t:max(atoms[e['structure_id']] for e in mapping if e['task']==t) for t in cfg['tasks']}
    task_updates={t:max((len(cohort['units'][f'{t}/{f}']['roles']['train'])+23)//24 for f in range(5)) for t in cfg['tasks']}
    order=('GSC11','B0_MATCH','C00','G10','S01','GS11');tasks=sorted(cfg['tasks'],key=lambda t:-task_updates[t]);queue=[(a,t,f) for a in order for t in tasks for f in range(5)]
    manifest=OUT/'canonical_attempts.json'
    if not manifest.exists():write(manifest,dict(units={f'{a}/{t}/{f}':dict(path=str(OUT/f'finetune/{a}/{t}/fold{f}/attempt1'),attempt=1) for a,t,f in queue}))
    attempts=read(manifest);active={};completed=[];pending=[];failed=[];costs={};last=0;peak_rate=None;observed_atoms=0;cap=2;failure=None
    def retire_resume(dest):
        resume=dest/'resume.pt'
        if resume.exists():
            write(dest/'resume_retirement.json',dict(reason='canonical COMPLETE and OS exit0; BEST retained',bytes=resume.stat().st_size,time_unix=time.time()))
            resume.unlink()
    def observe(key,rec):
        nonlocal peak_rate,observed_atoms
        if rec['stage']!='joint':return
        rate=rec['seconds']/task_updates[key[1]]
        costs[key[:2]]=max(costs.get(key[:2],0),rate)
        if key[0]=='GSC11':
            peak_rate=max(peak_rate or 0,rate);observed_atoms=max(observed_atoms,rec['max_atoms_observed'])
    for key in queue:
        dest=folder(*key)
        if (dest/'exit.json').exists() and read(dest/'exit.json')['exit']==0 and read(dest/'consumption.json').get('ft_complete')==1:
            completed.append(key);retire_resume(dest)
        elif dest.exists():failed.append(key)
        else:pending.append(key)
    # Reuse all normal production observations after an engineering controller repair.
    for path in OUT.glob('finetune/*/*/fold*/attempt*/history.jsonl'):
        unit=read(path.with_name('config.json'));key=(unit['arm'],unit['task'],unit['fold'])
        for line in path.read_text().splitlines():observe(key,json.loads(line))
    def record_jobs():
        write(OUT/'jobs.json',dict(active=[dict(arm=k[0],task=k[1],fold=k[2],pid=p.pid,path=str(dest)) for p,k,log,dest in active.values()],
            canonical_complete=len(completed),completed=[list(x) for x in completed],remaining=len(pending),failed=[list(x) for x in failed],concurrency=cap,time_unix=time.time()))
    def acknowledge_repairs():
        if not failed:return
        # The implementation engineer supplies a concrete source revision after repair.
        candidates=sorted((OUT/'repairs').glob('*/ready.json'))
        for path in candidates:
            if path.with_name('used.json').exists():continue
            repair=read(path)
            requested={tuple(x) for x in repair['units']}
            for key in list(failed):
                if key not in requested:continue
                entry=attempts['units']['/'.join(map(str,key))];entry['attempt']+=1
                if budget()['ft_starts']+len(failed)>222:raise Stop('STOPPED_BUDGET','remaining recovery FT starts')
                entry['path']=str(OUT/f'finetune/{key[0]}/{key[1]}/fold{key[2]}'/f'attempt{entry["attempt"]}')
                failed.remove(key);pending.insert(0,key)
            write(manifest,attempts);write(path.with_name('used.json'),dict(time_unix=time.time(),source_revision=repair.get('source_revision')))
    try:
        while active or pending or failed:
            check_clock('RECOVER_FT');acknowledge_repairs()
            if time.monotonic()-last>=10:
                b=budget();record_jobs();remaining=0.;max_rate=None
                for p,key,log,dest in active.values():
                    q=dest/'progress.json'
                    if q.exists():
                        rec=read(q)
                        observe(key,rec)
                if peak_rate is not None:
                    reference_atoms=max(1,observed_atoms)
                    for key in [k for k in queue if k not in completed]:
                        dest=folder(*key);state=read(dest/'consumption.json') if (dest/'consumption.json').exists() else {}
                        epochs_left=max(1,70-state.get('completed_epochs',0))
                        # Per-update cost includes per-epoch checkpoint overhead. Transfer
                        # the corresponding task, never a small task's rate to a large one.
                        rate=costs.get(key[:2],costs.get(('GSC11',key[1]),peak_rate*max(1.,(task_atoms[key[1]]/reference_atoms)**2)))
                        remaining+=epochs_left*(task_updates[key[1]]*rate+1.)/(4 if key[0]=='B0_MATCH' else 2)
                    conservative=remaining*1.5
                    write(OUT/'eta.json',dict(time_unix=time.time(),remaining_seconds=conservative,predicted_finish_unix=time.time()+conservative,
                        deadline_unix=clock()['training_deadline_unix'],method='normal joint production; task-matched GSC11 cost for unobserved arms; size-bound only for unobserved tasks; one safety factor; historical costs retained',costs={str(k):v for k,v in costs.items()}))
                    if time.time()+conservative>=clock()['training_deadline_unix']:raise Stop('STOPPED_ETA_GATE','normal joint production ETA cannot complete full matrix by84h')
                last=time.monotonic()
            for pid,(p,key,log,dest) in list(active.items()):
                if p.poll() is None:continue
                code=p.wait();log.close();del active[pid]
                write(dest/'exit.json',dict(pid=p.pid,exit=code,receipt='Popen.wait',time_unix=time.time()))
                state=read(dest/'consumption.json') if (dest/'consumption.json').exists() else {}
                if code:
                    reason=state.get('failure_status','STOPPED_ENGINEERING')
                    if reason!='STOPPED_ENGINEERING':raise Stop(reason,f'{key}: {state.get("error",code)}')
                    failed.append(key);write(OUT/f'repairs/needed_{key[0]}_{key[1]}_{key[2]}.json',dict(unit=list(key),path=str(dest),error=state.get('error'),source_fix_required=True))
                    continue
                if state.get('ft_complete')!=1 or state.get('completed_epochs')!=70:raise Stop('STOPPED_INCOMPLETE','exit0 without canonical completion')
                completed.append(key);retire_resume(dest)
                record_jobs()
            if pending and not failed:
                key=pending[0];arm=key[0]
                if active and any(k[0]!=arm for p,k,l,dest in active.values()):time.sleep(1);continue
                cap=4 if arm=='B0_MATCH' else 2
                telemetry=[read(dest/'progress.json') for p,k,log,dest in active.values() if (dest/'progress.json').exists()]
                if arm!='B0_MATCH' and len(telemetry)>=2 and all(r['stage']=='joint' for r in telemetry) and task_atoms[key[1]]<=max(r['max_atoms_observed'] for r in telemetry):
                    used,total=[int(x.strip())*1024**2 for x in subprocess.check_output(['nvidia-smi','--id=2','--query-gpu=memory.used,memory.total','--format=csv,noheader,nounits'],text=True,timeout=10).strip().split(',')]
                    peak=max(r['gpu_peak_reserved'] for r in telemetry)
                    reserved_pending=(len(active)-len(telemetry))*1.25*peak
                    if used+reserved_pending+1.25*peak+4*1024**3<=total:cap=min(4,len(active)+1)
                if len(active)<cap:
                    check_clock('RECOVER_FT')
                    if budget()['ft_starts']>=222:raise Stop('STOPPED_BUDGET','FT starts222')
                    dest=folder(*key)
                    if dest.exists():raise Stop('STOPPED_WRITER','canonical attempt destination occupied')
                    entry=attempts['units']['/'.join(map(str,key))];label=f'{key[0]}-{key[1]}-{key[2]}-attempt{entry["attempt"]}'
                    argv=[sys.executable,str(Path(__file__).resolve()),'--worker',key[0],key[1],str(key[2])]
                    write(OUT/f'commands/{label}.json',dict(argv=argv,cwd=str(ROOT),physical_gpu=2,time_unix=time.time()))
                    log=(LOG/f'{label}.log').open('x');p=subprocess.Popen(argv,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                    active[p.pid]=(p,key,log,dest);pending.pop(0);record_jobs()
            time.sleep(1)
        summarize();record_jobs()
    except BaseException as exc:
        write(OUT/f'failures/controller_{time.time_ns()}.json',dict(traceback=traceback.format_exc(),status=getattr(exc,'status','STOPPED_ENGINEERING')))
        write(OUT/'STOP.json',dict(reason=str(exc),status=getattr(exc,'status','STOPPED_ENGINEERING'),time_unix=time.time()))
        for p,key,log,dest in active.values():
            code=p.wait();log.close();write(dest/'exit.json',dict(pid=p.pid,exit=code,receipt='Popen.wait',stopped_due_to_peer=True,time_unix=time.time()))
        raise

if __name__=='__main__':main()
