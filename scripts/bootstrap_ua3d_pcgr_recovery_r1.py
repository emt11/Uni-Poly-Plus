#!/usr/bin/env python3
"""Recovery owner: immutable inherited clock, budgets, resources and child exits."""
import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'results/ua3d_pcgr_recovery_20261111/r1'
LOG=ROOT/'logs/ua3d_pcgr_recovery_20261111/r1'
ASSET=ROOT/'artifacts/ua3d_pcgr_sources_20261111/r1'
CONFIG=ROOT/'configs/ua3d_pcgr_recovery_r1_gpu2.json'
PLAN='UA3D-PCGR-RECOVER-20261111-01'
FILES=['configs/ua3d_pcgr_recovery_r1_gpu2.json',*[f'src/{k}/ua3d_pcgr_recovery_r1.py' for k in ('dataset','modules','training')],
       *[f'scripts/{k}_ua3d_pcgr_recovery_r1.py' for k in ('bootstrap','prepare','pretrain','run')],'tests/test_ua3d_pcgr_recovery_r1.py']
GIB=1024**3

class Stop(RuntimeError):
    def __init__(self,status,detail):self.status=status;super().__init__(detail)
def read(p):return json.loads(Path(p).read_text())
def write(p,value):
    p=Path(p).resolve()
    if not any(p.is_relative_to(r) for r in (OUT,ASSET)):raise ValueError('recovery write boundary')
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+f'.tmp.{os.getpid()}')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');os.replace(tmp,p)
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def clock():
    t0=datetime.datetime.fromisoformat(read(CONFIG)['t0']).timestamp()
    return dict(t0_unix=t0,prepare_deadline_unix=t0+24*3600,pt_deadline_unix=t0+48*3600,training_deadline_unix=t0+84*3600,deadline_unix=t0+96*3600)
def identity(pid=None):
    pid=pid or os.getpid()
    try:
        f=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return dict(pid=pid,ppid=int(f[1]),state=f[0],start_ticks=int(f[19]),kernel_flags=int(f[6]))
    except (FileNotFoundError,ProcessLookupError):return None
def check_clock(phase):
    key={'R0':'prepare_deadline_unix','R1':'pt_deadline_unix','RECOVER_FT':'training_deadline_unix'}.get(phase,'deadline_unix')
    if time.time()>=clock()[key]:raise Stop('STOPPED_CLOCK',phase+' deadline')
    if (OUT/'STOP.json').exists():raise Stop('STOPPED_REQUEST',str(read(OUT/'STOP.json')))

def budget():
    inherited=read(OUT/'authorization/inherited_budget.json')
    counters={k:int(inherited.get(k,0)) for k in ('geometry_attempts','ft_starts','epochs_started','completed_epochs','attempted_updates','completed_updates','train_presentations','validation_presentations','sample_queries','tower_queries')}
    counters.update(ft_complete=0,pt_starts=0,pt_attempted_updates=0,pt_completed_updates=0,pt_consumed_presentations=0,pt_prepared_presentations=0,
        fp_attempts=0,template_attempts=0,mesh_attempts=0,geometry_current_complete=0,cpu_suites=0,cpu_failed_node_rechecks=0,formal_TEST=0,freeze=0)
    paths=[*OUT.glob('pretrain/attempt*/consumption.json'),*OUT.glob('finetune/*/*/fold*/attempt*/consumption.json')]
    for p in paths:
        v=read(p)
        for k in counters:
            if k in v:counters[k]+=v[k]
    counters['ft_starts']=int(inherited['ft_starts'])+len(list((OUT/'commands').glob('*-attempt*.json')))
    counters['pt_starts']=len(list((OUT/'commands').glob('pretrain-*.json')))
    for p in (ASSET/'production/consumption.json',ASSET/'surface/consumption.json'):
        if p.exists():
            for k,v in read(p).items():
                if k in counters:counters[k]+=v
    counters['all_attempted_updates']=counters['attempted_updates']+counters['pt_attempted_updates']
    if (OUT/'final_cpu/started.json').exists():counters['cpu_suites']=1
    counters['cpu_failed_node_rechecks']=len(list((OUT/'final_cpu').glob('recheck*/started.json')))
    counters.update(elapsed_seconds=time.time()-clock()['t0_unix'],evidence_loss_inherited=True)
    # The previous snapshot is a lower bound, never a refund when a path vanishes.
    previous=OUT/'budget.json'
    owner=read(OUT/'writer.json')['identity']['pid']
    persist=os.getpid()==owner
    if persist and previous.exists():
        old=read(previous)
        for k in counters:
            if k in old and isinstance(counters[k],int) and counters[k]<old[k]:raise Stop('STOPPED_LEDGER_REGRESSION',k)
    if persist:write(previous,counters)
    for k,cap in read(CONFIG)['limits'].items():
        if counters.get(k,0)>cap:raise Stop('STOPPED_BUDGET',k)
    return counters

def storage():
    sizes={};cfg=read(CONFIG)
    for root in (ASSET,OUT,LOG,ROOT/cfg['old']):
        count=0
        for p in root.rglob('*'):
            try:
                if p.is_file():count+=p.stat().st_size
            except FileNotFoundError:pass  # atomic checkpoint replacement
        sizes[str(root)]=count
    a=sizes[str(ASSET)];run=sizes[str(OUT)]+sizes[str(LOG)];total=sum(sizes.values())
    if a>192*GIB or run>96*GIB or total>292*GIB:raise Stop('STOPPED_STORAGE','192/96/292GiB')
    write(OUT/'storage.json',dict(time=now(),sizes=sizes,total_bytes=total))
    return total

def resources(owner,phase):
    check_clock(phase);all_={}
    for p in Path('/proc').iterdir():
        if p.name.isdigit():
            v=identity(int(p.name))
            if v:all_[v['pid']]=v
    actual=all_.get(owner['pid'])
    if not actual or actual['start_ticks']!=owner['start_ticks']:raise Stop('STOPPED_WRITER','owner identity')
    selected={owner['pid']}
    while True:
        extra={p for p,v in all_.items() if v['ppid'] in selected}
        if extra<=selected:break
        selected|=extra
    total=0;coverage=[];exiting_without_mm=[]
    for pid in selected:
        before=all_.get(pid)
        if not before or before['state'] in ('Z','X'):continue
        try:
            fields={s.split(':')[0]:int(s.split()[1])*1024 for s in Path(f'/proc/{pid}/smaps_rollup').read_text().splitlines() if s.startswith(('Pss:','SwapPss:'))}
        except (FileNotFoundError,ProcessLookupError):fields={}
        after=identity(pid)
        if not after or after['state'] in ('Z','X'):continue
        if after['start_ticks']!=before['start_ticks']:raise Stop('STOPPED_TELEMETRY',f'live identity changed {pid}')
        if not fields and after['kernel_flags']&0x00000004:  # Linux PF_EXITING: mm may already be released before state Z.
            exiting_without_mm.append(dict(identity=after,reason='kernel PF_EXITING; no address-space PSS remains available'))
            continue
        if fields.keys()!={'Pss','SwapPss'}:raise Stop('STOPPED_TELEMETRY',f'live PSS coverage {pid}')
        total+=sum(fields.values());coverage.append(dict(identity=after,**fields))
    mem={s.split(':')[0]:int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines()}
    cg=Path('/sys/fs/cgroup');maximum=(cg/'memory.max').read_text().strip()
    margin=None if maximum=='max' else int(maximum)-int((cg/'memory.current').read_text())
    actual_process_count=len(coverage)+len(exiting_without_mm)
    if phase=='R0' and actual_process_count>read(CONFIG)['asset_total_process_cap']:raise Stop('STOPPED_PROCESS_LIMIT','R0 total process count includes owner/prepare/resource_tracker')
    if total>96*GIB or mem['MemAvailable']<32*GIB or (margin is not None and margin<8*GIB):raise Stop('STOPPED_MEMORY','96GiB PSS/32GiB available/8GiB cgroup')
    if shutil.disk_usage(ROOT).free<356*GIB:raise Stop('STOPPED_DISK','remaining output +64GiB')
    value=dict(time=now(),phase=phase,pss_swap_bytes=total,coverage=coverage,exiting_without_mm=exiting_without_mm,actual_process_count=actual_process_count,MemAvailable=mem['MemAvailable'],cgroup_margin=margin)
    write(OUT/'resources.json',value)
    with (OUT/'resources.jsonl').open('a') as f:f.write(json.dumps(value)+'\n')

def update_plan(status,phase,detail):
    b=budget();v=dict(plan=PLAN,revision='proposal-r1',status=status,phase=phase,detail=detail,time=now(),budget=b,clock=clock(),
        formal_TEST=0,FINAL=None,freeze=0,formal_status='未完成/不可比较',independent_review='PENDING',execution_complete=False,validation_matrix_complete=b['ft_complete']==210)
    accepted=OUT/'authorization/resource_scope_r9.json'
    if accepted.exists():v.update(R0_resource_contract_pass=False,resource_exception='ACCEPTED_LIMITED',resource_exception_authorization=str(accepted))
    write(OUT/'status.json',v)
    p=ROOT/'CURRENT_PLAN.md';s=p.read_text();lines=s.splitlines()
    for i,line in enumerate(lines):
        if line.startswith(('> 恢复提案：','> 恢复执行：')):lines[i]=f'> 恢复执行：**{PLAN} / proposal-r1 / {status}**；phase={phase}；{now()}。用户已明确授权第13.2—13.7节。';break
    s='\n'.join(lines)+'\n';a='<!-- PCGR_RECOVERY_EXECUTION_BEGIN -->';z='<!-- PCGR_RECOVERY_EXECUTION_END -->'
    block=(f'{a}\n## 恢复执行记录（唯一计划writer：Sol / recovery-r1）\n\n'
        f'- {status} / {phase}：{detail}\n'
        '- 授权：用户明确采纳方案A并授权R0/R1/RECOVER_FT/最终核验；新来源P142_REC1，旧partial不复用。\n'
        '- 原t0=2026-11-11 13:42:40+08:00；资产11-12 13:42:40、PT11-13 13:42:40、FT11-15 01:42:40、总11-15 13:42:40截止；时钟不重置。\n'
        f'- 累计FT启动{b["ft_starts"]}/222；完整新FT {b["ft_complete"]}/210；FT attempted updates={b["attempted_updates"]}；PT attempted/completed={b["pt_attempted_updates"]}/{b["pt_completed_updates"]}。\n'
        '- 证据：results/ua3d_pcgr_recovery_20261111/r1/；资产：artifacts/ua3d_pcgr_sources_20261111/r1/；正式性能未完成/不可比较，independent_review=PENDING。\n'+z)
    if a in s:left,rest=s.split(a,1);s=left+block+rest.split(z,1)[1]
    else:s+='\n'+block+'\n'
    p.write_text(s)

def snapshot(label):
    dest=OUT/'source'/label;dest.mkdir(parents=True,exist_ok=False)
    for name in [*FILES,'CURRENT_PLAN.md','AGENTS.md']:
        p=ROOT/name
        if p.exists():target=dest/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)

def child(stage,argv,phase,owner,env=None):
    attempt=len(list((OUT/'commands').glob(stage+'-*.json')))+1;label=f'{stage}-{attempt}'
    snapshot(label);write(OUT/f'commands/{label}.json',dict(argv=argv,cwd=str(ROOT),environment=env,time=now()))
    with (LOG/f'{label}.log').open('x') as log:
        p=subprocess.Popen(argv,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT);start=time.time();tick=0;heartbeat=0;error=None
        try:
            while p.poll() is None:
                if time.monotonic()-tick>=10:resources(owner,phase);budget();tick=time.monotonic()
                if time.monotonic()-heartbeat>=60:
                    storage();update_plan('RUNNING',phase,stage+'生产执行中；正常日志/消费见产物根');heartbeat=time.monotonic()
                time.sleep(1)
        except BaseException as exc:
            error=exc;write(OUT/'STOP.json',dict(status=getattr(exc,'status','STOPPED_MONITOR'),reason=str(exc),time=now()))
            # Non-training setup can be terminated; training/cache workers observe STOP.
            if stage in ('venv','wheels'):p.terminate()
        code=p.wait()
    receipt=dict(pid=p.pid,exit=code,started_unix=start,ended_unix=time.time(),receipt='Popen.wait')
    write(OUT/f'exits/{label}.json',receipt)
    if error:raise error
    if code:raise Stop('STOPPED_'+stage.upper(),f'{label} exit={code}; {LOG/label}.log')
    return OUT/f'exits/{label}.json'

def main():
    if not os.environ.get('TMUX') or os.environ.get('CUDA_VISIBLE_DEVICES')!='2':raise RuntimeError('tmux/GPU2')
    resume='--resume' in sys.argv
    if not resume:
        for p in (OUT,LOG,ASSET):p.mkdir(parents=True,exist_ok=False)
    lock=(OUT/'controller.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if resume and (OUT/'STOP.json').exists():
        write(OUT/f'failures/previous_stop_{time.time_ns()}.json',read(OUT/'STOP.json'))
        (OUT/'STOP.json').unlink()
    owner=identity();write(OUT/'writer.json',dict(identity=owner,argv=sys.argv,cwd=str(ROOT)))
    if not resume:
        old=ROOT/read(CONFIG)['old'];shutil.copy2(ROOT/'CURRENT_PLAN.md',OUT/'plan_at_authorization.md')
        write(OUT/'authorization/inherited_budget.json',read(old/'budget.json'))
        write(OUT/'authorization/evidence_loss.json',read(old/'recovery_accounting.json'))
        write(OUT/'authorization/user.json',dict(time=now(),scope='Explicit user authorization of CURRENT_PLAN13.2-13.7 Scheme A',
            permitted=['R0 FP/template/mesh/query/new HEAD','one seed142 BASE PT10000','210 complete matched FT','final-only CPU suite','locked wheels only'],
            forbidden=['new conformer','new split','global package upgrade','git/data remote sync','extra candidate/seed','early tests/forward','formal TEST','research R2-R5'],t0_reset=False))
        write(OUT/'authorization/clock.json',clock());write(OUT/'config.json',read(CONFIG))
        write(OUT/'authorization/git.json',dict(branch=subprocess.check_output(['git','branch','--show-current'],text=True).strip(),head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),status=subprocess.check_output(['git','status','--short'],text=True)))
    code=1
    try:
        update_plan('RUNNING','R0','已授权；隔离环境及资产重建')
        python=ASSET/'env/bin/python'
        if not python.exists():child('venv',[sys.executable,'-m','venv','--system-site-packages',str(ASSET/'env')],'R0',owner)
        if not (ASSET/'environment_installed.json').exists():
            child('wheels',[str(python),'-m','pip','install','--only-binary=:all:','scikit-image==0.25.2'],'R0',owner)
            write(ASSET/'environment_installed.json',dict(time=now(),package='scikit-image==0.25.2',global_packages_unchanged=True))
        while not (ROOT/'scripts/prepare_ua3d_pcgr_recovery_r1.py').exists():resources(owner,'R0');time.sleep(2)
        if not (ASSET/'complete.json').exists():child('prepare',[str(python),str(ROOT/'scripts/prepare_ua3d_pcgr_recovery_r1.py')],'R0',owner)
        while not (OUT/'implementation_ready.json').exists():resources(owner,'R0');time.sleep(2)
        if not (ASSET/'pretrain/P142_REC1/deploy.pt').exists():
            update_plan('RUNNING','R1','资产准入完成；唯一P142_REC1正常10K PT')
            child('pretrain',[str(python),str(ROOT/'scripts/pretrain_ua3d_pcgr_recovery_r1.py')],'R1',owner)
        update_plan('RUNNING','RECOVER_FT','共同新PT完成；六臂210完整矩阵')
        if not (OUT/'summary.json').exists():
            receipt=child('controller',[str(python),str(ROOT/'scripts/run_ua3d_pcgr_recovery_r1.py')],'RECOVER_FT',owner)
            write(OUT/'controller_complete.json',dict(receipt=str(receipt)))
        update_plan('RUNNING','FINAL_CPU','完整矩阵已保存汇总，最终集中核验')
        if not (OUT/'final_cpu/started.json').exists():
            write(OUT/'final_cpu/started.json',dict(time=now(),matrix_complete=True))
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='')
            child('final_cpu',[str(python),'-m','pytest','-q','tests/test_ua3d_pcgr_recovery_r1.py','-p','no:cacheprovider','--basetemp',str(OUT/'final_cpu/tmp')],'FINAL_CPU',owner,env)
        from src.training.ua3d_pcgr_recovery_r1 import deliver
        deliver();code=0
    except BaseException as exc:
        error=traceback.format_exc();print(error,flush=True)
        failure=dict(status=getattr(exc,'status','STOPPED_ENGINEERING'),error=str(exc),traceback=error,time=now())
        dest=OUT/'failures'/str(time.time_ns());write(dest/'failure.json',failure)
        update_plan(failure['status'],'STOPPED',str(exc));write(OUT/'delivery.json',dict(**failure,budget=budget(),execution_complete=False,formal_status='未完成/不可比较',formal_TEST=0,independent_review='PENDING'))
    write(OUT/f'exits/bootstrap_return-{time.time_ns()}.json',dict(pid=os.getpid(),exit=code,receipt='main return to SystemExit',time=now()))
    return code

if __name__=='__main__':raise SystemExit(main())
