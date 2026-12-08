#!/usr/bin/env python3
"""Single campaign owner, cumulative clock/resources, and real child exits."""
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
OUT=ROOT/'results/ua3d_pcgr_20261111/r1'
LOG=ROOT/'logs/ua3d_pcgr_20261111/r1'
CONFIG=ROOT/'configs/ua3d_pcgr_r1_gpu2.json'
FILES=['configs/ua3d_pcgr_r1_gpu2.json','src/dataset/ua3d_pcgr_r1.py',
       'src/modules/ua3d_pcgr_r1.py','src/training/ua3d_pcgr_r1.py',
       'scripts/prepare_ua3d_pcgr_r1.py','scripts/run_ua3d_pcgr_r1.py',
       'scripts/bootstrap_ua3d_pcgr_r1.py','tests/test_ua3d_pcgr_r1.py']

class Stop(RuntimeError):
    def __init__(self,status,detail):
        self.status=status
        super().__init__(detail)

def read(p):return json.loads(Path(p).read_text())
def write(p,value):
    p=Path(p)
    if not p.resolve().is_relative_to(OUT):raise ValueError('PCGR output boundary')
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+f'.tmp.{os.getpid()}')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    os.replace(tmp,p)

def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def clock():
    c=read(CONFIG);t0=datetime.datetime.fromisoformat(c['t0']).timestamp()
    return dict(t0_unix=t0,t0=c['t0'],prepare_deadline_unix=t0+24*3600,
                training_deadline_unix=t0+84*3600,deadline_unix=t0+96*3600)

def identity(pid=None):
    pid=pid or os.getpid()
    try:
        f=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return dict(pid=pid,ppid=int(f[1]),state=f[0],start_ticks=int(f[19]))
    except (FileNotFoundError,ProcessLookupError):return None

def tree(owner):
    current=identity(owner['pid'])
    if not current or current['start_ticks']!=owner['start_ticks']:raise Stop('STOPPED_WRITER','owner identity lost')
    all_={}
    for p in Path('/proc').iterdir():
        if p.name.isdigit():
            v=identity(int(p.name))
            if v:all_[v['pid']]=v
    selected={owner['pid']}
    while True:
        extra={pid for pid,v in all_.items() if v['ppid'] in selected}
        if extra<=selected:break
        selected|=extra
    return {pid:all_[pid] for pid in selected if pid in all_}

def resources(owner,phase):
    cfg=read(CONFIG);coverage=[];gaps=[];total=0
    for pid,before in tree(owner).items():
        if before['state'] in ('Z','X'):continue
        try:
            fields={s.split(':')[0]:int(s.split()[1])*1024 for s in Path(f'/proc/{pid}/smaps_rollup').read_text().splitlines()
                    if s.startswith(('Pss:','SwapPss:'))}
        except (FileNotFoundError,ProcessLookupError):fields={}
        after=identity(pid)
        if not after or after['state'] in ('Z','X'):continue
        if before['start_ticks']!=after['start_ticks']:raise Stop('STOPPED_WRITER','process identity changed')
        if fields.keys()!={'Pss','SwapPss'}:gaps.append(after)
        else:total+=sum(fields.values());coverage.append(dict(identity=after,**fields))
    mem={s.split(':')[0]:int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines()}
    cg=Path('/sys/fs/cgroup');maximum=(cg/'memory.max').read_text().strip()
    margin=None if maximum=='max' else int(maximum)-int((cg/'memory.current').read_text())
    free=shutil.disk_usage(ROOT).free
    value=dict(time_unix=time.time(),phase=phase,pss_swap_bytes=total,coverage=coverage,gaps=gaps,
               MemAvailable=mem['MemAvailable'],cgroup_margin=margin,disk_free=free)
    write(OUT/'resources.json',value)
    with (OUT/'resources.jsonl').open('a') as f:f.write(json.dumps(value)+'\n')
    if gaps:raise Stop('STOPPED_TELEMETRY','live process PSS coverage missing')
    if total>cfg['pss_swap_limit_bytes'] or mem['MemAvailable']<cfg['min_mem_available_bytes'] or (margin is not None and margin<cfg['min_cgroup_margin_bytes']):
        raise Stop('STOPPED_RESOURCE_MEMORY','PSS/MemAvailable/cgroup contract')
    if free<cfg['limits']['output_bytes']+64*1024**3:raise Stop('STOPPED_RESOURCE_DISK','remaining artifacts +64GiB')
    deadline=clock()['prepare_deadline_unix' if phase in ('prepare','implementation') else 'training_deadline_unix' if phase=='validation' else 'deadline_unix']
    if time.time()>=deadline:raise Stop('STOPPED_CLOCK',phase+' deadline')
    return value

def budget():
    counters=dict(geometry_attempts=0,geometry_complete=0,ft_starts=0,ft_complete=0,
                  epochs_started=0,completed_epochs=0,attempted_updates=0,completed_updates=0,
                  train_presentations=0,validation_presentations=0,sample_queries=0,tower_queries=0,
                  cpu_suites=0,cpu_failed_node_rechecks=0,formal_TEST=0,freeze=0)
    carry=OUT/'recovery_accounting.json'
    if carry.exists():
        for key,value in read(carry).get('lost_evidence_carry',{}).items():
            if key in counters:counters[key]+=value
    geom=OUT/'geometry/consumption.json'
    if geom.exists():
        v=read(geom);counters.update(geometry_attempts=v['attempts'],geometry_complete=v['complete'])
    for root in [OUT/'finetune',*sorted((OUT/'repairs').glob('*/finetune'))] if (OUT/'repairs').exists() else [OUT/'finetune']:
        if root.exists():
            for p in root.glob('*/*/fold*/consumption.json'):
                v=read(p)
                for key in counters:
                    if key in v:counters[key]+=v[key]
    if (OUT/'final_cpu/started.json').exists():counters['cpu_suites']=1
    total=cache=0
    for root in (OUT,LOG):
        for p in root.rglob('*'):
            if p.is_file():
                try:size=p.stat().st_size
                except FileNotFoundError:continue  # active atomic replacement
                total+=size
                if p.is_relative_to(OUT/'geometry'):cache+=size
    counters.update(cache_bytes=cache,training_bytes=total-cache,output_bytes=total)
    counters['elapsed_seconds']=time.time()-clock()['t0_unix']
    write(OUT/'budget.json',counters)
    for k,cap in read(CONFIG)['limits'].items():
        if k in counters and counters[k]>cap:raise Stop('STOPPED_BUDGET',k)
    return counters

def update_plan(status,phase,detail):
    b=budget()
    revision=os.environ.get('PCGR_EXECUTION_REVISION','r1')
    write(OUT/'status.json',dict(plan='UA3D-PCGR-20261111-01',revision='proposal-r1',execution_revision=revision,
        status=status,phase=phase,detail=detail,time=now(),budget=b,clock=clock(),
        implementation_complete=(OUT/'implementation_ready.json').exists(),validation_matrix_complete=b['ft_complete']==210,
        execution_complete=False,dual_field_followup_supported=None,formal_TEST=0,FINAL=None,freeze=0,
        formal_status='未完成/不可比较',independent_review='PENDING'))
    p=ROOT/'CURRENT_PLAN.md';s=p.read_text();lines=s.splitlines()
    for i,line in enumerate(lines):
        if line.startswith('> 状态：'):lines[i]=f'> 状态：**{status} / {revision}**；阶段 {phase}；{now()}。';break
    s='\n'.join(lines)+'\n'
    a='<!-- PCGR_R1_EXECUTION_BEGIN -->';z='<!-- PCGR_R1_EXECUTION_END -->'
    block=(f'{a}\n## 当前执行记录（唯一计划 writer：Sol / {revision}）\n\n'
        f'- 本次用户已明确授权 M1—M3，执行合同为第3—10节；原规划的未授权文字仅为历史快照。\n'
        f'- 当前状态：{status} / {phase}；{detail}\n'
        f'- t0=2026-11-11 13:42:40+08:00；准备截止11-12 13:42:40；训练截止11-15 01:42:40；总截止11-15 13:42:40（北京时间）。\n'
        f'- 缓存 {b["geometry_complete"]}/3646（尝试{b["geometry_attempts"]}）；FT {b["ft_complete"]}/210（启动{b["ft_starts"]}）；attempted updates={b["attempted_updates"]}。\n'
        '- 证据：results/ua3d_pcgr_20261111/r1/；正式性能：未完成/不可比较；FINAL=null、freeze=0、TEST=0；independent_review=PENDING。\n'
        f'{z}')
    if a in s:left,rest=s.split(a,1);s=left+block+rest.split(z,1)[1]
    else:s+='\n'+block+'\n'
    p.write_text(s)

def snapshot(label):
    dest=OUT/'source'/label;dest.mkdir(parents=True,exist_ok=False)
    for name in [*FILES,'CURRENT_PLAN.md','AGENTS.md']:
        src=ROOT/name
        if src.exists():
            target=dest/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,target)

def run_child(label,argv,phase,owner,environment=None):
    write(OUT/'commands'/f'{label}.json',dict(argv=argv,cwd=str(ROOT),time=now(),environment=environment))
    with (LOG/f'{label}.log').open('x') as log:
        p=subprocess.Popen(argv,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=environment)
        start=time.time();error=None;last=0
        try:
            while p.poll() is None:
                if time.monotonic()-last>=10:
                    resources(owner,phase);budget();last=time.monotonic()
                time.sleep(1)
        except BaseException as exc:
            error=exc
            write(OUT/f'{label}_monitor_failure.json',dict(error=repr(exc),traceback=traceback.format_exc()))
            # Cooperative stop; the controller owns only this campaign's children.
            write(OUT/'STOP.json',dict(reason=repr(exc),time=now()))
            if phase!='validation':p.terminate()
        code=p.wait()
    write(OUT/'exits'/f'{label}.json',dict(pid=p.pid,exit=code,started_unix=start,ended_unix=time.time(),receipt='Popen.wait'))
    if error:raise error
    if code:raise Stop('STOPPED_'+phase.upper(),f'{label} exit={code}; see {LOG/label}.log')
    return code

def main():
    if not os.environ.get('TMUX'):raise RuntimeError('tmux Uni-Poly required')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='2':raise RuntimeError('physical GPU2 only')
    OUT.mkdir(parents=True,exist_ok=False);LOG.mkdir(parents=True,exist_ok=False)
    lock=(OUT/'controller.lock').open('x');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    owner=identity();write(OUT/'writer.json',dict(identity=owner,argv=sys.argv,cwd=str(ROOT)))
    shutil.copy2(ROOT/'CURRENT_PLAN.md',OUT/'plan_at_authorization.md')
    write(OUT/'authorization/clock.json',clock());write(OUT/'config.json',read(CONFIG))
    write(OUT/'authorization/user.json',dict(time=now(),scope='Explicit user authorization: UA3D-PCGR-20261111-01 / proposal-r1 M1-M3; sections 3-10',
        authorized=['isolated implementation','unlabelled query cache','six arms x seven tasks x five folds validation','final-only CPU verification','delivery'],
        forbidden=['new PT','conformer/FP/mesh regeneration','formal TEST','R2-R5','early pytest/smoke/benchmark/extra model forward'],
        protected_dirty_worktree=True,cumulative_clock=True))
    write(OUT/'authorization/git.json',dict(branch=subprocess.check_output(['git','branch','--show-current'],text=True).strip(),
        head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),status=subprocess.check_output(['git','status','--short'],text=True),
        diff_stat=subprocess.check_output(['git','diff','--stat'],text=True)))
    snapshot('prepare_r1');code=1
    try:
        update_plan('RUNNING','prepare','已授权；全队列身份/来源准入与固定查询缓存生产')
        run_child('prepare',[sys.executable,str(ROOT/'scripts/prepare_ua3d_pcgr_r1.py')],'prepare',owner)
        update_plan('RUNNING','implementation','查询缓存完成；串行等待实现就绪，未运行测试/额外forward')
        while not (OUT/'implementation_ready.json').exists():
            resources(owner,'implementation');time.sleep(2)
        snapshot('matrix_r1')
        update_plan('RUNNING','validation','210 canonical FT；正式TEST=0')
        run_child('controller',[sys.executable,str(ROOT/'scripts/run_ua3d_pcgr_r1.py')],'validation',owner)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='')
        write(OUT/'final_cpu/started.json',dict(time=now(),complete_matrix_required=True))
        run_child('final_cpu',[sys.executable,'-m','pytest','-q','tests/test_ua3d_pcgr_r1.py','-p','no:cacheprovider',
            '--basetemp',str(OUT/'final_cpu/tmp')],'final',owner,env)
        from src.training.ua3d_pcgr_r1 import deliver
        deliver(True);code=0
    except BaseException as exc:
        error=traceback.format_exc();print(error,flush=True)
        write(OUT/'first_failure.json',dict(status=getattr(exc,'status','STOPPED_ENGINEERING'),error=str(exc),traceback=error,time=now()))
        update_plan(getattr(exc,'status','STOPPED_ENGINEERING'),'stopped',str(exc))
        write(OUT/'delivery.json',dict(status=getattr(exc,'status','STOPPED_ENGINEERING'),execution_complete=False,
            error=str(exc),budget=budget(),formal_status='未完成/不可比较',formal_TEST=0,FINAL=None,freeze=0,independent_review='PENDING'))
    write(OUT/'exits/bootstrap_return.json',dict(pid=os.getpid(),exit=code,receipt='main return to SystemExit',time=now()))
    return code

def recover():
    """One isolated engineering recovery; original failed sources/exits untouched."""
    if not os.environ.get('TMUX') or os.environ.get('CUDA_VISIBLE_DEVICES')!='2':raise RuntimeError('tmux/GPU2')
    revision='init_config_r2';os.environ['PCGR_EXECUTION_REVISION']=revision
    repair=OUT/'repairs'/revision;repair.mkdir(parents=True,exist_ok=False)
    lock=(OUT/'controller.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    old=read(OUT/'writer.json')['identity'];live=identity(old['pid'])
    if live and live['start_ticks']==old['start_ticks'] and live['state']!='Z':raise Stop('STOPPED_WRITER','original owner still alive')
    for name in ('status.json','jobs.json','budget.json','delivery.json','first_failure.json','controller_failure.json','STOP.json'):
        if (OUT/name).exists():
            target=repair/'original_failure_scene'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(OUT/name,target)
    if read(OUT/'exits/controller.json')['exit']!=1 or int((OUT/'exits/tmux_shell.exit').read_text())!=1:raise Stop('STOPPED_SOURCE','original real exit not retained')
    repaired={}
    for fold in range(4):
        old_unit=OUT/'finetune/B0_MATCH/egc'/f'fold{fold}'
        c=read(old_unit/'consumption.json')
        if any(c[k]!=0 for k in ('epochs_started','attempted_updates','train_presentations','validation_presentations')):raise Stop('STOPPED_SOURCE','expected configuration-only failures')
        if read(OUT/'exits'/f'B0_MATCH-egc-{fold}.json')['exit']!=1:raise Stop('STOPPED_SOURCE','original worker exit')
        repaired[f'B0_MATCH/egc/{fold}']=str(repair/'finetune/B0_MATCH/egc'/f'fold{fold}')
    write(OUT/'attempt_map.json',dict(revision=revision,repaired=repaired,all_other_units='first canonical attempt under original root',cumulative_clock=clock()))
    write(repair/'recovery.json',dict(revision=revision,reason='dict(**cfg, formal_TEST=0) duplicated the pre-existing formal_TEST key before model construction',
        fix='reuse fixed config formal_TEST=0; no scientific value changed',original_ft_starts=4,original_epochs=0,original_updates=0,
        retries=4,total_ft_start_cap=214,clock_reset=False,source_cache_reused=True,time=now(),identity=identity()))
    write(repair/'writer.json',dict(identity=identity(),argv=sys.argv,cwd=str(ROOT)))
    # Original stop receipt was copied above; current cooperative-stop marker ends here.
    (OUT/'STOP.json').unlink();snapshot(revision);owner=identity();code=1
    try:
        update_plan('RUNNING','validation','init_config_r2：隔离恢复4次配置错误启动；累计214次FT启动上限和原时钟不变')
        run_child('controller_init_config_r2',[sys.executable,str(ROOT/'scripts/run_ua3d_pcgr_r1.py')],'validation',owner)
        write(OUT/'execution_manifest.json',dict(execution_revision=revision,successful_controller_receipt=str(OUT/'exits/controller_init_config_r2.json'),
            original_failed_controller_receipt=str(OUT/'exits/controller.json'),attempt_map=str(OUT/'attempt_map.json'),t0_unchanged=True))
        write(OUT/'final_cpu/started.json',dict(time=now(),complete_matrix_required=True))
        run_child('final_cpu',[sys.executable,'-m','pytest','-q','tests/test_ua3d_pcgr_r1.py','-p','no:cacheprovider','--basetemp',str(OUT/'final_cpu/tmp')],
                  'final',owner,dict(os.environ,CUDA_VISIBLE_DEVICES=''))
        from src.training.ua3d_pcgr_r1 import deliver
        deliver(True);code=0
    except BaseException as exc:
        error=traceback.format_exc();print(error,flush=True)
        write(repair/'failure.json',dict(status=getattr(exc,'status','STOPPED_ENGINEERING'),error=str(exc),traceback=error,time=now()))
        update_plan(getattr(exc,'status','STOPPED_ENGINEERING'),'stopped',str(exc))
        write(OUT/'delivery.json',dict(status=getattr(exc,'status','STOPPED_ENGINEERING'),execution_complete=False,error=str(exc),budget=budget(),
            formal_status='未完成/不可比较',formal_TEST=0,FINAL=None,freeze=0,independent_review='PENDING'))
    write(repair/'exits/bootstrap_return.json',dict(pid=os.getpid(),exit=code,receipt='main return to SystemExit',time=now()))
    return code

def closeout_deleted_roots():
    """Account for user-deleted evidence without refunding consumption."""
    if not os.environ.get('TMUX'):raise RuntimeError('tmux required')
    repair=OUT/'repairs/deleted_roots_r3';repair.mkdir(parents=True,exist_ok=True)
    known=[1954001,1954005,1954045,1954051,1954071,1954077]
    for pid in known:
        if identity(pid):raise Stop('STOPPED_WRITER',f'owned process still present: {pid}')
    lock=(OUT/'controller.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.environ['PCGR_EXECUTION_REVISION']='deleted_roots_r3'
    original_observed=dict(
        note='Reconstructed ONLY from tool results observed earlier in this chat. Original files were deleted by the user; this is not a replacement original OS receipt.',
        geometry=dict(status='COMPLETE',structures=3646,attempts=3646,records=5875,available=5860,missing_3d=15,seconds=169.73502039909363,bytes=1949448940),
        prepare_exit=dict(pid=1948243,exit=0,started_unix=1794376054.418869,ended_unix=1794376231.8707986,receipt_observed='Popen.wait'),
        first_controller_exit=dict(pid=1952860,exit=1,started_unix=1794376723.0447786,ended_unix=1794376740.108441),
        first_four_startup_failures=dict(count=4,epochs_started=0,attempted_updates=0,forward_presentations=0,
            pids=[1952895,1952900,1952916,1952921],reason='duplicate formal_TEST keyword; exit1 for all four verified by init_config_r2 admission'),
        full_cohort=dict(records=5875,missing_3d=15,roles=dict(train=18786,validation=4714,test=5875),updates_per_epoch_35=800),
        deleted=['original P142_A deploy','35 HEAD sources','materialized input cache','SURF mesh/mapping/radii',
                 '3646 new PCGR query caches','initial authorization/source snapshots/receipts','original FT logs/history','locked local wheel environment'])
    write(repair/'observed_before_deletion.json',original_observed)
    write(OUT/'recovery_accounting.json',dict(reason='user explicitly confirmed manual deletion of results and logs',
        lost_evidence_carry=dict(geometry_attempts=3646,geometry_complete=3646,ft_starts=4),
        evidence=str(repair/'observed_before_deletion.json'),clock_reset=False,cost_refund=False,
        current_geometry_cache_present=0,geometry_complete_means_historical_production_not_present_availability=True))
    write(OUT/'config.json',read(CONFIG));write(OUT/'authorization/clock.json',clock())
    write(OUT/'authorization/reconstructed_scope.json',dict(source='user messages in this session',
        first_authorization='M1-M3 under proposal-r1 sections3-10; no PT/FP/conformer/mesh regeneration or TEST; cumulative budget and t0 fixed',
        steering='User confirmed manual deletion of results and logs and requested continuation',
        interpretation='Recover original sources if available. No change to scientific sources or hard caps inferred.',original_authorization_file_deleted=True))
    write(repair/'writer.json',dict(identity=identity(),argv=sys.argv,cwd=str(ROOT)))
    snapshot('retained_source_after_deletion_r3')
    checks={k:(ROOT/read(CONFIG)[k]).exists() for k in ('pt','heads','input_cache','surface')}
    write(repair/'source_inventory.json',dict(time=now(),registered_paths_present=checks,
        inspected_backup_locations=['/root/workspace','/tmp','/root/.cache','/root/dsh-backup','/root/data','/root/shared_data','/root/ws','/data'],
        registered_source_backup_found=False,unrelated_old_checkpoints_not_substituted=True))
    b=budget();receipts={};units=[]
    for fold in range(4):
        p=OUT/f'repairs/init_config_r2/finetune/B0_MATCH/egc/fold{fold}'
        c=read(p/'consumption.json');e=read(OUT/f'exits/B0_MATCH-egc-{fold}.json')
        if e['pid']!=c['identity']['pid'] or e['exit']!=1:raise Stop('STOPPED_EXIT_AUDIT','surviving worker exit')
        units.append(dict(path=str(p),fold=fold,status=c['status'],epochs_started=c['epochs_started'],completed_epochs=c['completed_epochs'],
            attempted_updates=c['attempted_updates'],completed_updates=c['completed_updates'],resume_present=(p/'resume.pt').exists(),
            best_present=(p/'best.pt').exists(),history_present=(p/'history.jsonl').exists(),exit=e))
        receipts[f'B0_MATCH/egc/{fold}']=e
    receipts['controller']=read(OUT/'exits/controller_init_config_r2.json')
    receipts['bootstrap_return']=read(OUT/'repairs/init_config_r2/exits/bootstrap_return.json')
    receipts['tmux_shell_exit']=int((OUT/'repairs/init_config_r2/exits/tmux_shell.exit').read_text())
    jobs=read(OUT/'jobs.json');write(repair/'jobs_at_stop.json',jobs)
    write(OUT/'jobs.json',dict(active=[],completed=[],canonical_complete=0,interrupted=units,not_started=206,status='STOPPED_MISSING_SOURCES',time=now()))
    update_plan('STOPPED_MISSING_SOURCES','source_recovery','用户删除results/logs；原PT/HEAD/INPUT/SURF/查询缓存及部分证据缺失；没有可核实备份，原科学边界下不能续训')
    status=read(OUT/'status.json');status.update(implementation_complete=False,implementation_level='isolated source written and AST inspected; geometry production completed before deletion; full integration/final suite not completed',
        validation_matrix_complete=False,execution_complete=False,geometry_produced_before_deletion=3646,geometry_currently_present=0,
        direct_user_input_required='restore registered sources/evidence or explicitly authorize a revised campaign; no original-source substitution',
        performance_pass=None,matched_performance_pass=None,cross_pt_stability_pass=None,target_met=None)
    write(OUT/'status.json',status)
    delivery=dict(status,units=units,true_exits=receipts,source_inventory=checks,
        next_step=dict(original_sources_and_cache_restore_required=True,
            ft_start_total_if_four_interrupted_fits_are_relaunched=218,original_ft_start_cap=214,
            query_build_attempts_if_all_deleted_queries_are_rebuilt=7292,original_query_build_attempt_cap=3662,
            resume_limitations='epoch12 resume survives; per-epoch history and three BEST/prediction sets are absent; epoch12 resume is not the PT endpoint or original HEAD',
            new_PT_or_mesh_rebuild_authorized=False),
        tests=dict(cpu_suites=0,reason='matrix interrupted; section9.3 prohibits final suite before210 fits',smoke=0,benchmark=0,extra_model_forward=0),
        user_deletion=True,formal_status='未完成/不可比较')
    write(OUT/'delivery.json',delivery);write(repair/'incident.json',delivery)
    text=(
        '# UA3D-PCGR-20261111-01 / proposal-r1 — deletion closeout r3\n\n'
        '状态：STOPPED_MISSING_SOURCES。用户确认手动删除results和logs；已按要求查找原来源备份，但未找到登记P142_A/35HEAD/INPUT/SURF及本轮查询缓存。\n\n'
        '隔离实现代码保留；静态语法检查已做；几何缓存曾完成3646/3646（约1.816GiB、准备exit0），现已删除。该生产事实仅由删除前本会话工具回执重建，不冒充现存原始证据。\n\n'
        f'FT累计启动{b["ft_starts"]}/214：4次配置接口失败＋4个B0_MATCH/Egc/fold0-3中断；完整canonical fits=0/210。'
        f'epoch启动/完成={b["epochs_started"]}/{b["completed_epochs"]}；attempted/completed updates={b["attempted_updates"]}/{b["completed_updates"]}；'
        f'train/validation presentations={b["train_presentations"]}/{b["validation_presentations"]}。计费与t0未重置。\n\n'
        '4个训练worker、修订controller和外层shell真实exit均为1；当前无本周期GPU进程。存留4份epoch12 resume及1份BEST；日志/history与其余BEST/预测和来源被删，不能视作完整可恢复单元。\n\n'
        '未运行pytest/smoke/benchmark/额外模型前向或正式TEST；矩阵中断故按第9.3节不启动最终CPU suite。六臂macro与几何准入均未完成。\n\n'
        '后续需恢复原来源及完整运行证据；如需重建全部查询，累计构建尝试至少7292＞3662；如重启4个中断fits，总FT启动至少218＞214，须明确修订预算。新PT/重建网格仍超出本轮合同。\n\n'
        '正式性能：未完成/不可比较；FINAL=null、freeze=0、formal_TEST=0、independent_review=PENDING。R2—R5未执行。\n\n'
        '证据：delivery.json、budget.json、repairs/deleted_roots_r3/incident.json、exits/。\n')
    (OUT/'delivery_summary.md').write_text(text)
    with (ROOT/'PROJECT_HISTORY.md').open('a') as f:
        f.write(f'\n## {now()} — UA3D-PCGR-20261111-01 / deletion-closeout-r3\n\n'
            '状态STOPPED_MISSING_SOURCES；本轮曾完成3646查询缓存，随后用户手动删除results/logs（包含P142_A、HEAD、INPUT、SURF与运行证据）。'
            f'完整FT=0/210，累计启动8、epoch52/48、updates4516；4个Egc fits中断，CPU suite/冻结/TEST均0，正式性能未完成/不可比较，independent_review=PENDING。'
            '部分计费事实由删除前本会话工具回执重建，不视为原始产物复原；指定BASE身份及历史数值不变，历史证据缺失不改写旧结论。'
            '证据：results/ua3d_pcgr_20261111/r1/delivery_summary.md、delivery.json、repairs/deleted_roots_r3/incident.json。\n')
    write(repair/'closeout_return.json',dict(exit=0,meaning='incident accounting and delivery only; training remains stopped',time=now()))
    return 0

if __name__=='__main__':
    raise SystemExit(closeout_deleted_roots() if '--closeout-deletion' in sys.argv else recover() if '--recover' in sys.argv else main())
