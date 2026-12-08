#!/usr/bin/env python3
"""Serial GPU0 controller for the fixed PT midpoint experiment."""
from src.training import seed_policy
import datetime
import fcntl
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.ptmid_config import load_config
CFG = load_config(ROOT)
OUT, LOG = ROOT/CFG['output'], ROOT/CFG['logs']
SOURCE, PARENT = (ROOT/CFG[key] for key in ('source','parent'))
TASKS, FOLDS, ARMS = CFG['tasks'], CFG['folds'], CFG['arms']
ACTIVE = None
NEXT_REPORT = 0.0


def read(path):
    return json.loads(Path(path).read_text())


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    os.replace(tmp,path)


class Stop(RuntimeError):
    def __init__(self,kind,detail):
        super().__init__(detail);self.kind=kind


def failure_kind(log):
    if 'OutOfMemoryError' in log or 'CUDA out of memory' in log:
        return 'RESOURCE_OOM'
    if any(s in log for s in ('FloatingPointError','nonfinite','non-finite','NaN','Inf detected')):
        return 'NUMERICAL'
    if any(s in log for s in ('schema','checkpoint','identity mismatch','canonical alias','row/key')):
        return 'IDENTITY'
    if 'budget' in log:
        return 'BUDGET'
    return 'ENGINEERING'


def environment(gpu=False):
    env=os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='0' if gpu else '',WORLD_SIZE='1',CUDA_DEVICE_ORDER='PCI_BUS_ID',
        CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONHASHSEED=seed_policy.hash_seed(),OMP_NUM_THREADS='1',
        MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
        NUMEXPR_MAX_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    return env


def plan_state(status, detail):
    path = ROOT/'CURRENT_PLAN.md'
    plan = path.read_text()
    start, end = '<!-- PTMID_STATUS_START -->', '<!-- PTMID_STATUS_END -->'
    if CFG['plan'] not in plan or CFG['revision'] not in plan or plan.count(start) != 1 or plan.count(end) != 1:
        raise Stop('WRITER_CONFLICT', 'PTMID status markers changed')
    a, b = plan.index(start)+len(start), plan.index(end)
    update = (f"\n**{datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')}** "
        f"`{status}`。{detail}。独立审查 PENDING。[运行账本]({CFG['output']}/status.json)\n")
    tmp = path.with_name('.CURRENT_PLAN.ptmid-r1.status.tmp')
    with tmp.open('x') as f:
        f.write(plan[:a] + update + plan[b:])
    if path.read_text() != plan:
        tmp.unlink()
        raise Stop('WRITER_CONFLICT', 'CURRENT_PLAN changed during write')
    os.replace(tmp, path)


def usage():
    jobs = read(OUT/'jobs.json')
    result = dict(pt_starts=0, pt_attempted_updates=0, ft_starts=0, ft_completed=0,
        ft_attempted_updates=0, ft_completed_updates=0, epochs_started=0, completed_epochs=0,
        train_rows=0, validation_rows=0, test_starts=0, test_completed=0, test_rows=0,
        ft_restarts=0, test_retries=0, final_cpu_suites=int((OUT/'final_cpu/started.json').exists()))
    result.update(pt_completed_updates=0, pt_micros=0, pt_presentations=0)
    for j in jobs:
        if j['kind'] == 'pt':
            result['pt_starts'] += 1
            path = Path(j['folder'])/'consumption.json'
            consumption = read(path) if path.exists() else {}
            for key, source in (('pt_attempted_updates', 'attempted_updates'),
                ('pt_completed_updates', 'completed_updates'), ('pt_micros', 'consumed_micros'),
                ('pt_presentations', 'presentations')):
                result[key] += consumption.get(source, 0)
        if j['kind'] not in ('train','test'):
            continue
        is_ft = j['kind'] == 'train'
        phase = 'ft' if is_ft else 'test'
        result[phase+'_starts'] += 1
        result['ft_restarts' if is_ft else 'test_retries'] += int(j['attempt'] > 1)
        path = Path(j['folder'])/'consumption.json'
        c = read(path) if path.exists() else {}
        result[phase+'_completed'] += int(j['exit'] == 0 and c.get('status') == 'COMPLETE')
        if is_ft:
            for k in ('attempted_updates','completed_updates','epochs_started','completed_epochs','train_rows','validation_rows'):
                result[('ft_' if k.endswith('updates') else '')+k] += c.get(k, 0)
        else:
            result['test_rows'] += c.get('test_rows', 0)
    result['total_attempted_updates'] = result['pt_attempted_updates'] + result['ft_attempted_updates']
    if 'previous' in CFG:
        previous = read(ROOT/CFG['previous']/'budget.json')
        result = {key:value+previous[key] for key,value in result.items()}
    return result

def check_budget(b):
    for key, limit in CFG['limits'].items():
        if b[key] > limit:
            raise Stop('BUDGET', f'{key} hard budget')


def state(phase,status='RUNNING',detail='',kind=None):
    global NEXT_REPORT
    b=usage()
    if status != 'RUNNING' or time.monotonic() >= NEXT_REPORT:
        print(json.dumps(dict(time_unix=time.time(), phase=phase, status=status,
            detail=detail, budget=b), ensure_ascii=False), flush=True)
        NEXT_REPORT = time.monotonic() + 1800
    write(OUT/'budget.json',dict(**b,limits=CFG['limits'],
        source_history=CFG['historical_consumption'],source_line_attempted=CFG['historical_consumption']['source_attempted_updates']+b['total_attempted_updates'],
        source_line_completed=CFG['historical_consumption']['source_completed_updates']+b['ft_completed_updates']+b['pt_completed_updates'],updated_unix=time.time()))
    write(OUT/'status.json',dict(plan=CFG['plan'],revision=CFG['revision'],status=status,phase=phase,detail=detail,
        failure_kind=kind,updated_unix=time.time(),independent_review='PENDING',
        formal_status='COMPLETE' if b['test_completed']==105 else '未完成/不可比较'))


def gpu():
    row=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid,memory.total,memory.used,memory.free',
        '--format=csv,noheader,nounits'],text=True,timeout=10).strip().split(', ')
    if row[0]!=CFG['gpu_uuid']:
        raise Stop('IDENTITY','GPU0 UUID mismatch')
    return dict(uuid=row[0],total=int(row[1])*2**20,used=int(row[2])*2**20,free=int(row[3])*2**20)


def process_tree(pid):
    found=[pid]
    for current in found:
        try:found.extend(map(int,Path(f'/proc/{current}/task/{current}/children').read_text().split()))
        except FileNotFoundError:pass
    return found


def resources(gpu_active=False):
    mem={s.split(':')[0]:int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines()}
    fields = ('Pss','Pss_Anon','Pss_File','Pss_Shmem','SwapPss')
    pss = 0
    processes = []
    for pid in process_tree(os.getpid()):
        proc = Path(f'/proc/{pid}')
        try:
            totals = {}
            for line in (proc/'smaps_rollup').read_text().splitlines():
                key, _, value = line.partition(':')
                if key in fields:
                    totals[key+'_bytes'] = int(value.split()[0])*1024
            for line in (proc/'status').read_text().splitlines():
                key, _, value = line.partition(':')
                if key in ('VmLck','VmPin'):
                    totals[key+'_bytes'] = int(value.split()[0])*1024
            if 'Pss_bytes' not in totals:
                continue
            pss += totals['Pss_bytes'] + totals['SwapPss_bytes']
            processes.append(dict(pid=pid, **totals))
        except (FileNotFoundError,ProcessLookupError):
            continue
    rel=next(s.split(':',2)[2] for s in Path('/proc/self/cgroup').read_text().splitlines() if s.startswith('0::'))
    cg=Path('/sys/fs/cgroup')/rel.lstrip('/')
    if not (cg/'memory.max').exists():cg=Path('/sys/fs/cgroup')
    lim=(cg/'memory.max').read_text().strip()
    margin=None if lim=='max' else int(lim)-int((cg/'memory.current').read_text())
    x=dict(time_unix=time.time(),pss_swap_pss=pss,mem_available=mem['MemAvailable'],disk_free=shutil.disk_usage(ROOT).free,
        cgroup_remaining=margin,gpu=gpu() if gpu_active else None,
        processes=processes,phase=ACTIVE[2]['kind'] if ACTIVE else 'between_jobs',nvml_process_peak_available=False)
    if gpu_active and ACTIVE and ACTIVE[2]['kind'] in ('train','test','pt'):
        p, _, job_entry = ACTIVE
        row = subprocess.check_output(['nvidia-smi', '-i', '0',
            '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
            text=True, timeout=10).strip()
        observed = {int(pid): int(mib)*2**20 for line in row.splitlines()
                    if len(fields := line.split(', ')) == 2
                    for pid, mib in [fields] if pid.isdecimal() and mib.isdecimal()}
        peaks = read(OUT/'gpu_peaks.json')
        if p.pid in observed:
            peak = observed[p.pid]
            phase = {'train':'ft_bytes','test':'test_bytes','pt':'pt_bytes'}[job_entry['kind']]
            peaks['current_worker_bytes'] = max(peaks['current_worker_bytes'], peak)
            peaks[phase] = max(peaks[phase], peak)
            write(OUT/'gpu_peaks.json', peaks)
            x.update(nvml_process_peak_available=True, worker_bytes=peak)
    with (OUT/'resources.jsonl').open('a') as f:f.write(json.dumps(x)+'\n')
    if pss>64*2**30 or x['mem_available']<32*2**30 or x['disk_free']<256*2**30 or (margin is not None and margin<8*2**30):
        raise Stop('RESOURCE','RAM/disk/cgroup contract')
    return x


def entry(folder,job,revision):
    folder=Path(folder);met=read(folder/'metrics.json');config=read(folder/'config.json');cons=read(folder/'consumption.json')
    if job['exit']!=0 or cons['status']!='COMPLETE' or cons['completed_epochs']!=70 or met['status']!='COMPLETE' or met['config']!=config:
        raise Stop('IDENTITY','canonical completeness/config/exit')
    if config['arm'] not in ARMS or (config['seed'],config['batch'],config['workers'])!=(42,24,0):
        raise Stop('IDENTITY','canonical estimator configuration')
    if not (folder/'best.pt').is_file() or not (folder/'validation_best.npz').is_file():
        raise Stop('IDENTITY','canonical artifact absent')
    history = [json.loads(line) for line in (folder/'history.jsonl').read_text().splitlines()]
    best = min(history, key=lambda row: row['validation']['rmse'])
    if (len(history), best['epoch'], best['validation']) != (
        70, met['BEST']['epoch'], {k:met['BEST'][k] for k in ('r2','rmse','mae')}):
        raise Stop('IDENTITY','canonical BEST mismatch')
    return dict(folder=str(folder),best=str(folder/'best.pt'),validation=str(folder/'validation_best.npz'),
        config=config,scaler=met['scaler'],epoch=met['BEST']['epoch'],metrics=met['BEST'],source_revision=revision,
        job=dict(pid=job['pid'],exit=job['exit'],started_unix=job['started_unix'],ended_unix=job['ended_unix']))


def prepare():
    import torch
    from src.modules.ua3d_stability import versions
    from src.modules.ua3d_base_ptmid_r1 import prepare_midpoint
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    previous = read(PARENT/'selection/decision.json')
    history = read(PARENT/'budget.json')
    if (history['source_line_attempted'],history['source_line_completed']) != tuple(
            CFG['historical_consumption'][key] for key in ('source_attempted_updates','source_completed_updates')):
        raise Stop('IDENTITY','historical consumption mismatch')
    canonical = read(PARENT/'registry/canonical.json')
    keys = {f'{t}/{f}' for t in TASKS for f in FOLDS}
    if set(canonical['C00']) != keys or any('P_FP/'+key not in canonical['units'] for key in keys):
        raise Stop('IDENTITY','historical reference matrix')
    a = SOURCE/'pretrain/R42_A/deploy.pt'
    b = PARENT/'pretrain/P_FP/deploy.pt'
    head = torch.load(canonical['C00']['eea/0']['head'],map_location='cpu',weights_only=False)
    midpoint = prepare_midpoint(a,b,head)
    initial = OUT/'initialization/midpoint.pt'
    initial.parent.mkdir()
    torch.save(midpoint,initial)
    write(OUT/'registry/canonical.json',dict(C00=canonical['C00'],units={}))
    write(OUT/'source_qualification.json',dict(sources=[str(a),str(b)], alpha=.5,
        tensor_count=len(midpoint['state_dict']), historical_C00=previous['control'],
        historical_P_FP=previous['candidates']['P_FP']['validation'], prepared_unix=time.time()))
    write(OUT/'environment.json',versions())


def reserve(kind, args):
    b = usage()
    extra = {}
    if kind == 'train':
        reg = read(OUT/'registry/canonical.json')
        runs = ('C0_GPU0','MID50','MID50_REPRO')
        for pending in runs:
            for task in TASKS:
                for fold in FOLDS:
                    if f'{pending}/{task}/{fold}' in reg['units']:
                        continue
                    alias = reg['C00'][f'{task}/{fold}']
                    updates = 70 * math.ceil(alias['train_rows'] / 24)
                    need = dict(ft_starts=1, ft_attempted_updates=updates, epochs_started=70,
                        train_rows=70 * alias['train_rows'], validation_rows=70 * alias['validation_rows'],
                        total_attempted_updates=updates)
                    for key, value in need.items():
                        extra[key] = extra.get(key, 0) + value
    elif kind == 'test':
        frozen = read(OUT/'selection/final_frozen.json')['units']
        path = OUT/'registry/formal.json'
        finished = read(path) if path.exists() else {}
        remaining = [unit for key, unit in frozen.items() if key not in finished]
        extra = dict(test_starts=len(remaining), test_rows=sum(len(unit['test_indices']) for unit in remaining))
    check_budget({key: used + extra.get(key, 0) for key, used in b.items()})


def job(kind,args=(),attempt=1):
    global ACTIVE
    if ACTIVE is not None:raise Stop('WRITER_CONFLICT','single worker occupied')
    gpu_work = kind in ('train','test')
    if gpu_work:
        while True:
            reserve(kind,args)
            x = resources(gpu_active=True)
            peaks = read(OUT/'gpu_peaks.json')
            peak = peaks[{'train':'ft_bytes','test':'test_bytes','pt':'pt_bytes'}[kind]]
            threshold = max(8*2**30, 1.25*peak+2*2**30)
            if x['gpu']['free'] >= threshold:
                with (OUT/'admissions.jsonl').open('a') as f:
                    f.write(json.dumps(dict(kind=kind,args=list(args),attempt=attempt,time_unix=time.time(),
                        free_gpu_bytes=x['gpu']['free'],threshold_bytes=threshold,sampled_nvml_peak_bytes=peak))+'\n')
                peaks['current_worker_bytes'] = 0
                write(OUT/'gpu_peaks.json', peaks)
                break
            state('admission', detail=f'waiting GPU0 free >= {threshold}')
            time.sleep(5)

    reserve(kind,args)
    if kind=='cpu':cmd=[sys.executable,'-m','pytest','-q','tests/test_ua3d_base_ptmid_r1.py','-p','no:cacheprovider']
    else:cmd=[sys.executable,str(Path(__file__).resolve()),'worker',kind,*map(str,args),*([str(attempt)] if kind in ('train','test') else [])]
    name='-'.join((kind,*map(str,args),'attempt'+str(attempt)))
    log=LOG/(name+'.log');log.parent.mkdir(parents=True,exist_ok=True);stream=log.open('x')
    p=subprocess.Popen(cmd,cwd=ROOT,env=environment(gpu_work),stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    folder=OUT/('finetune' if kind=='train' else 'formal')/args[0]/args[1]/f'fold{args[2]}'/f'attempt{attempt}' if args else OUT
    e=dict(kind=kind,args=list(args),attempt=attempt,pid=p.pid,command=cmd,cwd=str(ROOT),log=str(log),folder=str(folder),physical_gpu=0 if gpu_work else None,started_unix=time.time(),exit=None)
    ACTIVE=(p,stream,e)
    jobs=read(OUT/'jobs.json');jobs.append(e);write(OUT/'jobs.json',jobs)
    while p.poll() is None:
        resources(gpu_active=gpu_work)
        check_budget(usage())
        state(kind,detail=name)
        time.sleep(5)
    stream.close();e.update(exit=p.returncode,ended_unix=time.time())
    jobs=read(OUT/'jobs.json');jobs[-1]=e;write(OUT/'jobs.json',jobs);ACTIVE=None
    if e['exit']!=0:
        text=log.read_text();e['failure_kind']=failure_kind(text);jobs[-1]=e;write(OUT/'jobs.json',jobs)
        first=OUT/'first_failure.json'
        if not first.exists():write(first,dict(job=e,error=text,recorded_unix=time.time()))
    check_budget(usage())
    return e


def execute(kind,args):
    attempt=1
    while True:
        e=job(kind,args,attempt)
        if e['exit']==0:
            registry=read(OUT/'registry/canonical.json')
            if kind=='train':
                key='/'.join(map(str,args))
                if key in registry['units']:raise Stop('WRITER_CONFLICT','canonical already registered')
                registry['units'][key]=entry(e['folder'],e,CFG['revision']);write(OUT/'registry/canonical.json',registry)
            else:
                path=OUT/'registry/formal.json';formal=read(path) if path.exists() else {}
                key='/'.join(map(str,args))
                if key in formal:raise Stop('WRITER_CONFLICT','formal already registered')
                formal[key]=dict(folder=e['folder'],job=e);write(path,formal)
            return
        b=usage();count=b['ft_restarts' if kind=='train' else 'test_retries']
        limit=CFG['ft_restarts' if kind=='train' else 'test_retries']
        # Only a resource failure is retried without a source revision; never retry a quality/numerical failure.
        if e['failure_kind']!='RESOURCE_OOM' or count>=limit:
            raise Stop(e['failure_kind'],f'{kind} {args} exit {e["exit"]}; {e["log"]}')
        attempt+=1


def select():
    import numpy as np
    from src.training.ua3m_paperfuse import summary
    from src.training.ua3d_base_ptmid_r1 import resolve_unit

    registry = read(OUT/'registry/canonical.json')
    values = {}
    for arm in ARMS:
        scores = {t: [] for t in TASKS}
        for t in TASKS:
            for f in FOLDS:
                unit = resolve_unit(arm,t,f,registry)
                alias = registry['C00'][f'{t}/{f}']
                with np.load(unit['validation'],allow_pickle=False) as a, np.load(alias['validation'],allow_pickle=False) as c:
                    if any(not np.array_equal(a[k],c[k]) for k in ('indices','sample_keys','availability','y_true')):
                        raise Stop('IDENTITY',f'{arm} validation row mismatch {t}/{f}')
                if unit['scaler'] != alias['scaler']:
                    raise Stop('IDENTITY',f'{arm} scaler mismatch {t}/{f}')
                scores[t].append(unit['metrics']['r2'])
        values[arm] = summary(scores)
    control, value = values['C0_GPU0'], values['MID50']
    def compare(reference):
        deltas = {t:value['tasks'][t]['mean']-reference['tasks'][t]['mean'] for t in TASKS}
        excluded = [float(np.mean([value['tasks'][t]['folds'][f]-reference['tasks'][t]['folds'][f]
            for t in TASKS for f in FOLDS if f!=drop])) for drop in FOLDS]
        return dict(gain=value['macro']-reference['macro'], task_deltas=deltas, leave_fold_out_gains=excluded)
    matched = compare(control)
    gates = dict(macro=matched['gain']>=.005, task_floor=min(matched['task_deltas'].values())>=-.010,
                 leave_one_fold=min(matched['leave_fold_out_gains'])>0)
    selected = 'MID50' if all(gates.values()) else None
    qualified = read(OUT/'source_qualification.json')
    comparisons = {ref:compare(qualified[ref]) for ref in ('historical_C00','historical_P_FP')}
    candidates = dict(MID50=dict(validation=value,**matched,gates=gates,eligible=selected is not None))
    write(OUT/'selection/decision.json',dict(candidates=candidates,selected=selected,
        control=control,auxiliary=comparisons,selected_unix=time.time(),new_candidate_test_reads=0))
    return selected

def confirm(winner):
    import numpy as np
    import torch
    torch.set_num_threads(1)
    from src.modules.ua3d_base_scratch3_r1 import exact_compare
    from src.training.ua3d_base_ptmid_r1 import resolve_unit
    checks=[]
    for t in TASKS:
        for f in FOLDS:
            a,b=(resolve_unit(r,t,f) for r in (winner,winner+'_REPRO'))
            pa,pb=(torch.load(x['best'],map_location='cpu',weights_only=False) for x in (a,b))
            with np.load(a['validation'],allow_pickle=False) as xa,np.load(b['validation'],allow_pickle=False) as xb:
                predictions=exact_compare(dict(xa),dict(xb))
            checks.append(dict(task=t,fold=f,parameters=exact_compare(pa['state_dict'],pb['state_dict']),
                predictions=predictions,metrics=exact_compare(a['metrics'],b['metrics'])))
            del pa,pb
    passed=all(x[k]['equal'] for x in checks for k in ('parameters','predictions','metrics'))
    write(OUT/'selection/confirmation.json',dict(passed=passed,checks=checks,extra_forwards=0,checked_unix=time.time()))
    if not passed and 'fixed_candidate' not in CFG:raise Stop('REPRODUCIBILITY','same-seed BEST/validation mismatch')


def freeze(winner):
    from src.dataset.ua3d_pcgr_recovery_r1 import InputCache
    from src.training.ua3d_base_ptmid_r1 import resolve_unit
    cache=InputCache(ROOT/CFG['readonly_downstream_cache'])
    try:
        entries={}
        for run in ('C0_GPU0',winner,winner+'_REPRO'):
            for t in TASKS:
                split=read(ROOT/CFG['source_split']/f'{t}.json')
                for f in FOLDS:
                    x=resolve_unit(run,t,f);indices=sorted(split['folds'][f]['test_indices'])
                    entries[f'{run}/{t}/{f}']=dict(path=x['best'],config=x['config'],epoch=x['epoch'],scaler=x['scaler'],
                        test_indices=indices,test_keys=[cache.mapping[t][i]['key'] for i in indices])
        if (OUT/'selection/final_frozen.json').exists() or usage()['test_starts']:
            raise Stop('WRITER_CONFLICT','freeze once before TEST')
        write(OUT/'selection/final_frozen.json',dict(plan=CFG['plan'],FINAL=winner,frozen_unix=time.time(),units=entries,
            C00=read(OUT/'registry/canonical.json')['C00']))
    finally:cache.close()


def result_structure():
    value=dict(plan=CFG['plan'],revision=CFG['revision'],execution_complete=False,formal_status='未完成/不可比较',
        target_met=None,performance_pass=None,same_seed_ft_repro_pass=None,formal={},matched_gain=None,historical_delta=None,
        formal_prediction_repro_pass=None,independent_review='PENDING',shared_development_evaluation=True)
    if (OUT/'selection/decision.json').exists():value['validation']=read(OUT/'selection/decision.json')
    confirm_path = OUT/'selection/confirmation.json'
    if confirm_path.exists():
        value['same_seed_ft_repro_pass'] = read(confirm_path)['passed']
    if usage()['test_completed']==105:
        from src.training.ua3m_paperfuse import summary
        form=read(OUT/'registry/formal.json');formal={}
        winner = CFG.get('fixed_candidate') or read(OUT/'selection/decision.json')['selected']
        for run in ('C0_GPU0',winner,winner+'_REPRO'):
            formal[run]=summary({t:[read(Path(form[f'{run}/{t}/{f}']['folder'])/'metrics.json')['r2'] for f in FOLDS] for t in TASKS})
        import numpy as np
        from src.modules.ua3d_base_scratch3_r1 import exact_compare
        paired = {}
        for t in TASKS:
            for f in FOLDS:
                paths = [Path(form[f'{run}/{t}/{f}']['folder'])/'predictions.npz' for run in (winner,winner+'_REPRO')]
                with np.load(paths[0],allow_pickle=False) as a,np.load(paths[1],allow_pickle=False) as b:
                    paired[f'{t}/{f}'] = exact_compare(dict(a),dict(b))
        repeated = all(check['equal'] for check in paired.values())
        write(OUT/'formal/prediction_comparison.json',dict(passed=repeated,checks=paired))
        control=formal['C0_GPU0']
        value.update(formal=formal,formal_status='COMPLETE',formal_prediction_repro_pass=repeated,
            target_met=all(x['macro']>=CFG['target'] for x in (formal[winner],formal[winner+'_REPRO'])),
            performance_pass=all(x['macro']>=.814675462276949 for x in (formal[winner],formal[winner+'_REPRO'])),
            matched_gain={r:x['macro']-control['macro'] for r,x in formal.items()},
            historical_delta={r:x['macro']-CFG['reference_macro'] for r,x in formal.items()})
    write(OUT/'results.json',value)


def final_cpu():
    if (OUT/'final_cpu/started.json').exists():raise Stop('BUDGET','final CPU once')
    write(OUT/'final_cpu/started.json',dict(started_unix=time.time(),command="CUDA_VISIBLE_DEVICES='' python -m pytest -q tests/test_ua3d_base_ptmid_r1.py -p no:cacheprovider"))
    state('cpu', detail='final suite')
    e=job('cpu')
    write(OUT/'final_cpu/exit.json',e)
    if e['exit']!=0:raise Stop('FINAL_CPU','final CPU suite failed')


def closeout(status, complete, kind=None, error=None):
    value = read(OUT/'results.json')
    value.update(execution_complete=complete,status=status,failure_kind=kind)
    write(OUT/'results.json',value)
    state('delivery',status,error or '',kind)
    b = usage()
    write(OUT/'delivery.json',dict(**value,error=error,budget=b,
        source_history=CFG['historical_consumption'],ended_unix=time.time()))
    brief = (f"正式 TEST {value['formal_status']}，FT {b['ft_completed']}/{b['ft_starts']} 完成，"
        f"FT attempted/completed {b['ft_attempted_updates']}/{b['ft_completed_updates']}，"
        f"PT attempted/completed {b['pt_attempted_updates']}/{b['pt_completed_updates']}，"
        f"target_met={value['target_met']}，performance_pass={value['performance_pass']}，"
        f"same_seed_ft_repro_pass={value['same_seed_ft_repro_pass']}")
    if kind != 'WRITER_CONFLICT':
        plan_state(status, brief)
    lines = [f'# {CFG["plan"]} / {CFG["revision"]}', '', f'`{status}`。{brief}。独立审查 PENDING。',
        '', '复用 R42_A 的控制和初态，PT／FT seed=42，GPU 0 单路。评价属于共享开发。']
    if 'validation' in value:
        for arm,v in value['validation']['candidates'].items():
            lines.append(f'\n{arm} validation macro {v["validation"]["macro"]:.3f}，ΔC0_GPU0 {v["gain"]:+.3f}，门禁 {v["gates"]}。')
    paper = dict(eea=(.934,.013,'Periodic-TDL'),egb=(.923,.009,'Periodic-TDL (+Chem, +RC)'),
        egc=(.911,.008,'Periodic-TDL (+Chem, +RC)'),ei=(.839,.018,'Periodic-TDL'),
        eps=(.787,.033,'Periodic-TDL'),nc=(.856,.032,'Periodic-TDL'),xc=(.423,.102,'Periodic-TDL'))
    for run, score in value['formal'].items():
        lines.extend(['',f'{run} macro {score["macro"]:.3f}，ΔC0_GPU0 {value["matched_gain"][run]:+.3f}，ΔBASE {value["historical_delta"][run]:+.3f}。',
            '', '|任务|项目 mean±std|论文 mean±std|Δ论文|最佳模型|','|---|---:|---:|---:|---|'])
        for t,v in score['tasks'].items():
            p,sd,label = paper[t]
            lines.append(f'|{t}|{v["mean"]:.3f}±{v["std"]:.3f}|{p:.3f}±{sd:.3f}|{v["mean"]-p:+.3f}|{label}|')
    if value['formal']:
        lines.append('\n项目固定 FT seed 42、五折，std ddof=1。论文为 SOTA_RESULT.md 各任务最佳配置包络。数据、split 和 seed 汇总协议未证明等价。')
    lines.extend(['', '完整精度见 results.json。实际命令、消费与真实 exit 见 jobs.json、budget.json、exits/。',
        ('r1 唯一最终 CPU 记录见 ../r1/final_cpu/。本修订正式预测复核见 formal/audit.json。' if 'previous' in CFG else '唯一最终 CPU 记录见 final_cpu/，仅在符合规定的终态存在。')])
    if error:
        lines.extend(['','停因见 first_failure.json 和对应 worker 日志。'])
    with (OUT/'report.md').open('x') as f:
        f.write('\n'.join(lines)+'\n')
    stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')
    with (ROOT/'PROJECT_HISTORY.md').open('a') as f:
        f.write(f'\n\n### {stamp} · {CFG["plan"]}/{CFG["revision"]}\n\n'
            f'`{status}`。{brief}。独立审查 PENDING。证据见 `{CFG["output"]}/report.md`、'
            '`results.json`、`budget.json`、`jobs.json`、`delivery.json` 和 `exits/`。\n')

def controller():
    global ACTIVE
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or not os.environ.get('TMUX') or subprocess.check_output(
        ['tmux','display-message','-p','#S'],text=True).strip()!='Uni-Poly':
        raise RuntimeError('CPU controller in tmux Uni-Poly required')
    OUT.mkdir(parents=True, exist_ok=True)
    LOG.mkdir(parents=True,exist_ok=True)
    previous = ROOT/CFG['previous'] if 'previous' in CFG else PARENT
    parent_locks = [(previous/'writer.lock').open()]
    for parent_lock in parent_locks:
        fcntl.flock(parent_lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
    lock = (OUT/'writer.lock').open('x')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    lock.write(str(os.getpid()))
    lock.flush()
    write(OUT/'jobs.json',[])
    write(OUT/'config.json',CFG)
    write(OUT/'gpu_peaks.json',dict(current_worker_bytes=0,ft_bytes=0,test_bytes=0,pt_bytes=0))
    for rel in (f"configs/ua3d_base_ptmid_{CFG['revision']}_gpu0.json",'scripts/ptmid_config.py','scripts/ptmid_formal.py','src/training/ua3d_base_ptmid_r1.py',
        'scripts/run_ua3d_base_ptmid_r1.py','scripts/bootstrap_ua3d_base_ptmid_r1.py',
        'tests/test_ua3d_base_ptmid_r1.py','src/modules/ua3d_base_ptmid_r1.py','CURRENT_PLAN.md'):
        p=OUT/'source_snapshot'/rel
        p.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/rel,p)
    result_structure()
    try:
        resources()
        check_budget(usage())
        state('prepare')
        if 'fixed_candidate' in CFG:
            from scripts.ptmid_formal import reuse_training
            reuse_training(ROOT,CFG,OUT,read,write)
            winner = CFG['fixed_candidate']
        else:
            plan_state('RUNNING','核验两个 10K 端点并生成 MID50 初态')
            e = job('prepare')
            if e['exit'] != 0:
                raise Stop(e['failure_kind'], 'source preparation failed '+e['log'])
            for arm in ARMS:
                plan_state('RUNNING',f'{arm} 开发 FT，物理 GPU 0 单路')
                for t in TASKS:
                    for f in FOLDS:
                        execute('train',(arm,t,f))
            winner=select()
            result_structure()
        if winner:
            plan_state('RUNNING',f'{winner} 按计划执行 35 个同 seed FT')
            for t in TASKS:
                for f in FOLDS:
                    execute('train',(winner+'_REPRO',t,f))
            confirm(winner)
            freeze(winner)
            plan_state('RUNNING',f'{winner} 冻结，105 个正式 TEST')
            for run in ('C0_GPU0',winner,winner+'_REPRO'):
                for t in TASKS:
                    for f in FOLDS:
                        execute('test',(run,t,f))
        result_structure()
        if 'fixed_candidate' in CFG:
            from scripts.ptmid_formal import audit_predictions
            audit_predictions(CFG,OUT,read,write)
        else:
            final_cpu()
        closeout('COMPLETE_PENDING_REVIEW' if winner else 'STOPPED_VALIDATION_GATE',
            True,None if winner else 'VALIDATION_GATE')
    except BaseException as exc:
        error=traceback.format_exc()
        kind=exc.kind if isinstance(exc,Stop) else failure_kind(str(exc))
        if ACTIVE:
            p,stream,e=ACTIVE
            if p.poll() is None:
                os.killpg(p.pid,signal.SIGTERM)
                try:
                    p.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid,signal.SIGKILL)
                    p.wait()
            stream.close()
            e.update(exit=p.returncode,ended_unix=time.time(),failure_kind=kind)
            jobs=read(OUT/'jobs.json')
            if jobs and jobs[-1]['pid'] == e['pid']:
                jobs[-1] = e
            else:
                jobs.append(e)
            write(OUT/'jobs.json',jobs)
            ACTIVE=None
        if not (OUT/'first_failure.json').exists():
            write(OUT/'first_failure.json',dict(error=error,failure_kind=kind,time_unix=time.time()))
        result_structure()
        closeout('STOPPED_'+kind,False,kind,error)
        raise

if __name__=='__main__':
    if len(sys.argv)==1:controller()
    elif sys.argv[1:]==['worker','prepare']:prepare()
    elif len(sys.argv)==7 and sys.argv[1]=='worker':
        def terminate(signum,frame):raise KeyboardInterrupt('controller termination '+str(signum))
        signal.signal(signal.SIGTERM,terminate)
        from src.training.ua3d_base_ptmid_r1 import train,test
        _,_,kind,run,task,fold,attempt=sys.argv
        if kind not in ('train','test') or run.removesuffix('_REPRO') not in ARMS or task not in TASKS or int(fold) not in FOLDS:
            raise ValueError('unit identity')
        (train if kind=='train' else test)(run,task,int(fold),int(attempt))
    else:raise SystemExit('invalid arguments')
