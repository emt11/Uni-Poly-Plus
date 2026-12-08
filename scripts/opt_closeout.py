"""Collect the registered complete formal tests, keeping compute, results and review distinct."""
import fcntl
import math
from pathlib import Path
import subprocess
import sys
import time

from scripts.opt_prepare_pt import ROOT
from scripts.opt_queue import completed,wait_until
from scripts.periodic_opt_device import environment
from scripts.run_ua3d_base_ptmid_r1 import read,write

CAMPAIGN=ROOT/'results/ua3d_optimization_20261124'
LOG=ROOT/'logs/ua3d_optimization_20261124/generalization'
ORDER=('01','06','20','12','02','03','04','05','07','08','09','10','11',
       '13','14','15','16','17','18','19','21','22','23','24','25','26','27','28')
REFERENCE=.804675462276949
THRESHOLD=.814675462276949


def folder(item):
    return ROOT/'results/ua3d_path_degree_20261124/r1' if item=='01' else CAMPAIGN/item/'r1'


def analyze(item):
    out=CAMPAIGN/'generalization/01_posthoc.json' if item=='01' else folder(item)/'chemical_generalization.json'
    if out.exists():
        old=read(out)
        if old['item']!=item or set(old['tasks'])!=set(read(folder(item)/'results.json')['formal']):
            raise ValueError('incompatible stored chemical analysis')
        return
    attempt=1
    while (LOG/f'{item}_analysis{attempt}.log').exists():
        attempt+=1
    name=LOG/f'{item}_analysis{attempt}'
    env=environment(False)
    env['UNI_OPT_ITEM']=item
    command=[sys.executable,'-m','scripts.opt_generalization',item]
    write(name.with_suffix('.command.json'),dict(command=command,cwd=str(ROOT),start=time.time()))
    with name.with_suffix('.log').open('x') as stream:
        code=subprocess.call(command,env=env,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
    with name.with_suffix('.exit').open('x') as f:
        f.write(str(code)+'\n')
    if code:
        raise RuntimeError(f'cohort analysis {item} exited {code}')


def final():
    import numpy as np
    out=CAMPAIGN/'closeout'
    out.mkdir(exist_ok=True)
    records={}
    for item in sorted(ORDER):
        unit=folder(item)
        result=read(unit/'results.json')
        if read(unit/'audit.json')['exit']!=0:
            raise ValueError('missing successful formal audit')
        formal=result['formal']
        for arm,model in formal.items():
            scores=[task['folds'] for task in model['tasks'].values()]
            array=np.asarray(scores)
            if (array.shape!=(7,5) or not np.isfinite(array).all()
                    or not math.isclose(array.mean(axis=1).mean(),model['macro'],rel_tol=0,abs_tol=2e-15)):
                raise ValueError('incomplete or inconsistent formal R2')
        candidate='DEGREE' if item=='01' else result['primary']
        macro=formal[candidate]['macro']
        if result['target_met']!=(macro>=.805) or result['performance_pass']!=(macro>=THRESHOLD):
            raise ValueError('formal decision inconsistent with preregistration')
        actual=read(unit/'jobs.json')
        folds_with_updates=sum(read(Path(v['folder'])/'consumption.json').get('completed',0)>0 for v in actual['fit'].values())
        records[item]=dict(plan=result['plan'],primary=candidate,macro=macro,delta=macro-REFERENCE,formal={k:v['macro'] for k,v in formal.items()},
                      optimizer_fits=folds_with_updates,fit_jobs=len(actual['fit']),formal_tests=len(actual['test']),
                      target_met=result['target_met'],performance_pass=result['performance_pass'],
                      independent_review=result['independent_review'],report=str(unit/'report.md'))
    write(out/'results.json',dict(time=time.time(),items=records,reference=REFERENCE,threshold=THRESHOLD,formal_items=28))
    lines=['# 28 项 BASE 优化的完整正式 TEST','',
           '七任务 paper5_outer，共享开发 TEST。每项都报告独立预登记主候选，并保留该项全部对照与单折结果。','',
           '|项|主候选|正式 macro R²|Δ历史 BASE|目标达到|性能通过|独立审查|','|---|---|---:|---:|---|---|---|']
    for k,v in records.items():
        link=Path(v['report']).relative_to(ROOT/'results')
        lines.append(f"|[{k}](../../{link.as_posix()})|{v['primary']}|{v['macro']:.3f}|{v['delta']:+.3f}|"
                     f"{v['target_met']}|{v['performance_pass']}|{v['independent_review']}|")
    lines+=['','跨 seed 和外部数据集表现尚待独立数据验证。结构近邻分层的完整精度误差保存在各项 chemical_generalization.json；第 01 项为事后描述。']
    (out/'report.md').write_text('\n'.join(lines)+'\n')


def main():
    with (CAMPAIGN/'closeout.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        wait_until(lambda:(CAMPAIGN/'generalization/manifest.json').is_file())
        for item in ORDER:
            if item=='01':
                if read(folder(item)/'audit.json')['exit']!=0:
                    raise ValueError('historical item 01 audit')
            else:
                wait_until(lambda: completed(item))
            analyze(item)
        final()


if __name__=='__main__':
    main()
