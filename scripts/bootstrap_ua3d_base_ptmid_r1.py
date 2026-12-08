#!/usr/bin/env python3
"""Retain each process exit and the independently observed tmux pane exit."""
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
from ptmid_config import load_config
CFG = load_config(ROOT)
WINDOW = 'PTMID-'+CFG['revision']
OUT, LOG, PARENT = (ROOT/CFG[key] for key in ('output','logs','parent'))


def create(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def record(name, pid, code):
    create(OUT/'exits'/f'{name}.json', dict(name=name, pid=pid, exit=code, ended_unix=time.time()))


def observe(pane):
    if not (OUT/'exits/bootstrap.json').exists():
        return
    if (OUT/'exits/tmux.json').exists():
        return
    output = subprocess.check_output(['tmux','display-message','-t',pane,'-p',
        '#{session_name}|#{window_name}|#{pane_id}|#{pane_pid}|#{pane_dead}|#{pane_dead_status}|#{pane_dead_signal}'], text=True).strip()
    session, window, pane_id, pid, dead, code, terminating_signal = output.split('|')
    if (session, window, pane_id, dead) != ('Uni-Poly',WINDOW,pane,'1'):
        return
    bootstrap = json.loads((OUT/'exits/bootstrap.json').read_text())
    actual_exit = int(code) if code else -int(terminating_signal)
    jobs = json.loads((OUT/'jobs.json').read_text())
    exits = {name: json.loads((OUT/'exits'/f'{name}.json').read_text())['exit']
             for name in ('controller','outer','bootstrap')}
    evidence = dict(name='tmux', pane_id=pane, pid=int(pid), exit=actual_exit,
        observed_unix=time.time(), observed_from='tmux pane_dead_status',
        matches_bootstrap=bootstrap['pid']==int(pid) and bootstrap['exit']==actual_exit)
    try:
        create(OUT/'exits/tmux.json', evidence)
    except FileExistsError:
        return
    create(OUT/'closeout_static.json', dict(exits=dict(exits, tmux=actual_exit),
        all_jobs_exited=all(job['exit'] is not None for job in jobs),
        tmux_matches_bootstrap=evidence['matches_bootstrap'],
        controller_outer_bootstrap_match=len(set(exits.values()))==1, checked_unix=time.time()))


def main():
    if len(sys.argv)==3 and sys.argv[1]=='--observe':
        observe(sys.argv[2])
        return 0
    pane = os.environ.get('TMUX_PANE')
    if not pane or subprocess.check_output(['tmux','display-message','-t',pane,'-p',
            '#{session_name}|#{window_name}'], text=True).strip() != 'Uni-Poly|'+WINDOW:
        raise ValueError('dedicated Uni-Poly tmux window required')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or os.environ.get('WORLD_SIZE') != '1':
        raise ValueError('CPU bootstrap')
    if sys.argv[1:] == ['--outer']:
        with (LOG/'controller.log').open('x') as stream:
            worker = subprocess.Popen([sys.executable,str(ROOT/'scripts/run_ua3d_base_ptmid_r1.py')],
                cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
            code = worker.wait()
        record('controller',worker.pid,code)
        record('outer',os.getpid(),code)
        return code
    if len(sys.argv) != 1:
        raise ValueError('bootstrap arguments')
    OUT.mkdir(parents=True, exist_ok=False)
    LOG.mkdir(parents=True, exist_ok=False)
    now = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))
    create(OUT/'authorization.json',dict(plan=CFG['plan'], revision=CFG['revision'],
        authority='用户指令：请你继续执行优化！无需交互 Sol，直接规划并执行。不要多路并发。',
        evaluation=CFG.get('fixed_candidate'), formal_only_decision='fixed_candidate' in CFG, physical_gpu=0, concurrency=1, recorded_beijing=now.isoformat(timespec='seconds')))
    create(OUT/'clock.json',dict(plan=CFG['plan'], launch_unix=now.timestamp(),
        launch_beijing=now.isoformat(timespec='seconds'), deadline_beijing=None, tmux_pane=pane))
    with (LOG/'outer.log').open('x') as stream:
        worker = subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--outer'],
            cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        code = worker.wait()
    record('bootstrap',os.getpid(),code)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
