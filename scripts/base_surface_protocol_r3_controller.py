"""One writer and one absolute ten-hour clock for the registered joint matrix."""
from datetime import datetime, timedelta, timezone
import fcntl
import os
import subprocess
import sys
import time
import traceback

from scripts.base_surface_protocol_r3_contract import CFG, CODE, GPUS, HOME, LOG, OUT, PLAN, SEEDS, assignments, commit, read, write
from scripts.base_optimization_r1_controller import SHARED_GPU_LOCK, disk_usage, run_phase, status
from scripts.opt_base_retrain_queue import admissible, resource_sample
from scripts.run_ua3d_base_ptmid_r1 import environment
from src.training.glt_dual_runtime import require_tmux

BEIJING = timezone(timedelta(hours=8))
WORKER = 'scripts.base_surface_protocol_r3_fold'
ANALYSIS = 'scripts.base_surface_protocol_r3_analysis'


def operation(name, args, deadline, physical=None):
    env = environment()
    if name=='surface':
        env['PYTHONPATH'] = str(HOME/'results/ua3d_surface_fusion_20261208/r1/cache_env')
    if physical is not None:
        env.update(CUDA_VISIBLE_DEVICES=str(physical),UNI_OPT_PHYSICAL_GPU=str(physical),
                   UNI_OPT_DATA_PARALLEL='0',UNI_OPT_MODEL_PARALLEL='0')
    launch = [sys.executable,'-u','-m',*args]
    with (LOG/f'{name}.log').open('xb') as stream:
        start = time.time()
        p = subprocess.Popen(launch,cwd=CODE,env=env,stdout=stream,stderr=subprocess.STDOUT,
                             start_new_session=True)
        entry = dict(start=start,pid=p.pid,execution_commit=commit(),argv=launch,cwd=str(CODE),
                     physical_gpu=physical)
        write(LOG/f'{name}.job.json',entry)
        try:
            p.wait(timeout=max(0,deadline-time.time()))
        except subprocess.TimeoutExpired:
            import signal
            os.killpg(p.pid,signal.SIGKILL)
            p.wait()
            entry['stop_reason'] = 'phase_deadline'
    entry.update(end=time.time(),exit=p.returncode)
    write(LOG/f'{name}.job.json',entry)
    (LOG/f'{name}.exit').write_text(f'{p.returncode}\n')
    if p.returncode:
        raise RuntimeError(f'{name} true exit {p.returncode}')


def stage(name):
    status(name,'prepare','RUNNING',out=OUT,plan=PLAN,deadline=read(OUT/'clock.json')['deadline'])


def main():
    require_tmux()
    OUT.mkdir(parents=True)
    LOG.mkdir(parents=True,exist_ok=True)
    (OUT/'configurations').mkdir()
    with (OUT/'writer.lock').open('x') as writer:
        fcntl.flock(writer,fcntl.LOCK_EX|fcntl.LOCK_NB)
        start = time.time()
        deadline = start+3600*CFG['wall_hours']
        write(OUT/'clock.json',dict(start=start,deadline=deadline,
             start_beijing=datetime.fromtimestamp(start,BEIJING).isoformat(),
             deadline_beijing=datetime.fromtimestamp(deadline,BEIJING).isoformat()))
        write(OUT/'controller.json',dict(plan=PLAN,pid=os.getpid(),execution_commit=commit(),
             start=start,deadline=deadline,gpus=GPUS,pt_updates=0))
        observed = resource_sample(GPUS)
        write(OUT/'initial_resources.json',dict(resources=observed,logs_results_bytes=disk_usage()))
        try:
            stage('surface')
            if not admissible(observed,0,()):
                raise RuntimeError('initial host resource pressure')
            operation('surface',['scripts.base_surface_protocol_r3_cache'],start+2*3600)
            stage('register')
            operation('register',[ANALYSIS,'register'],start+2.25*3600)
            with SHARED_GPU_LOCK.open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                stage('smoke')
                smoke_gpu = next(card for card in GPUS if admissible(resource_sample((card,)),12*2**30,(card,)))
                operation('smoke',[WORKER,'smoke','S4-seed42','egb','0'],start+2.5*3600,smoke_gpu)
                registered = read(OUT/'registry.json')
                if commit()!=registered['execution_commit']:
                    raise ValueError('execution version changed')
                def schedule(stage_name,jobs):
                    run_phase(stage_name,'fit',units=jobs,out=OUT,log=LOG,plan=PLAN,module=WORKER,devices=GPUS,
                              admission_deadline=start+6.5*3600,stop_deadline=start+7*3600)
                schedule('initial_fit',registered['initial'])
                stage('selection')
                operation('select_initial',[ANALYSIS,'select_initial'],start+7.1*3600)
                winner = read(OUT/'protocol_comparison.json')['selected']
                if winner:
                    schedule('protocol_confirmation',assignments((winner,),SEEDS[1:]))
                stage('joint_gate')
                operation('select_joint',[ANALYSIS,'select_joint'],start+7.2*3600)
                joint = read(OUT/'protocol_comparison.json')['selected_joint']
                if joint:
                    schedule('joint_fit',assignments((joint,),SEEDS))
                stage('freeze')
                operation('freeze',[ANALYSIS,'freeze'],start+7.5*3600)
                formal = read(OUT/'frozen.json')['physical_jobs']
                run_phase('formal','test',units=formal,out=OUT,log=LOG,plan=PLAN,module=WORKER,devices=GPUS,
                          admission_deadline=start+8*3600,stop_deadline=start+8.25*3600)
            stage('audit')
            operation('audit',[ANALYSIS,'audit'],start+9.25*3600)
            status('closeout','complete','COMPLETE',out=OUT,plan=PLAN,start=start,
                   deadline=deadline,logs_and_results_bytes=disk_usage(),independent_review='PENDING')
        except BaseException:
            state = read(OUT/'status.json')
            state.update(status='FAILED',error=traceback.format_exc(),time=time.time())
            write(OUT/'status.json',state)
            raise


if __name__=='__main__':
    main()
