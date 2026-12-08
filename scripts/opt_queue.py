"""Schedule registered item controllers serially on the selected physical GPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

from scripts.opt_prepare_pt import ROOT, RUN as SHARED
from scripts.periodic_opt_device import DATA_PARALLEL, PHYSICAL, PHYSICAL_GPUS, UUIDS, environment, gpu
from scripts.run_ua3d_base_ptmid_r1 import read, write

RUN=ROOT/'results/ua3d_optimization_20261124'
LOG=ROOT/'logs/ua3d_optimization_20261124'


def wait_until(ready):
    while not ready():
        time.sleep(15)


def completed(item):
    folder=RUN/item/'r1'
    report=folder/'audit.json'
    exits=(LOG/item/'r1').glob('controller*.exit')
    return (report.is_file() and read(report)['exit']==0 and (folder/'results.json').is_file()
            and any(path.read_text().strip()=='0' for path in exits))


def execute(item, label, module, *args, cuda=False, physical=PHYSICAL, secondary_pt=False):
    log=LOG/item/'r1'
    env=environment(cuda, physical)
    if secondary_pt:
        env['UNI_OPT_PT_SHARED_WORKER'] = '1'
    if module == 'scripts.opt_controller':
        env['UNI_OPT_MODEL_PARALLEL'] = '0'
    env['UNI_OPT_ITEM']=item
    suffix=1
    while (log/f'{label}{suffix}.log').exists():
        suffix+=1
    name=f'{label}{suffix}'
    cmd=[sys.executable,'-m',module,*map(str,args)]
    write(log/f'{name}.command.json',dict(cmd=cmd,cwd=str(ROOT),start=time.time(),
                                       cuda_visible_devices=env['CUDA_VISIBLE_DEVICES'],
                                       physical_gpu=env.get('UNI_OPT_PHYSICAL_GPU','2'),
                                       model_parallel=env.get('UNI_OPT_MODEL_PARALLEL')=='1',
                                       monitored_gpus=env.get('UNI_OPT_MONITORED_GPUS', str(physical)),
                                       secondary_pt=secondary_pt))
    with (log/f'{name}.log').open('x') as stream:
        code=subprocess.call(cmd,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
    with (log/f'{name}.exit').open('x') as receipt:
        receipt.write(str(code)+'\n')
    return code


def pt_ready():
    meta=SHARED/'pt_templates/metadata.json'
    paths=RUN/'12/r1/path_progress.json'
    return (meta.is_file() and read(meta)['status']=='COMPLETE' and
            paths.is_file() and read(paths).get('status')=='COMPLETE')


def native_inputs_ready(item):
    meta=SHARED/'pt_templates/metadata.json'
    if not meta.is_file() or read(meta).get('status')!='COMPLETE':
        return False
    if item=='19':
        return (RUN/'19/r1/sampling/inventory.json').is_file()
    views=RUN/'13/r1/views_progress.json'
    return item!='13' or (views.is_file() and read(views).get('status')=='COMPLETE')


def early_native_checks(items):
    from scripts.opt_prepare_pt import headroom
    for item in items:
        wait_until(lambda: native_inputs_ready(item) and headroom())
        if (RUN/item/'r1/pt_interface.json').is_file():
            continue
        check='scripts.opt_window_check' if item=='17' else 'scripts.opt_native_pt_check'
        code=execute(item,'pt_preflight_early',check)
        if code:
            return code
    return 0


def interrupted_item17_parent(previous, first):
    parent = first.with_name('attempt2')
    if (len(previous) != 2 or Path(previous[0]['folder']) != first or previous[0].get('exit') != 1
            or Path(previous[1]['folder']) != parent or previous[1].get('exit') is not None):
        raise ValueError('unexpected MICRO168 recovery lineage')
    boot = int(next(line[6:] for line in Path('/proc/stat').read_text().splitlines() if line.startswith('btime ')))
    state = read(parent/'consumption.json')
    if (state['started'] >= boot or state['arm'] != 'MICRO168' or state['status'] != 'RUNNING'
            or (state['attempted_updates'], state['completed_updates'], state['presentations']) != (7959, 7958, 8021664)
            or (LOG/'17/r1/pt_MICRO168_2.exit').exists() or (parent/'step10000.pt').exists()
            or not (parent/'step5000.pt').is_file()):
        raise ValueError('interrupted attempt does not match the registered step5000 recovery')
    return parent


def pt_destination(item, arm, folder, jobs, retry_item17_histogram, resume_item17_step5000):
    previous = [job for job in jobs['attempts'] if job['arm'] == arm]
    attempt = folder/'pretrain'/arm/'attempt1'
    resume_args = []
    if previous and resume_item17_step5000 and (item,arm) == ('17','MICRO168'):
        parent = interrupted_item17_parent(previous, attempt)
        attempt = attempt.with_name('attempt3')
        resume_args = ['--resume-from', str(parent)]
    elif previous:
        if (item, arm) == ('18', 'STANDARD') and os.getenv('UNI_OPT_RESTART_18_STANDARD') == '1':
            state = read(attempt/'consumption.json')
            receipt = LOG/'18/r1/pt_STANDARD_1.exit'
            if (len(previous) != 1 or Path(previous[0]['folder']) != attempt
                    or previous[0].get('exit') != -15 or receipt.read_text().strip() != '-15'
                    or (state['completed_updates'], state['attempted_updates'], state['presentations'])
                    != (554, 555, 558432) or not (attempt/'step0.pt').is_file()
                    or (attempt/'step5000.pt').exists() or (attempt/'step10000.pt').exists()):
                raise ValueError('item 18 restart differs from the recorded user stop')
            destination = attempt.with_name('attempt2')
            if destination.exists():
                raise FileExistsError(destination)
            return destination, []
        if not (retry_item17_histogram and item == '17' and arm == 'MICRO168'
                and len(previous) == 1 and previous[0].get('exit') == 1
                and Path(previous[0]['folder']) == attempt):
            raise RuntimeError('PT attempt requires engineering diagnosis before another launch')
        failed = read(attempt/'consumption.json')
        usage = (failed['status'], failed['attempted_updates'], failed['completed_updates'],
                 failed['microbatches'], failed['presentations'])
        if usage != ('FAILED', 1, 0, 6, 1008) or '_histc_cuda' not in failed['error']:
            raise ValueError('first PT attempt differs from the diagnosed histogram failure')
        attempt = attempt.with_name('attempt2')
    if attempt.exists():
        raise FileExistsError(attempt)
    return attempt, resume_args


def verify_four_gpu_pt():
    """Execute the registered synthetic equivalence check once, under the scheduler lock."""
    if DATA_PARALLEL:
        # A new engineering revision has its own actual process exit and report.
        from scripts.pt_replica_receipt import paths
        report_path, exit_path = paths(ROOT)
        if not report_path.parent.exists() and 'UNI_OPT_PT_CHECK_REVISION' not in os.environ:
            legacy = LOG/'18/r1/data_parallel_r1'
            if legacy.is_dir():
                report_path, exit_path = legacy/'report1.json', legacy/'check1.exit'
        if not (report_path.is_file() and exit_path.is_file()):
            raise RuntimeError(f'four-replica preflight missing at {report_path.parent}; '
                               'run the registered synthetic check in a new revision')
        report = read(report_path)
        if (exit_path.read_text().strip() != '0'
                or report['policy']['parallelism'] != 'data_parallel'
                or report['policy']['physical_gpus'] != [0, 1, 2, 3]
                or report['registered_training_updates'] != 0
                or set(report['cases']) != {'18_STANDARD', '18_FP_AUX', '19_ORDERED',
                                            '26_WIDE512', '26_DOT256', '26_ADD256', 'BASE'}):
            raise ValueError('four-replica PT checks incomplete')
        return 0
    check = LOG/'17/r1/gpu0123_parallel_check_r1'
    receipt = check/'check.exit'
    if not receipt.exists():
        code = subprocess.call(['bash', str(check/'run.sh')], cwd=ROOT)
        if code:
            return code
    code = int(receipt.read_text().strip())
    if code == 0:
        report = read(check/'report.json')
        if (report['policy']['physical_gpus'] != [0,1,2,3] or report['registered_training_updates'] != 0
                or set(report['cases']) != {'18_STANDARD','18_FP_AUX','26_WIDE512','26_DOT256','26_ADD256','BASE'}):
            raise ValueError('four-card PT preflight receipt does not cover the registered workloads')
    return code


def train_arms(item, arms, retry_item17_histogram, resume_item17_step5000):
    from scripts.opt_base_retrain_queue import admissible, append_record, resource_sample
    folder = RUN/item/'r1'
    path = folder/'pt_jobs.json'
    jobs = read(path) if path.exists() else dict(attempts=[], successful={})
    cards = PHYSICAL_GPUS
    slots = int(os.environ.get('UNI_OPT_PT_SLOTS', '1'))
    if slots not in (1, 2) or (slots == 2 and len(cards) != 4):
        raise ValueError('PT concurrency requires one slot or two shared four-card slots')
    pending = [arm for arm in arms if arm not in jobs['successful']]
    running = {}
    failure = 0
    checked = False
    with ThreadPoolExecutor(max_workers=slots) as pool:
        while pending or running:
            for future, job in list(running.items()):
                if not future.done():
                    continue
                code = future.result()
                job.update(exit=code, end=time.time())
                if code == 0:
                    jobs['successful'][job['arm']] = job
                else:
                    failure = failure or code
                write(path, jobs)
                del running[future]
            if not running and (failure or not pending):
                return failure
            sample = resource_sample(cards)
            ready = admissible(sample, 24*2**30, cards)
            for job in running.values():
                consumption = Path(job['folder'])/'consumption.json'
                ready = (ready and consumption.is_file()
                         and read(consumption).get('completed_updates', 0) > job.get('inherited_updates', 0))
            if pending and not failure and len(running) < slots and ready:
                if len(cards) == 4 and not checked:
                    code = verify_four_gpu_pt()
                    if code:
                        return code
                    checked = True
                    continue
                arm = pending.pop(0)
                attempt, resume_args = pt_destination(item, arm, folder, jobs, retry_item17_histogram,
                                                      resume_item17_step5000)
                job = dict(arm=arm, folder=str(attempt), start=time.time(), physical_gpu=PHYSICAL,
                           physical_gpus=list(cards), gpu_uuids=[UUIDS[str(card)] for card in cards],
                           admission=sample, slots=slots, active_peers=[j['arm'] for j in running.values()])
                if resume_args:
                    parent = Path(resume_args[-1])
                    parent_job = next(j for j in jobs['attempts'] if Path(j['folder']) == parent)
                    parent_job['receipt_state'] = 'HOST_REBOOT_EXIT_UNKNOWN'
                    job.update(parent_checkpoint=str(parent/'step5000.pt'), inherited_updates=5000)
                jobs['attempts'].append(job)
                write(path, jobs)
                future = pool.submit(execute, item, 'pt_'+arm+'_', 'scripts.opt_pt_fit', arm,
                                     attempt, *resume_args, cuda=True, secondary_pt=bool(running))
                running[future] = job
            append_record(LOG/item/'r1/pt_resources.jsonl', dict(**sample, limit=slots,
                          active=[j['arm'] for j in running.values()], admit=ready))
            time.sleep(5)
    return failure


def process_pt(item='12', *, retry_item17_histogram=False, resume_item17_step5000=False):
    folder=RUN/item/'r1'
    if item=='12':
        arms=('2H_PT','4H_PT')
        check,release='scripts.opt_pt_check','scripts.opt_pt_freeze'
        wait_until(pt_ready)
    else:
        from scripts.opt_pt_objectives import STUDIES
        arms=STUDIES[item]
        check,release='scripts.opt_native_pt_check','scripts.opt_native_pt_release'
        if item=='17':
            check='scripts.opt_window_check'
        wait_until(lambda: native_inputs_ready(item))
    if not (folder/'pt_interface.json').exists():
        code=execute(item,'pt_preflight',check)
        if code:
            return code
    code = train_arms(item, arms, retry_item17_histogram, resume_item17_step5000)
    if code:
        return code
    if not (folder/'pt_frozen.json').exists():
        code=execute(item,'pt_freeze',release)
        if code:
            return code
    if item=='14' and not (folder/'rare_probe.json').is_file():
        code=execute(item,'rare_probe','scripts.opt_rare_probe',cuda=True)
        if code:
            return code
    if not (folder/'interface.json').exists():
        raise RuntimeError('FT transfer verification missing')
    return 0


def run(after,items,*,after_mapping=False,retry_item17_histogram=False,resume_item17_step5000=False):
    if not os.environ.get('TMUX'):
        raise RuntimeError('tmux Uni-Poly required')
    wait_until(lambda: completed(after))
    with (RUN/'gpu_controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for item in items:
            if completed(item):
                continue
            if item=='13' and not native_inputs_ready(item):
                # The global scheduler holds the GPU slot idle during heavy cache writes.
                if after_mapping:
                    code=execute(item,'views_mapping','scripts.opt_recut_recovery','--after-mapping')
                else:
                    code=execute(item,'views_postboot','scripts.opt_recut_recovery','--after-reboot')
                if code:
                    return code
            if item in ('12','13','14','15','16','17','18','19','26'):
                code=process_pt(item,retry_item17_histogram=retry_item17_histogram,
                                resume_item17_step5000=resume_item17_step5000)
                if code:
                    return code
            if not read(RUN/item/'r1/interface.json')['passed']:
                raise ValueError('FT interface incomplete')
            code=execute(item,'controller','scripts.opt_controller')
            if code:
                return code
            if not completed(item):
                raise RuntimeError('controller returned without complete formal output')
    return 0


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--after',required=True)
    parser.add_argument('--after-mapping',action='store_true')
    parser.add_argument('--retry-item17-histogram',action='store_true')
    parser.add_argument('--resume-item17-step5000',action='store_true')
    parser.add_argument('items',nargs='+')
    args=parser.parse_args()
    sys.exit(run(args.after,args.items,after_mapping=args.after_mapping,
                 retry_item17_histogram=args.retry_item17_histogram,
                 resume_item17_step5000=args.resume_item17_step5000))
