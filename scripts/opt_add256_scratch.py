"""Run one complete ADD256 step-zero trajectory and its registered downstream queue."""

import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

from scripts.opt_path_pretrain import CACHE as PT_CACHE, INITIAL
from scripts.opt_registry import CACHE, LOG, OUT, PLAN, ROOT, SPLITS, TASKS, SCRATCH_ADD256
from scripts.periodic_opt_device import PHYSICAL, PHYSICAL_GPUS, UUID, UUIDS, environment
from scripts.run_ua3d_base_ptmid_r1 import read, write
from src.training.glt_dual_runtime import require_tmux


ORIGINAL = ROOT / 'results/ua3d_optimization_20261124/26/r1'
GPU2_REFERENCE = ROOT / 'results/ua3d_add256_gpu2_20261207/r1/results.json'
FOUR_CARD_REFERENCE = ROOT / 'results/ua3d_add256_pt20k_20261207/r1/results.json'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def disk_bytes():
    paths = (ROOT / 'logs', ROOT / 'results')
    report = subprocess.check_output(['du', '-s', '-B1', '--', *paths], text=True, timeout=30)
    return sum(int(line.split()[0]) for line in report.splitlines())


def call(name, module, args, *, cuda, pt_folder=None, pt_resources=None):
    command = [sys.executable, '-m', module, *args]
    receipt = LOG / f'{name}.exit'
    job_path = OUT / f'{name}_job.json'
    env = environment(cuda)
    devices = PHYSICAL_GPUS if cuda else ()
    record = dict(command=command, cwd=str(ROOT), start=time.time(), receipt=str(receipt),
                  physical_gpu=PHYSICAL if cuda else None, physical_gpus=list(devices),
                  gpu_uuids=[UUIDS[str(card)] for card in devices], visible=env['CUDA_VISIBLE_DEVICES'], exit=None)
    if pt_folder is not None and pt_resources is None:
        from scripts.opt_controller import resources
        pt_resources = resources
    with (LOG / f'{name}.log').open('x', buffering=1) as log:
        write(job_path, record)
        with subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT) as child:
            record['pid'] = child.pid
            write(job_path, record)
            if pt_folder is not None:
                progress = pt_folder / 'consumption.json'
                while True:
                    try:
                        code = child.wait(timeout=1800)
                        break
                    except subprocess.TimeoutExpired:
                        sample = dict(time=time.time(), phase='pretrain', pid=child.pid, resources=pt_resources(),
                                      disk_bytes=disk_bytes(), consumption=read(progress) if progress.is_file() else None)
                        with (OUT / 'pt_monitor.jsonl').open('a') as monitor:
                            monitor.write(json.dumps(sample, allow_nan=False) + '\n')
            else:
                code = child.wait()
    receipt.write_text(f'{code}\n')
    record.update(exit=code, end=time.time())
    write(job_path, record)
    if code:
        raise SystemExit(code)
    return record


def seal_pt(folder, job):
    state = read(folder / 'consumption.json')
    config = read(folder / 'config.json')
    source = Path(config['source_step0'])
    endpoint = folder / 'step10000.pt'
    if ((state['status'], state['physical_gpus'], state['gpu_uuids'], config['pt_execution'],
         config['logical_replicas'], state['attempted_updates'], state['completed_updates'],
         state['presentations'], state['prepared_presentations'], state['microbatches']) !=
            ('COMPLETE', [2], [UUID], 'serial_replicas', 4, 10000, 10000, 10080000, 10080000, 60000)
            or source != INITIAL or not (folder / 'step0.pt').is_file() or not endpoint.is_file()):
        raise ValueError('incomplete or mismatched scratch PT')
    first_difference = None
    with (folder / 'history.jsonl').open() as trial, (ORIGINAL / 'pretrain/ADD256/attempt1/history.jsonl').open() as original:
        for i, (new, old) in enumerate(zip(trial, original, strict=True), start=1):
            a, b = json.loads(new), json.loads(old)
            if first_difference is None and any(a[key] != b[key] for key in ('objective', 'grad_norm')):
                first_difference = dict(step=i, new_objective=a['objective'], old_objective=b['objective'],
                                        new_grad_norm=a['grad_norm'], old_grad_norm=b['grad_norm'])
    write(OUT / 'pt_frozen.json', dict(plan=PLAN, time=time.time(), completed_updates=10000,
          attempted_updates=10000, presentations=10080000, first_difference_to_original=first_difference,
          arms={'ADD256': dict(checkpoint=str(endpoint), sha256=digest(endpoint), execution='serial_replicas',
                               start=job['start'], end=job['end'], exit=job['exit'])}))


def main():
    require_tmux()
    if not SCRATCH_ADD256:
        raise ValueError('register the GPU2 ADD256 scratch run before launch')
    LOG.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'workflow.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT / 'registration.md').exists():
            raise FileExistsError(OUT / 'registration.md')
        from scripts.opt_controller import admissible, resources
        if not admissible(resources(), physical=2):
            raise RuntimeError('physical GPU 2 or host resources are below the registered admission threshold')
        reference = read(ORIGINAL / 'pretrain/ADD256/attempt1/config.json')
        if (Path(reference['source_step0']) != INITIAL or not INITIAL.is_file()
                or read(PT_CACHE / 'metadata.json')['records'] != 910756):
            raise ValueError('historical step-zero or PT cache identity')
        source_files = [INITIAL, PT_CACHE / 'metadata.json', CACHE / 'metadata.json', CACHE / 'rows.json',
                        ORIGINAL / 'results.json', GPU2_REFERENCE, FOUR_CARD_REFERENCE]
        source_files.extend(SPLITS / f'{task}.json' for task in TASKS)
        write(OUT / 'interface.json', dict(passed=True, time=time.time(),
              physical_gpu=2, gpu_uuid=UUID, source_sha256={str(p): digest(p) for p in source_files}))
        shutil.copy2(ROOT / 'CURRENT_PLAN.md', OUT / 'registration.md')
        folder = OUT / 'pretrain/ADD256/attempt1'
        write(OUT / 'status.json', dict(status='RUNNING', phase='pretrain', time=time.time(),
                                        physical_gpu=2, gpu_uuid=UUID, fit_done=0, test_done=0))
        try:
            job = call('pretrain', 'scripts.opt_pt_fit', ['ADD256', str(folder), '--serial-replicas'],
                       cuda=True, pt_folder=folder)
            seal_pt(folder, job)
        except SystemExit as exc:
            write(OUT / 'status.json', dict(status='STOPPED_PT_FAILURE', phase='pretrain', time=time.time(),
                                           physical_gpu=2, exit=exc.code, fit_done=0, test_done=0))
            raise
        call('fold_controller', 'scripts.opt_controller', [], cuda=True)


if __name__ == '__main__':
    main()
