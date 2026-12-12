"""Register and run SPSN on the four authorized physical cards."""
import argparse
import collections
import fcntl
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from src.dataset.spsn import TASKS, read, write
from src.training.spsn import ARMS, BASELINE, sha
from scripts.spsn_report import formal_report
from scripts.gpu_slots import reserve

WORKTREE = Path(__file__).resolve().parents[1]
SEEDS = (42, 142, 242)
REFERENCES = ARMS[:4]
SPSN = ARMS[4:]
CAPACITY = 4
PHYSICAL = (0, 1, 2, 3)
EPOCHS = 80
BATCH = 24


def query_cards():
    args = ['nvidia-smi', '--query-gpu=index,uuid,memory.free,utilization.gpu,temperature.gpu',
            '--format=csv,noheader,nounits']
    result = {}
    for line in subprocess.check_output(args, text=True, timeout=10).splitlines():
        index, uuid, free, use, temp = [s.strip() for s in line.split(',')]
        if int(index) in PHYSICAL:
            result[int(index)] = dict(uuid=uuid, free_mib=int(free), utilization=int(use), temp_c=int(temp))
    if tuple(sorted(result)) != PHYSICAL or len({v['uuid'] for v in result.values()}) != 4:
        raise ValueError('four physical GPUs could not be mapped')
    return result


def context_counts():
    args = ['nvidia-smi', '--query-compute-apps=gpu_uuid', '--format=csv,noheader']
    return collections.Counter(subprocess.check_output(args, text=True, timeout=10).split())


def environment(uuid):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, CUDA_DEVICE_ORDER='PCI_BUS_ID',
               CUBLAS_WORKSPACE_CONFIG=':4096:8', WORLD_SIZE='1', OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1', PYTHONHASHSEED='0')
    return env


def registered(project, out):
    manifest = out/'input_r2/manifest.json'
    if (out/'cpu_r2.exit').read_text().strip() != '0' or (out/'input_r2.exit').read_text().strip() != '0':
        raise ValueError('CPU checks require successful true exits')
    inputs = read(manifest)
    paths, units = {}, {}
    cards = {index: v['uuid'] for index, v in query_cards().items()}
    for task in TASKS:
        path = project/'data/splits/mips_paper5_outer'/f'{task}.json'
        file_hash = sha(path)
        paths[task] = file_hash
        folds = read(path)['folds']
        for fold, split in enumerate(folds):
            counts = {role: len(split[f'{role}_indices']) for role in ('train','validation','test')}
            if sorted(i for role in counts for i in split[f'{role}_indices']) != list(range(len(inputs['tasks'][task]))):
                raise ValueError('fold roles changed')
            for root in SEEDS:
                for arm in (*ARMS, 'BASE'):
                    key = f'{arm}/{root}/{task}/fold{fold}'
                    epochs = 70 if arm == 'BASE' else EPOCHS
                    units[key] = dict(identity=key, arm=arm, root=root, seed=root + fold, task=task,
                                      fold=fold, split_sha256=file_hash, epochs=epochs, batch=BATCH,
                                      lr=.001, counts=counts, updates=epochs*math.ceil(counts['train']/BATCH))
    return dict(plan='UA3D-SPSN-20261211/r1', created=time.time(), cards=cards,
                source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=WORKTREE,text=True).strip(),
                input=str(manifest.parent), input_manifest_sha256=sha(manifest), project=str(project),
                base_parent_recipe='new paired 10K BASE PT per root', roots=SEEDS,
                reference_2d_3d='R3',
                main_comparison=['A5','BASE'], mechanisms=[['A2','A1'],['A3','A2'],['A4','A3'],['A5','A4']],
                historical_base=BASELINE, threshold=0.010, units=units,
                budget=dict(gpu_preflights=5, pt=3, pt_updates=30000, ft=len(units), test=len(units),
                            updates=sum(x['updates'] for x in units.values()),
                            test_rows=sum(x['counts']['test'] for x in units.values())))


class Controller:
    def __init__(self, project, out, reg, resume):
        self.project, self.out, self.reg = project, out, reg
        self.jobs = {}
        self.running = {}
        self.reservations = {}
        self.start = time.time()
        self.snapshot_at = time.monotonic()
        self.failures = []
        self.probe = out/'gpu_probe'
        self.probe.mkdir(exist_ok=resume)
        self.resume = resume
        if resume:
            self.restore()
        self.lib = out/'inputs_baseline'
        self.lib.mkdir(exist_ok=resume)
        baseline_script = WORKTREE/'scripts/spsn_base_reference.py'
        assert baseline_script.is_file()
        self.disk = None
        self.monitor_at = 0

    def restore(self):
        status = read(self.out/'status.json')
        if status['phase'] != 'FAILED' or status['running'] or (self.out/'controller.exit').read_text().strip() != '1':
            raise ValueError('resume requires a failed and drained first controller')
        self.start = status['started']
        self.jobs = read(self.out/'jobs.json')
        archive = self.out/'jobs.before_r2.json'
        previous = (self.out/'jobs.json').read_bytes()
        if archive.exists():
            if archive.read_bytes() != previous:
                raise ValueError('prior failure inventory does not match the archived receipt')
        else:
            with archive.open('xb') as stream:
                stream.write(previous)
        failed = []
        for key, job in list(self.jobs.items()):
            if job.get('exit') == 0:
                continue
            folder = Path(job['folder'])
            usage = read(folder/'output/consumption.json')
            fields = ('attempted_updates','completed_updates','microbatches','presentations','train_rows','test_rows')
            if job['stage'] != 'pt' or job.get('exit') != 1 or any(usage.get(field,0) for field in fields):
                raise ValueError('restore refuses work with any updates or unknown exit')
            failed.append(key)
            del self.jobs[key]
        if set(failed) != {f'pt/BASE/{seed}' for seed in SEEDS}:
            raise ValueError('first controller error inventory differs')
        write(self.out/'r2_handover.json',dict(previous_exit=1,failed_before_any_updates=failed,
                                               original_started=self.start,kept=list(self.jobs)))

    def status(self, stage):
        active = [{'unit': k, 'gpu': v[1]} for k,v in self.running.items()]
        write(self.out/'jobs.json', self.jobs)
        write(self.out/'status.json', dict(phase=stage, pid=os.getpid(), started=self.start, time=time.time(),
              done=dict(collections.Counter(v['stage'] for v in self.jobs.values() if v.get('exit') == 0)),
              running=active, failures=self.failures, budget=self.reg['budget'],
              disk_bytes=self.disk, independent_review='PENDING'))

    def monitor(self):
        info = query_cards()
        if {str(k): v['uuid'] for k, v in info.items()} != self.reg['cards']:
            raise RuntimeError('GPU UUID inventory changed')
        now = time.monotonic()
        if now >= self.monitor_at:
            values = subprocess.check_output(['du','-sx','-B1','logs','results'],
                                             cwd=self.project,text=True,timeout=20).splitlines()
            self.disk = sum(int(x.split()[0]) for x in values)
            with (self.out/'monitor.jsonl').open('a') as stream:
                import json
                stream.write(json.dumps(dict(time=time.time(), cards=info, disk_bytes=self.disk,
                                             running=list(self.running)))+'\n')
            self.monitor_at = now + 1800
        return info

    def launch(self, stage, key, gpu, config, script, cwd, args=None, python=None):
        lease = reserve(self.project,self.reg['cards'][str(gpu)],stage)
        if lease is None:
            return False
        ident = f'{stage}/{key}'
        try:
            self._launch(lease,ident,stage,key,gpu,config,script,cwd,args,python)
        except BaseException:
            lease.close()
            raise
        self.reservations[ident] = lease
        return True

    def _launch(self,lease,ident,stage,key,gpu,config,script,cwd,args,python):
        folder = self.out/'jobs'/ident
        if self.resume and folder.exists():
            folder = self.out/'jobs_r2'/ident
        folder.mkdir(parents=True)
        conf = folder/'job.json'
        uuid = self.reg['cards'][str(gpu)]
        config = dict(config, stage=stage, output=str(folder/'output'), physical_gpu=gpu, gpu_uuid=uuid)
        write(conf, config)
        if args is None:
            args = [str(conf)]
        command = [python or sys.executable, '-B', *script, *args]
        note = dict(stage=stage, id=key, gpu=gpu, uuid=uuid, slot=lease.name, command=command, cwd=str(cwd), folder=str(folder),
                    start=time.time())
        self.jobs[ident] = note
        with (folder/'worker.log').open('xb', buffering=0) as log:
            proc = subprocess.Popen(command, cwd=cwd, env=environment(uuid), stdout=log,
                                    stderr=subprocess.STDOUT, pass_fds=lease.fds)
        note['pid'] = proc.pid
        self.running[ident] = (proc, gpu)

    def reap(self):
        for ident, (proc, _) in list(self.running.items()):
            code = proc.poll()
            if code is None:
                continue
            note = self.jobs[ident]
            note.update(exit=code, end=time.time())
            del self.running[ident]
            self.reservations.pop(ident).close()
            folder = Path(note['folder'])
            (folder/'worker.exit').write_text(f'{code}\n')
            if code:
                self.failures.append(ident)
            elif note['stage'] != 'probe':
                consumption = read(folder/'output/consumption.json')
                if consumption['status'] != 'COMPLETE' or consumption['gpu_uuid'] != note['uuid']:
                    raise ValueError(f'invalid completion receipt {ident}')

    def tick(self, stage):
        self.reap()
        info = self.monitor()
        self.status(stage)
        return info

    def probes(self):
        for serial, gpu in enumerate((*PHYSICAL, 2)):
            while True:
                cards = self.tick('GPU_PREFLIGHT')
                contexts = context_counts()
                if cards[gpu]['free_mib'] >= 12000 and not contexts[cards[gpu]['uuid']]:
                    ident = f'gpu{gpu}-run{serial}'
                    args = [str(Path(self.reg['input'])/'records'), str(self.probe/f'{ident}.json'), cards[gpu]['uuid']]
                    if self.launch('probe', ident, gpu, {}, ['-m','scripts.spsn_gpu_probe'], WORKTREE, args=args):
                        break
                time.sleep(8)
            while self.running:
                time.sleep(2)
                self.tick('GPU_PREFLIGHT')
            if self.failures:
                raise RuntimeError('GPU preflight failed')
        traces = [read(p) for p in sorted(self.probe.glob('*.json'))]
        grouped = collections.defaultdict(list)
        for trace in traces:
            grouped[trace['gpu_uuid']].append(trace)
        if any(a != b for values in grouped.values() if len(values) == 2 for a,b in [values]):
            raise ValueError('same-device repeat is not identical')
        reference = traces[0]
        max_diff = max(float(np.max(np.abs(np.asarray(ref) - trace[key]))) for trace in traces
                       for key, ref in reference.items() if key != 'gpu_uuid')
        if max_diff > 1e-4:
            raise ValueError('cross-GPU smoke drift outside tolerance')
        write(self.out/'gpu_preflight.json', dict(status='PASS', same_gpu_repeat=True, max_diff=max_diff, traces=traces))

    def base_command(self):
        return [str(WORKTREE/'scripts/spsn_base_reference.py')]

    def base_config(self, unit, stage, parent=None):
        return dict(arm='A', pt_seed=unit['root'], ft_root=unit['root'], task=unit.get('task'),
                    fold=unit.get('fold'), dropout=.5, workers=4 if stage == 'pt' else 0,
                    prefetch_factor=1, parent=str(parent) if parent is not None else None,
                    parent_sha256=sha(parent) if parent is not None else None)

    def assign(self, info, *, pt=False):
        current = collections.Counter(gpu for _,gpu in self.running.values())
        known = context_counts()
        for gpu, card in info.items():
            reserved = sum(time.time()-self.jobs[k]['start'] < 20 for k,(_,device) in self.running.items()
                           if device == gpu)
            if not current[gpu] and (known[card['uuid']] or card['utilization'] > 5):
                continue
            if current[gpu] >= (1 if pt else CAPACITY) or known[card['uuid']] + reserved >= CAPACITY:
                continue
            local_pt = any(self.jobs[k]['stage'] == 'pt' and c == gpu for k,(_,c) in self.running.items())
            if local_pt or (pt and current[gpu]):
                continue
            avail = int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines()
                             if l.startswith('MemAvailable:')))
            pressure = Path('/proc/pressure/io').read_text().splitlines()
            io_full = float(pressure[1].split()[1].split('=')[1])
            if (card['free_mib'] < (35000 if pt else 15000) or avail < 32*1024**2 or
                    io_full > 15 or os.getloadavg()[0] > 0.95 * len(os.sched_getaffinity(0))):
                continue
            if shutil.disk_usage(self.out).free < 60*1024**3:
                continue
            yield gpu

    def schedule(self, phase, stages, units):
        pt_left = [seed for seed in SEEDS if 'pt' in stages and
                   self.jobs.get(f'pt/BASE/{seed}', {}).get('exit') != 0]
        remaining = collections.deque(u for u in units if self.jobs.get(
            f'{stages[-1]}/{u["identity"]}', {}).get('exit') != 0)
        while pt_left or remaining or any(self.jobs[key]['stage'] != 'pt' for key in self.running) or ('pt' not in stages and self.running):
            info = self.tick(phase)
            if not self.failures:
                for gpu in list(self.assign(info, pt=True)) if pt_left else []:
                    if not pt_left:
                        break
                    seed = pt_left[0]
                    args = self.base_config(dict(root=seed), 'pt')
                    if self.launch('pt', f'BASE/{seed}', gpu, args, self.base_command(), self.project,
                                   python='/opt/conda/envs/MTS/bin/python'):
                        pt_left.pop(0)
                for gpu in list(self.assign(info)) if remaining else []:
                    if not remaining:
                        break
                    unit = remaining[0]
                    if unit['arm']=='BASE' and stages[-1]=='ft':
                        note = self.jobs.get(f'pt/BASE/{unit["root"]}',{})
                        if note.get('exit') != 0:
                            break
                        parent = Path(note['folder'])/'output/deploy.pt'
                        if not parent.is_file():
                            raise ValueError('accepted baseline PT lacks deployment endpoint')
                    else:
                        parent = None
                    if self.model_job(stages[-1], unit, gpu, parent):
                        remaining.popleft()
            if self.failures and not self.running:
                raise RuntimeError(f'workers failed {self.failures!r}')
            time.sleep(2)
        self.tick(phase)

    def model_job(self, stage, unit, gpu, parent=None):
        config = dict(unit)
        if stage == 'test':
            frozen = self.frozen['models'][unit['identity']]
            config.update(checkpoint=frozen['file'], checkpoint_sha256=frozen['sha256'])
            parent = frozen['file']
        if unit['arm'] == 'BASE':
            base = self.base_config(unit, stage, parent)
            if stage == 'test' and base['parent_sha256'] != frozen['sha256']:
                raise ValueError('BASE checkpoint changed after freeze')
            return self.launch(stage, unit['identity'], gpu, base,
                        self.base_command(), self.project, python='/opt/conda/envs/MTS/bin/python')
        else:
            config.update({k: self.reg[k] for k in ('input','input_manifest_sha256','project')})
            return self.launch(stage, unit['identity'], gpu, config, ['-m','src.training.spsn'], WORKTREE)

    def freeze(self):
        models = {}
        for key in self.reg['units']:
            worker = self.jobs[f'ft/{key}']
            if worker['exit'] != 0:
                raise ValueError('FT exit failure prevents freeze')
            path = Path(worker['folder'])/'output/best.pt'
            models[key] = dict(file=str(path), sha256=sha(path))
        self.frozen = dict(models=models, unix=time.time(), registration_sha256=sha(self.out/'registration.json'))
        write(self.out/'frozen.json', self.frozen)

    def run(self):
        if not self.resume:
            self.probes()
        elif read(self.out/'gpu_preflight.json')['status'] != 'PASS':
            raise ValueError('resume requires accepted numeric preflight')

        def order(unit):
            return (-unit['updates'], unit['root'], unit['fold'], unit['arm'])
        units = list(self.reg['units'].values())
        self.schedule('REFERENCE', ('pt','ft'), sorted(
            (u for u in units if u['arm'] in REFERENCES), key=order))
        self.schedule('SPSN_ABLATIONS', ('ft',), sorted(
            (u for u in units if u['arm'] in SPSN or u['arm']=='BASE'), key=order))
        self.freeze()
        self.schedule('FORMAL_TEST', ('test',), sorted(units, key=order))
        formal_report(self.project, self.out, WORKTREE/'reports/new_model')
        self.status('COMPLETE')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--resume-zero-pt', action='store_true')
    args = parser.parse_args()
    if not os.environ.get('TMUX'):
        raise RuntimeError('run inside Uni-Poly tmux')
    lock = (args.out/'writer.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (args.out/'jobs.json').exists() and not args.resume_zero_pt:
        raise RuntimeError('output directory already has accepted work')
    register = args.out/'registration.json'
    if not register.exists():
        value = registered(args.project,args.out)
        write(register,value)
    controller = Controller(args.project,args.out,read(register),args.resume_zero_pt)
    try:
        controller.run()
    except BaseException:
        controller.status('FAILED')
        raise


if __name__=='__main__':
    main()
