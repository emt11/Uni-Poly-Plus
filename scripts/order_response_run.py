"""Exclusive P1 dispatcher, with no authority to resume or modify CHAINMAP."""
import argparse
from contextlib import ExitStack
from datetime import datetime
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import zipfile

from scripts import gpu_slots
from scripts.chainmap_common import GPU, ROOT, iso, host, headroom, append, write, require, sha256
from scripts.chainmap_control import gpu_inventory, sources
from scripts.order_response import PLAN, NAME, OUT, LOG, GRID, SOURCE, inventory, contract


def deadline(stamp):
    t = datetime.fromisoformat(stamp)
    require(t.tzinfo is not None, 'include UTC offset')
    return t.timestamp()


class Dispatcher:
    def __init__(self, admit, stop):
        self.admit, self.stop = admit, stop
        self.active, self.jobs = {}, {}
        self.phase, self.last, self.stopping = 'start', 0, False
        self.code = sources()
        self.runtime = ROOT/'Data'/NAME
        for path in (OUT, LOG, self.runtime):
            require(path.resolve() == path, 'nonlocal path')
            path.mkdir(parents=True, exist_ok=False)
        with zipfile.ZipFile(OUT/'source.zip', 'x', compression=zipfile.ZIP_DEFLATED) as z:
            for rel in [*self.code, 'CURRENT_PLAN.md','MODEL_OPTIMIZATION_PLAN.md','AGENTS.md','SOTA_RESULT.md']:
                z.write(ROOT/rel, rel)
        write(OUT/'start.json', dict(plan=PLAN, contract=contract(), time=time.time(), utc=iso(),
              admit=admit, stop=stop, argv=sys.argv, executable=sys.executable, cwd=str(ROOT),
              pid=os.getpid(), pane=os.environ['TMUX_PANE'], sha=sha256(OUT/'source.zip'),
              git=subprocess.check_output(['git','status','--short'],text=True),
              head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
              locks=subprocess.check_output(['lslocks'],text=True), devices=gpu_inventory()))

    def status(self, state, message=''):
        write(OUT/'status.json', dict(utc=iso(), plan=PLAN, phase=self.phase, status=state,
              pid=os.getpid(), active=list(self.active), completed=sum(j['exit']==0 for j in self.jobs.values()),
              reason=message, independent_review='PENDING'), replace=True)

    def check(self):
        if self.stopping or (OUT/'STOP').exists() or time.time() >= self.stop:
            raise InterruptedError('stopped')
        if time.time() - self.last > 1750:
            du = subprocess.check_output(['du','-sc','-B1','logs','results'],text=True)
            append(OUT/'inspection.jsonl', dict(utc=iso(), du=du, host=host(), devices=gpu_inventory()))
            require(int(du.strip().splitlines()[-1].split()[0]) <= 300_000_000_000, 'disk review')
            self.last = time.time()

    def launch(self, mode, uid=None, gpu=None):
        self.check()
        require(time.time() < self.admit, 'admission closed')
        gpu_job = mode in ('solve','test')
        require((gpu_job and gpu in (2,3) and uid in GRID) or
                (mode in ('register','seal','report') and uid is gpu is None), 'unregistered launch')
        name = mode+'-'+uid if uid else mode
        require(name not in self.jobs, 'duplicate claim')
        s, devices = host(), gpu_inventory()
        append(OUT/'admission.jsonl', dict(utc=iso(), name=name, gpu=gpu, host=s, devices=devices))
        if not headroom(s):
            return False
        if gpu_job:
            card = devices[gpu]
            if card['apps'] or card['free'] < 14336 or card['temp'] >= 80 or card['util'] > 95:
                return False
        require(self.code == sources(), 'source drift')
        with ExitStack() as stack:
            fds = ()
            if gpu_job:
                lease = gpu_slots.reserve(ROOT, GPU[gpu], 'test' if mode == 'test' else 'ft')
                if lease is None:
                    return False
                stack.enter_context(lease)
                fds = tuple(lease.fds)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=GPU[gpu] if gpu_job else '',
                       ORDER_PLAN=PLAN, ORDER_CONTROLLER=str(os.getpid()), ORDER_GPU=str(gpu),
                       ORDER_FDS=','.join(map(str, fds)), ORDER_STOP=str(self.stop), PYTHONPATH=str(ROOT),
                       CUBLAS_WORKSPACE_CONFIG=':4096:8', PYTHONHASHSEED='20261028',
                       OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                       NUMEXPR_NUM_THREADS='1', CUDA_DEVICE_ORDER='PCI_BUS_ID',
                       CUDA_CACHE_PATH=str(self.runtime/'cuda'), XDG_CACHE_HOME=str(self.runtime/'xdg'))
            cmd = [sys.executable,'-B','-u','-m','scripts.order_response',mode] + ([uid] if uid else [])
            log = LOG/(name+'.log')
            h = stack.enter_context(log.open('xb'))
            job = dict(name=name, time=time.time(), utc=iso(), cmd=cmd, cwd=str(ROOT), gpu=gpu,
                       uuid=env['CUDA_VISIBLE_DEVICES'], slot=lease.name if gpu_job else None,
                       log=str(log), exit=None)
            append(OUT/'events.jsonl', dict(event='claim', **job))
            proc = subprocess.Popen(cmd, env=env, pass_fds=fds, stdout=h, stderr=subprocess.STDOUT,
                                    start_new_session=True)
            job['pid'] = proc.pid
            self.jobs[name] = job
            self.active[name] = proc, stack.pop_all()
            write(OUT/'jobs.json', self.jobs, replace=True)
            append(OUT/'events.jsonl', dict(event='launch', **job))
            self.status('RUNNING')
            return True

    def reap(self, name, stop=False):
        proc, stack = self.active[name]
        if stop and proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
        try:
            code = proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            code = proc.wait()
        stack.close()
        del self.active[name]
        self.jobs[name].update(exit=code, end_time=time.time(), end=iso(), interrupted=stop)
        write(OUT/'jobs.json', self.jobs, replace=True)
        append(OUT/'events.jsonl', dict(event='reap', **self.jobs[name]))
        if not stop:
            require(code == 0, 'worker failed '+name+' exit '+str(code))

    def stage(self, phase):
        self.phase = phase
        downstream = phase in ('solve', 'test')
        queue = list(GRID) if downstream else [None]
        while queue or self.active:
            self.check()
            for name,(p,_) in list(self.active.items()):
                if p.poll() is not None:
                    self.reap(name)
            if queue and time.time() >= self.admit and not self.active:
                raise TimeoutError('admission closed')
            for gpu in ((2,3) if downstream else (None,)):
                if not queue or time.time() >= self.admit:
                    break
                if any(self.jobs[k]['gpu'] == gpu for k in self.active):
                    continue
                if self.launch(phase, queue[0], gpu):
                    queue.pop(0)
            self.status('RUNNING')
            if queue or self.active:
                time.sleep(3)

    def halt(self, *_):
        self.stopping = True

    def execute(self):
        signal.signal(signal.SIGTERM, self.halt)
        signal.signal(signal.SIGINT, self.halt)
        try:
            for phase in ('register','solve','seal','test','report'):
                self.stage(phase)
            require(len(self.jobs) == 423, 'incomplete job ledger')
        except BaseException as e:
            for name in list(self.active):
                self.reap(name, stop=True)
            self.status('STOPPED', str(e))
            raise
        self.status('COMPLETE')


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--admit', required=True, type=deadline)
    cli.add_argument('--stop', required=True, type=deadline)
    args = cli.parse_args()
    require(os.environ.get('TMUX') and Path.cwd() == ROOT and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
            and not os.environ.get('UNI_POLY_SEED_POLICY') and time.time() < args.admit < args.stop,
            'tmux, CPU-only coordinator and valid clock required')
    require(not OUT.exists() and not LOG.exists(), 'previous cycle exists')
    with (SOURCE/'controller.lock').open('r') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check = inventory()
        require(not check['missing'] and check['source_closed'], 'unavailable CHAINMAP parents')
        Dispatcher(args.admit, args.stop).execute()


if __name__ == '__main__':
    main()
