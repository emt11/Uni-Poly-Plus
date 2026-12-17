"""Sole tmux dispatcher. No validation or TEST score participates in admission."""
from collections import Counter, deque
import fcntl
import os
from pathlib import Path
import re
import signal
import subprocess as sp
import sys
import time
import traceback
from zipfile import ZipFile, ZIP_DEFLATED

from scripts import gpu_slots
from scripts.chainmap_common import ROOT, append, write, read_json, sha256, iso, host, headroom, require
from scripts.chainmap_control import sources
from scripts.ft_drift_common import (PLAN, GPU, ARMS, ADMIT, STOP, OUT, LOG, RUNTIME, safe,
    protocol, charge, registered, start_tick, fit_name, folder_for, success)

interrupted = None


def halt(signum, frame):
    global interrupted
    interrupted = signum


def inventory():
    def smi(section, fields):
        out = sp.check_output(['nvidia-smi', '-i', '0,1,2,3', f'--query-{section}={fields}',
                               '--format=csv,noheader,nounits'], text=True, timeout=15)
        return [row.split(', ') for row in out.splitlines() if row]
    cards = {}
    for i, uuid, free, load, temp in smi('gpu', 'index,uuid,memory.free,utilization.gpu,temperature.gpu'):
        require(GPU[int(i)] == uuid, 'physical UUID changed')
        cards[int(i)] = dict(uuid=uuid, free=int(free), util=int(load), temp=int(temp), apps=[])
    require(cards.keys() == GPU.keys(), 'missing GPU')
    for uuid, pid, mem in smi('compute-apps', 'gpu_uuid,pid,used_gpu_memory'):
        for card in cards.values():
            if uuid == card['uuid']:
                card['apps'].append([int(pid), mem])
    return cards


def capacity(card, local):
    return (len(local) < 3 and len(card['apps']) == len(local) and card['free'] >= 14336
            and card['temp'] < 80 and card['util'] <= 95 and
            all((OUT/'contexts'/(k+'.json')).is_file() for k in local))


def environment():
    env = dict(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUBLAS_WORKSPACE_CONFIG=':4096:8',
               PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE='1', PYTHONHASHSEED='20261028',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               NUMEXPR_NUM_THREADS='1', BLIS_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
    for var, name in [('CUDA_CACHE_PATH','cuda'), ('XDG_CACHE_HOME','xdg'), ('TORCH_HOME','torch'),
                      ('TRITON_CACHE_DIR','triton'), ('TORCHINDUCTOR_CACHE_DIR','inductor'),
                      ('TMPDIR','tmp'), ('MPLCONFIGDIR','mpl')]:
        path = RUNTIME/name
        require(path.resolve() == path, 'unsafe cache')
        path.mkdir(exist_ok=True)
        env[var] = str(path)
    return env


class Controller:
    def __init__(self, rev):
        self.rev = rev
        self.root = OUT/'control'/rev
        self.root.mkdir(parents=True)
        self.stage = 'setup'
        self.active = {}
        self.jobs = read_json(OUT/'jobs.json') if (OUT/'jobs.json').exists() else {}
        require(all(j['exit'] is not None for j in self.jobs.values()), 'unreconciled jobs')
        require(not any(j['mode']=='test' and j['exit'] != 0 for j in self.jobs.values()), 'TEST failed')
        self.done = {j['name'] for j in self.jobs.values() if j['exit'] == 0}
        self.last_du = self.last_status = 0
        self.env = environment()
        self.src = sources()
        with ZipFile(self.root/'source.zip', 'x', compression=ZIP_DEFLATED) as z:
            for name in [*self.src, 'CURRENT_PLAN.md', 'MODEL_OPTIMIZATION_PLAN.md', 'AGENTS.md', 'SOTA_RESULT.md']:
                z.write(ROOT/name, name)
        self.start = dict(plan=PLAN, protocol=protocol(), revision=rev, utc=iso(), cwd=str(ROOT),
                          argv=sys.orig_argv, env=self.env, pid=os.getpid(), start_tick=start_tick(os.getpid()),
                          tmux=os.environ['TMUX_PANE'], sha=sha256(self.root/'source.zip'), files=self.src,
                          plan_sha=sha256(ROOT/'CURRENT_PLAN.md'), host=host(), devices=inventory(),
                          git=sp.check_output(['git','status','--short'], text=True),
                          head=sp.check_output(['git','rev-parse','HEAD'], text=True).strip(),
                          locks=sp.check_output(['lslocks'], text=True))
        write(self.root/'start.json', self.start)
        self.publish()

    def publish(self, status='RUNNING', reason=''):
        live = {}
        for k in self.active:
            job = self.jobs[k]
            if job['mode'] == 'fit':
                path = folder_for(job)/'consumption.json'
                if path.exists():
                    live[k] = read_json(path)
        event = dict(plan=PLAN, revision=self.rev, stage=self.stage, status=status, utc=iso(),
                     started=self.start['utc'], pid=os.getpid(), start_tick=self.start['start_tick'],
                     active=list(self.active), progress=live, reason=reason, budget=charge(self.jobs),
                     completed=dict(Counter(j['mode'] for j in self.jobs.values() if j['exit']==0)),
                     failed=[k for k,j in self.jobs.items() if j['exit'] not in (None,0)],
                     independent_review='PENDING')
        write(OUT/'status.json', event, replace=True)
        if status != 'RUNNING':
            write(self.root/'end.json', event)
        self.last_status = time.time()
        print(event['utc'], status, self.stage, event['completed'], len(self.active), reason, flush=True)

    def check(self):
        if interrupted or (OUT/'STOP').exists() or time.time() >= STOP:
            raise InterruptedError(f'STOP {interrupted}')
        if time.time()-self.last_du >= 1750:
            disk = sp.check_output(['du','-sc','-B1','logs','results'], text=True)
            total = int(disk.rstrip().splitlines()[-1].split()[0])
            cache = int(sp.check_output(['du','-s','-B1',str(RUNTIME)], text=True).split()[0])
            append(OUT/'inspection.jsonl', dict(utc=iso(), du=disk, total=total, cache=cache,
                   host=host(), devices=inventory(), budget=charge(self.jobs), active=list(self.active)))
            self.last_du = time.time()
            require(total < 300_000_000_000 and cache < 10_000_000_000, 'disk inspection required')

    def reap(self):
        bad = []
        for k,(proc,log,lease) in list(self.active.items()):
            if proc.poll() is None:
                continue
            rc = proc.wait()
            log.close()
            if lease:
                lease.close()
            j = self.jobs[k]
            j.update(exit=rc, end=iso(), end_time=time.time())
            append(OUT/'events.jsonl', dict(event='reap', **j))
            del self.active[k]
            if rc == 0:
                self.done.add(j['name'])
            else:
                bad.append((k,rc))
            write(OUT/'jobs.json', self.jobs, replace=True)
        return bad

    def tick(self):
        self.check()
        bad = self.reap()
        if bad:
            self.publish(reason='worker failure '+str(bad))
            raise RuntimeError(f'worker failure {bad}')
        if time.time()-self.last_status > 25:
            append(OUT/'resources.jsonl', dict(utc=iso(), host=host(), gpu=inventory(), active=list(self.active)))
            self.publish()

    def terminate(self):
        for sig in (signal.SIGTERM, signal.SIGKILL):
            for proc,_,_ in self.active.values():
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, sig)
                    except ProcessLookupError:
                        pass
            until = time.time()+10
            while self.active and time.time() < until:
                self.reap()
                if self.active:
                    time.sleep(.25)
        require(not self.active, 'unreaped process')

    def launch(self, mode, name, uid=None, arm=None, gpu=None, steps=0):
        self.check()
        key = self.rev+'--'+name
        require(key not in self.jobs and name not in self.done, 'duplicate claim')
        local = [k for k in self.active if self.jobs[k]['gpu']==gpu]
        if gpu is not None and len(local) >= 3:
            return False
        h, cards = host(), inventory()
        ok = headroom(h) and (gpu is None or capacity(cards[gpu], local))
        append(OUT/'admission.jsonl', dict(utc=iso(), key=key, host=h, gpu=cards, request=gpu,
               active=list(self.active), headroom=ok))
        if not ok:
            return False
        require(all(sha256(ROOT/p) == v for p,v in self.src.items() if p.startswith(('src/','scripts/'))),
                'code changed during run')
        require(not os.environ.get('UNI_POLY_SEED_POLICY'), 'unexpected seed override')
        path = LOG/(key+'.log')
        cmd = [sys.executable, '-B']
        if mode == 'suite':
            cmd.extend(['-m','pytest','-q','-p','no:cacheprovider','tests/test_ft_drift.py'])
        else:
            cmd.extend(['-u','-m','scripts.ft_drift_worker',mode,key])
        job = dict(key=key, name=name, mode=mode, uid=uid, arm=arm, gpu=gpu, steps=steps, plan=PLAN,
                   revision=self.rev, uuid=GPU.get(gpu,''), cmd=cmd, log=str(path), cwd=str(ROOT), exit=None)
        charge({**self.jobs, key:job})
        if mode in ('test','fit'):
            require(not folder_for(job).exists(), 'occupied output')
        lease = None
        if gpu is not None:
            lease = gpu_slots.reserve(ROOT, GPU[gpu], 'ft' if mode=='fit' else 'test')
            if lease is None:
                return False
        log = None
        try:
            env = os.environ.copy()
            env.update(self.env, CUDA_VISIBLE_DEVICES=job['uuid'], FT_DRIFT_PARENT=str(os.getpid()),
                       FT_DRIFT_FDS=','.join(map(str,lease.fds)) if lease else '', FT_DRIFT_JOB=key)
            job.update(slot=lease.name if lease else None, time=time.time(), start=iso())
            require(job['time'] < ADMIT, 'admission closed')
            log = path.open('xb')
            append(OUT/'events.jsonl', dict(event='claim', **job))
            proc = sp.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=sp.STDOUT,
                            start_new_session=True, pass_fds=tuple(lease.fds) if lease else ())
        except BaseException:
            if log:
                log.close()
            if lease:
                lease.close()
            raise
        self.active[key] = (proc, log, lease)
        self.jobs[key] = job
        job.update(pid=proc.pid, start_tick=start_tick(proc.pid))
        write(OUT/'jobs.json', self.jobs, replace=True)
        append(OUT/'events.jsonl', dict(event='start', **job))
        return True

    def stage_run(self, mode, queues):
        self.stage = mode
        self.publish()
        # Confirm the first real FT worker can update before filling the remaining slots.
        starting = mode == 'fit' and not any(n.startswith('fit-') for n in self.done)
        while self.active or any(queues.values()):
            self.tick()
            if starting and self.active:
                first = self.jobs[next(iter(self.active))]
                state = folder_for(first)/'consumption.json'
                if not state.exists() or read_json(state)['completed'] < 2:
                    time.sleep(1)
                    continue
                starting = False
            if time.time() >= ADMIT:
                if not self.active:
                    require(not any(queues.values()), 'admission closed')
                    break
                time.sleep(1)
                continue
            sent = False
            for i, q in queues.items():
                if q and self.launch(mode, **q[0]):
                    q.popleft()
                    sent = True
                    if starting:
                        break
            if not sent:
                time.sleep(2 if self.active else 5)
        self.publish()

    def solo(self, mode):
        if mode not in self.done:
            self.stage_run(mode, {None:deque([dict(name=mode)])})
        success(self.jobs, mode)

    def run(self):
        self.solo('suite')
        self.solo('register')
        reg, _ = registered()
        fits, tests = ({i:deque() for i in GPU} for _ in range(2))
        for j, (uid,info) in enumerate(sorted(reg['units'].items(), key=lambda x: -x[1]['steps'])):
            i = info['gpu']
            for n in range(4):
                a = ARMS[(j+n)%4]
                name = fit_name(uid, a)
                if name not in self.done:
                    fits[i].append(dict(name=name, uid=uid, arm=a, gpu=i, steps=info['steps']))
            if 'test-'+uid not in self.done:
                tests[i].append(dict(name='test-'+uid, uid=uid, gpu=i))
        self.stage_run('fit', fits)
        require(sum(j['mode']=='fit' and j['exit']==0 for j in self.jobs.values())==840, 'incomplete FT grid')
        self.solo('seal')
        self.stage_run('test', tests)
        self.solo('report')
        self.publish('COMPLETE')


def main(rev):
    safe()
    require(re.fullmatch(r'r[1-9][0-9]*',rev) and os.environ['CUDA_VISIBLE_DEVICES']==''
            and time.time() < ADMIT, 'invalid controller')
    for path in (OUT, LOG, RUNTIME):
        if rev == 'r1':
            path.mkdir(parents=True)
        else:
            require(path.is_dir(), 'no previous attempt')
    for path in ('contexts','fit','test'):
        (OUT/path).mkdir(exist_ok=True)
    with (OUT/'controller.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, halt)
        ctl = Controller(rev)
        try:
            ctl.run()
        except BaseException:
            error = traceback.format_exc()
            ctl.terminate()
            ctl.publish('STOPPED', error)
            raise


if __name__ == '__main__':
    main(sys.argv[1])
