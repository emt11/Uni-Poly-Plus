"""Observe host I/O pressure and throttle the campaign's own data access."""
import fcntl
import json
import os
from pathlib import Path
import signal
import time

from scripts.periodic_opt_device import PARALLEL_SELECTOR, SELECTOR, attempt_gpu, monitored_gpus

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'results/ua3d_optimization_20261124'
LOG=ROOT/'logs/ua3d_optimization_20261124'
STATE=LOG/'io_guard_state.json'
EVENTS=LOG/'io_guard_events.jsonl'
SAMPLE_SECONDS = 5
HIGH_PRESSURE = 25
LOW_PRESSURE = 8
HIGH_SAMPLES = 3
LOW_SAMPLES = 6


def io_full_avg10():
    with Path('/proc/pressure/io').open() as f:
        full = next(line for line in f if line.startswith('full '))
    return float(next(v.split('=')[1] for v in full.split() if v.startswith('avg10=')))


class PretrainingIO:
    """Throttle the ordered consumer. DataLoader's four existing requests can finish."""

    def __init__(self, folder):
        self.events = folder/'io_backpressure.jsonl'
        self.next_sample = 0.
        self.high = 0

    def wait_for_read(self, micro, prepared):
        if time.monotonic() < self.next_sample:
            return
        pressure = io_full_avg10()
        self.next_sample = time.monotonic()+SAMPLE_SECONDS
        self.high = self.high+1 if pressure >= HIGH_PRESSURE else 0
        if self.high < HIGH_SAMPLES:
            return

        def record(action, value):
            with self.events.open('a') as f:
                f.write(json.dumps(dict(time=time.time(), action=action, io_full_avg10=value,
                        next_micro_index=micro, prepared_presentations=prepared.value))+'\n')

        record('pause_reads', pressure)
        low = 0
        while low < LOW_SAMPLES:
            time.sleep(SAMPLE_SECONDS)
            pressure = io_full_avg10()
            low = low+1 if pressure < LOW_PRESSURE else 0
        record('resume_reads', pressure)
        self.high = 0
        self.next_sample = time.monotonic()+SAMPLE_SECONDS


class SharedPretrainingIO(PretrainingIO):
    """Let the additional PT worker yield at a microbatch boundary under pressure."""

    def wait_for_read(self, micro, prepared):
        if time.monotonic() < self.next_sample:
            return
        from scripts.opt_base_retrain_queue import admissible, resource_sample
        from scripts.periodic_opt_device import PHYSICAL_GPUS
        paused = False
        while True:
            sample = resource_sample(PHYSICAL_GPUS)
            ready = admissible(sample, 12*2**30, PHYSICAL_GPUS)
            if (paused and ready) or (not paused and not ready):
                with self.events.open('a') as f:
                    f.write(json.dumps(dict(action='resume_shared_pt' if ready else 'pause_shared_pt',
                            next_micro_index=micro, prepared_presentations=prepared.value, **sample))+'\n')
            if ready:
                self.next_sample = time.monotonic() + SAMPLE_SECONDS
                return
            paused = True
            time.sleep(SAMPLE_SECONDS)


def read(path):
    return json.loads(path.read_text())


def identity(pid):
    try:
        fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return int(fields[19])
    except (FileNotFoundError,ProcessLookupError):
        return None


def fold_workers():
    owned={}
    allowed = monitored_gpus()
    for path in RUN.glob('[0-9][0-9]/r1/status.json'):
        status=read(path)
        if status.get('phase')!='fit':
            continue
        for unit in status.get('running',[]):
            parent=unit['pid']
            device = unit if 'physical_gpu' in unit else status
            physical = attempt_gpu(device)
            if not parent or physical not in allowed:
                continue
            if unit.get('start_tick') is not None and identity(parent) != unit['start_tick']:
                continue
            try:
                children=Path(f'/proc/{parent}/task/{parent}/children').read_text().split()
                for value in children:
                    pid=int(value)
                    tick=identity(pid)
                    if tick is None:
                        continue
                    cmd=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')[:-1]
                    if (len(cmd)==8 and cmd[1]==b'-m' and cmd[2] in (b'scripts.opt_fold',b'scripts.opt_finetune',b'scripts.opt_residual_fold')
                            and cmd[3]==b'fit' and b'/'.join(cmd[4:7]).decode()==unit['key']
                            and Path(os.fsdecode(cmd[7])).is_relative_to(path.parent/'fit')):
                        env = dict(part.split(b'=', 1) for part in Path(f'/proc/{pid}/environ').read_bytes().split(b'\0')
                                   if b'=' in part)
                        expected = str(physical).encode()
                        if (env.get(b'CUDA_VISIBLE_DEVICES') != expected or env.get(SELECTOR.encode(), b'2') != expected
                                or env.get(PARALLEL_SELECTOR.encode(), b'0') != b'0'):
                            continue
                        if identity(pid) == tick:
                            owned[str(pid)]=dict(tick=tick,key=unit['key'],study=path.parent.parent.name,
                                                 start=unit['start'],physical_gpu=physical)
            except (FileNotFoundError,ProcessLookupError):
                continue
    return owned


def persist(held):
    stage=STATE.with_suffix('.tmp')
    stage.write_text(json.dumps(held))
    stage.replace(STATE)


def event(action,pid,unit,pressure):
    with EVENTS.open('a') as stream:
        stream.write(json.dumps(dict(time=time.time(),action=action,pid=int(pid),io_full_avg10=pressure,**unit))+'\n')


def send(pid,unit,sig):
    try:
        fd=os.pidfd_open(int(pid))
    except ProcessLookupError:
        return False
    try:
        if identity(pid)!=unit['tick']:
            return False
        signal.pidfd_send_signal(fd,sig)
        return True
    except ProcessLookupError:
        return False
    finally:
        os.close(fd)


def main():
    finished=False
    def finish(*_):
        nonlocal finished
        finished=True
    for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):
        signal.signal(sig,finish)
    with (LOG/'io_guard.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        held=read(STATE) if STATE.exists() else {}
        high=low=0
        last_sample=0.
        pressure=0.
        try:
            while not finished:
                workers=fold_workers()
                for pid in list(held):
                    if identity(pid)!=held[pid]['tick']:
                        del held[pid]
                        persist(held)
                pressure=io_full_avg10()
                if time.monotonic()-last_sample>=15:
                    record=dict(time=time.time(),io_full_avg10=pressure,load1=os.getloadavg()[0],
                                available_kib=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))),
                                workers={})
                    for pid,unit in workers.items():
                        try:
                            values=dict(row.split(': ') for row in Path('/proc',pid,'io').read_text().splitlines())
                            if identity(pid)==unit['tick']:
                                record['workers'][pid]=dict(key=unit['key'],physical_gpu=unit['physical_gpu'],
                                                            read_bytes=int(values['read_bytes']),write_bytes=int(values['write_bytes']))
                        except (FileNotFoundError,ProcessLookupError):
                            continue
                    with (LOG/'serial_resource_samples.jsonl').open('a') as samples:
                        samples.write(json.dumps(record)+'\n')
                    last_sample=time.monotonic()
                high=high+1 if pressure>=HIGH_PRESSURE else 0
                low=low+1 if pressure<LOW_PRESSURE else 0
                if high>=HIGH_SAMPLES:
                    active=sorted(((pid,u) for pid,u in workers.items() if pid not in held),key=lambda x:x[1]['start'])
                    for pid,u in active:
                        # Record ownership first so an interrupted guard can recover this exact process.
                        held[pid]=u
                        persist(held)
                        if send(pid,u,signal.SIGSTOP):
                            event('pause',pid,u,pressure)
                        else:
                            del held[pid]
                            persist(held)
                elif low>=LOW_SAMPLES and held:
                    pid=min(held,key=lambda p:held[p]['start'])
                    u=held[pid]
                    if send(pid,u,signal.SIGCONT):
                        event('resume',pid,u,pressure)
                    del held[pid]
                    persist(held)
                    low=0
                audit=RUN/'28/r1/audit.json'
                if audit.is_file() and read(audit).get('exit')==0:
                    break
                time.sleep(SAMPLE_SECONDS)
        finally:
            for pid,u in list(held.items()):
                if send(pid,u,signal.SIGCONT):
                    event('resume_on_exit',pid,u,pressure)
            persist({})


if __name__=='__main__':
    main()
