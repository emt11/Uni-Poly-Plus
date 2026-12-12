"""Resume the registered SPSN matrix after the r3 configuration write failure."""
import argparse
import collections
import fcntl
import json
import os
import shutil
import time
from pathlib import Path

import torch

from scripts.run_spsn import Controller, WORKTREE, context_counts, read, sha, write

REGISTRATION = '4a9cfb25a015e13260e3d00c8a052a90c3fd1f2536d88cc52a36ecfe3976c6a7'
INTERRUPTED = {f'ft/A{i}/242/egc/fold{fold}' for i in range(1, 6) for fold in (2, 3, 4)}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def host_state():
    def pressure(kind):
        line = Path('/proc/pressure', kind).read_text().splitlines()[1]
        return float(line.split()[1].split('=')[1])
    available = next(int(row.split()[1]) for row in Path('/proc/meminfo').read_text().splitlines()
                     if row.startswith('MemAvailable:'))
    return dict(ram_gib=available / 2**20, shm_gib=shutil.disk_usage('/dev/shm').free / 2**30,
                load=os.getloadavg()[0] / len(os.sched_getaffinity(0)),
                io_full=pressure('io'), memory_full=pressure('memory'))


def slots(host, card, contexts, active):
    if (host['ram_gib'] < 48 or host['shm_gib'] < 2 or host['load'] > .75
            or host['io_full'] > 5 or host['memory_full'] > 1
            or contexts > active or (not active and card['utilization'] > 8)
            or card['temp_c'] >= 80 or card['free_mib'] < 16000):
        return 0
    if card['temp_c'] >= 75 or host['ram_gib'] < 72 or host['io_full'] > 2:
        return 1
    return 4


def released_jobs(previous, accepted):
    status = read(previous/'status.json')
    old = read(previous/'jobs.json')
    check((previous/'PAUSE').is_file() and (previous/'controller.exit').read_text().strip() == '130'
          and status['phase'] == 'FAILED' and not status['running'] and not status['failures']
          and not (previous/'frozen.json').exists(), 'r4 controller has not drained')
    check(all(old.get(k) == v for k, v in accepted.items()), 'r4 altered earlier receipts')
    new = {k: j for k, j in old.items() if k not in accepted}
    check(len(new) == 12 and new.keys() <= INTERRUPTED
          and all(j.get('exit') == 0 and j['stage'] == 'ft' and k == 'ft/'+j['id']
                  and Path(j['folder']) == previous/'jobs'/k for k, j in new.items()),
          'unexpected r4 handover jobs')
    return new


def check_fit(job, unit):
    folder = Path(job['folder'])
    out = folder/'output'
    d = read(out/'consumption.json')
    check(job.get('exit') == 0 and (folder/'worker.exit').read_text().strip() == '0'
          and d['status'] == 'COMPLETE' and d['gpu_uuid'] == job['uuid']
          and d['attempted_updates'] == d['completed_updates'] == unit['updates']
          and d['epochs'] == unit['epochs'] and d['test_rows'] == 0
          and all(d[role+'_rows'] == unit['counts'][role]*d['epochs'] for role in ('train','validation')),
          job['id'] + ': consumption')
    history = [json.loads(line) for line in (out/'history.jsonl').read_text().splitlines()]
    best = read(out/'best.json')
    check([e['epoch'] for e in history] == list(range(1, d['epochs']+1))
          and min(history, key=lambda r: r['validation']['rmse'])['epoch'] == best['epoch']
          and (out/'best.pt').is_file(), job['id'] + ': BEST')
    return out/'best.pt', best


class Recovery(Controller):
    def accept_fit(self, key, j):
        spec = self.reg['units'][j['id']]
        cfg = read(Path(j['folder'])/'job.json')
        check(j['uuid'] == self.reg['cards'][str(j['gpu'])] and
              all(cfg[k] == v for k, v in spec.items()), key)
        path, best = check_fit(j, spec)
        saved = torch.load(path, map_location='meta', weights_only=True)
        check(saved['identity'] == j['id'] and saved['epoch'] == best['epoch']
              and saved['rmse'] == best['validation']['rmse'], key)
        self.inherited[key] = sha(path)

    def restore(self):
        old = self.out.parent/'r1'
        for name in ('status.json', 'jobs.json', 'source_provenance.json'):
            check(sha(old/name) == sha(self.out/'before'/name), 'changed r3 '+name)
        status = read(old/'status.json')
        check(status['phase'] == 'FAILED' and (old/'controller.r3.exit').read_text().strip() == '1'
              and not (old/'frozen.json').exists() and not (old/'jobs/test').exists()
              and {row['unit'] for row in status['running']} == INTERRUPTED, 'wrong incident')
        self.start = status['started']
        check(sha(self.out/'registration.json') == sha(old/'registration.json') == REGISTRATION
              and self.project == Path(self.reg['project'])
              and sha(self.out/'gpu_preflight.json') == sha(old/'gpu_preflight.json')
              and sha(Path(self.reg['input'])/'manifest.json') == self.reg['input_manifest_sha256'],
              'inputs or registration changed')
        prov = read(old/'source_provenance.json')
        for name, entry in prov['baseline_files'].items():
            check(sha(self.project/name) == entry['current_sha256'], 'changed BASE source '+name)
        for name, digest in prov['spsn_sha']['49d764c'].items():
            if name != 'scripts/run_spsn.py':
                check(sha(WORKTREE/name) == digest, 'changed model source '+name)
        splits = {u['task']: u['split_sha256'] for u in self.reg['units'].values()}
        for task, digest in splits.items():
            check(sha(self.project/'data/splits/mips_paper5_outer'/f'{task}.json') == digest, task)
        partial = {}
        self.inherited = {}
        for key, j in read(old/'jobs.json').items():
            folder = Path(j['folder'])
            check(j['uuid'] == self.reg['cards'][str(j['gpu'])] and key == j['stage']+'/'+j['id'], key)
            if key in INTERRUPTED:
                d = read(folder/'output/consumption.json')
                check('exit' not in j and not (folder/'worker.exit').exists() and d['status'] == 'RUNNING'
                      and not Path('/proc', str(j['pid'])).exists()
                      and d['attempted_updates'] == d['completed_updates'] == d['epochs']*91
                      and d['test_rows'] == 0 and d['gpu_uuid'] == j['uuid'], key)
                partial[key] = dict(folder=j['folder'], exit=None, updates_lower=d['completed_updates'],
                                    updates_reserved=d['completed_updates']+91, epochs=d['epochs'])
                continue
            check(j['exit'] == 0 and (folder/'worker.exit').read_text().strip() == '0', key)
            if j['stage'] == 'pt':
                d = read(folder/'output/consumption.json')
                check(d['status'] == 'COMPLETE' and d['gpu_uuid'] == j['uuid'] and
                      d['completed_updates'] == d['attempted_updates'] == 10000
                      and d['presentations'] == 10080000, key)
                self.inherited[key] = sha(folder/'output/deploy.pt')
            elif j['stage'] == 'ft':
                self.accept_fit(key, j)
            self.jobs[key] = j
        previous = self.out.parent/'r4'
        released = released_jobs(previous, self.jobs)
        for key, j in released.items():
            self.accept_fit(key, j)
            self.jobs[key] = j
        remaining = [v for k, v in self.reg['units'].items() if 'ft/'+k not in self.jobs]
        counts = collections.Counter(j['stage'] for j in self.jobs.values())
        check(counts == {'probe': 5, 'pt': 3, 'ft': 492} and set(partial) == INTERRUPTED
              and sum(v['updates_reserved'] for v in partial.values()) == 18837
              and len(remaining) == 558 and sum(u['updates'] for u in remaining) == 603840
              and all(u['arm'] in ('A1','A2','A3','A4','A5','BASE') for u in remaining), 'invalid handover')
        write(self.out/'handover.json', dict(original_started=self.start, accepted=counts, partial=partial,
              inherited_sha256=self.inherited, remaining_ft=len(remaining), remaining_updates=603840,
              ft_attempt_cap=1065, updates_lower_if_complete=1913472, updates_cap=1914837,
              prior_controller_exits=[1,1,1,130], zero_update_failed_pt=3, r4_drained=list(released)))
        self.last_sample = 0
        self.previous_load = None

    def assign(self, info, *, pt=False):
        check(not pt, 'no new PT permitted')
        host = host_state()
        known = context_counts()
        active = collections.Counter(gpu for _, gpu in self.running.values())
        limits = {i: slots(host, card, known[card['uuid']], active[i]) for i, card in info.items()}
        now = time.time()
        if now - self.last_sample > 60 or (limits, active) != self.previous_load:
            with (self.out/'resources.jsonl').open('a') as f:
                f.write(json.dumps(dict(time=now, host=host, cards=info, contexts=known, limits=limits,
                                        active=active))+'\n')
            self.previous_load = (limits, active)
            self.last_sample = now
        if shutil.disk_usage(self.out).free < 80*2**30 or (self.out/'PAUSE').exists():
            return
        for gpu in sorted(info, key=lambda i: active[i]):
            if active[gpu] < limits[gpu]:
                # Ramp up serially on each card while FT workers initialize.
                if any(gpu == other and self.jobs[k]['stage'] == 'ft' and
                       now-self.jobs[k]['start'] < 8 for k, (_, other) in self.running.items()):
                    continue
                yield gpu

    def base_config(self, unit, stage, parent=None):
        cfg = super().base_config(unit, stage, parent)
        if stage == 'ft':
            check(cfg['parent_sha256'] == self.inherited[f'pt/BASE/{unit["root"]}'], 'PT digest changed')
        return cfg

    def freeze(self):
        for key, unit in self.reg['units'].items():
            path, _ = check_fit(self.jobs['ft/'+key], unit)
            if 'ft/'+key in self.inherited:
                check(sha(path) == self.inherited['ft/'+key], 'inherited file changed '+key)
        super().freeze()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True, type=Path)
    out = parser.parse_args().out.resolve()
    check(os.environ.get('TMUX') and (out/'cpu.exit').read_text().strip() == '0', 'tmux and CPU receipt required')
    with ((out.parent/'r1/writer.lock').open('r') as first,
          (out.parent/'r4/writer.lock').open('r') as fourth, (out/'writer.lock').open('a') as current):
        for lock in (first, fourth, current):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check(not (out/'jobs.json').exists() and not (out/'jobs').exists(), 'fresh recovery directory required')
        ctrl = Recovery(out.parents[2], out, read(out/'registration.json'), True)
        try:
            ctrl.run()
        except BaseException:
            # A failed launch must not leave children without a parent recording their exits.
            ctrl.status('DRAINING')
            while ctrl.running:
                ctrl.reap()
                time.sleep(1)
            ctrl.status('FAILED')
            raise


if __name__ == '__main__':
    main()
