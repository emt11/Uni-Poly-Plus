"""Register, execute and audit the PH stability experiment on physical GPU 2."""

import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from scripts.ph_stability_eval import (ARMS, FOLDS, FT_ROOTS, HISTORICAL_BASE, PAIRS, PT_SEEDS, PRIMARY,
                                       TASKS, TASK_LABELS, analyze, load_cohort, prediction_scores,
                                       read_json, sha256)
from src.training.seed_policy import ENV as SEED_POLICY_ENV, HISTORICAL_HASH_SEED


ROOT = Path(__file__).resolve().parents[1]
PLAN = 'UA3D-PH-STABILITY-20261210/r1'
GPU = 2
GPU_UUID = 'GPU-31456dd5-a421-142b-644b-7a80f482dfb9'
GPU_LOCK = ROOT / 'results/ua3d_optimization_20261124/gpu_controller.lock'
STAGES = ('pt', 'ft', 'test')
ARTIFACT = {'pt': 'deploy.pt', 'ft': 'best.pt', 'test': 'predictions.csv'}
WORKER = 'scripts.ph_stability_worker'
PT_UPDATES, PT_BATCH, PT_MICRO = 10_000, 1008, 168
FT_EPOCHS, FT_BATCH = 70, 24
COUNTERS = ('attempted_updates', 'completed_updates', 'presentations', 'prepared_presentations',
            'microbatches', 'epochs', 'train_rows', 'validation_rows', 'test_rows')
REPORT_SECONDS = 1800
POLL_SECONDS = 10
GIB = 2**30
DISK_LIMIT = 300_000_000_000
CACHE_PROTOCOL = {'schema': 'ph-stability-targets-v1', 'rows': 910756, 'selected': 32768}
ENTRY_SOURCES = {
    'scripts/ph_stability.py', 'scripts/ph_stability_eval.py', 'scripts/ph_stability_prepare.py',
    'scripts/ph_stability_worker.py', 'src/dataset/ph_stability_cache.py', 'src/dataset/ph_stability_input.py',
    'src/dataset/ph_stability_targets.py', 'src/modules/ph_stability.py',
}


def write_json(path, value):
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with tmp.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    os.replace(tmp, path)


def matrix(cohort):
    pt_inventory = []
    for arm in dict.fromkeys(arm[0] for arm in ARMS):
        for pt_seed in PT_SEEDS:
            pt_inventory.append({'id': f'pt/{arm}/pt{pt_seed}', 'stage': 'pt', 'arm': arm, 'pt_seed': pt_seed,
                                 'expected': {'attempted_updates': PT_UPDATES, 'completed_updates': PT_UPDATES,
                                              'presentations': PT_UPDATES * PT_BATCH,
                                              'prepared_presentations': PT_UPDATES * PT_BATCH,
                                              'microbatches': PT_UPDATES * (PT_BATCH // PT_MICRO)}})
    downstream = {'ft': [], 'test': []}
    for variant in ARMS:
        for pt_seed in PT_SEEDS:
            for ft_root in FT_ROOTS:
                for task in TASKS:
                    for fold in FOLDS:
                        fold_data = cohort[task]['folds'][fold]
                        key = f'{variant}/pt{pt_seed}/ft{ft_root}/{task}/fold{fold}'
                        config = {'variant': variant, 'arm': variant[0], 'pt_seed': pt_seed,
                                  'ft_root': ft_root, 'ft_seed': ft_root + fold, 'task': task, 'fold': fold,
                                  'dropout': int(variant[-1]) / 10}
                        updates = FT_EPOCHS * math.ceil(len(fold_data['train']) / FT_BATCH)
                        downstream['ft'].append({'id': f'ft/{key}', 'stage': 'ft', **config,
                                                 'parent_id': f'pt/{variant[0]}/pt{pt_seed}',
                                                 'expected': {'epochs': FT_EPOCHS, 'attempted_updates': updates,
                                                              'completed_updates': updates,
                                                              'train_rows': FT_EPOCHS * len(fold_data['train']),
                                                              'validation_rows': FT_EPOCHS * len(fold_data['validation'])}})
                        downstream['test'].append({'id': f'test/{key}', 'stage': 'test', **config,
                                                   'parent_id': f'ft/{key}',
                                                   'expected': {'test_rows': len(fold_data['test'])}})
    return {'pt': pt_inventory, **downstream}


def registration(cohort, inputs):
    units = matrix(cohort)
    budgets = {stage: {'units': len(units[stage]),
                       **{name: sum(unit['expected'].get(name, 0) for unit in units[stage])
                          for name in COUNTERS}} for stage in STAGES}
    return {'plan': PLAN, 'primary': PRIMARY, 'historical_base': HISTORICAL_BASE,
            'comparison_pairs': [list(pair) for pair in PAIRS], 'physical_gpu': GPU, 'gpu_uuid': GPU_UUID,
            'concurrent_workers': 1, 'validation_controls_dispatch': False, 'input_sha256': inputs,
            'budget': budgets, 'units': units}


def load_cache(path, *, verify):
    manifest = path / 'manifest.json'
    fields = read_json(manifest)
    if fields.get('status') != 'COMPLETE' or any(fields.get(k) != v for k, v in CACHE_PROTOCOL.items()):
        raise ValueError('complete production PH target manifest required before GPU dispatch')
    if verify:
        from src.dataset.ph_stability_cache import TargetCache

        TargetCache(path, verify=True)
    return {'path': str(path), **CACHE_PROTOCOL, 'manifest_sha256': sha256(manifest)}


@contextmanager
def lock(path, *, blocking=False):
    with path.open('a', encoding='utf-8') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        yield handle.fileno()


def require_tmux():
    if not os.environ.get('TMUX'):
        raise RuntimeError('production execution requires a dedicated window in tmux Uni-Poly')
    session = subprocess.check_output(['tmux', 'display-message', '-p', '#S'], text=True, timeout=10).strip()
    if session != 'Uni-Poly':
        raise RuntimeError('production execution requires tmux session Uni-Poly')


def environment():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=GPU_UUID, WORLD_SIZE='1', CUDA_DEVICE_ORDER='PCI_BUS_ID',
               CUBLAS_WORKSPACE_CONFIG=':4096:8', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', NUMEXPR_MAX_THREADS='1',
               PYTHONHASHSEED=HISTORICAL_HASH_SEED, PYTHONDONTWRITEBYTECODE='1', UNI_OPT_DATA_PARALLEL='0',
               UNI_OPT_MODEL_PARALLEL='0', UNI_OPT_PHYSICAL_GPU='2')
    env.pop(SEED_POLICY_ENV, None)
    return env


def resource_sample(out, logs):
    card = subprocess.check_output(
        ['nvidia-smi', '-i', str(GPU), '--query-gpu=uuid,memory.total,memory.used,memory.free,utilization.gpu',
         '--format=csv,noheader,nounits'], text=True, timeout=10).strip().split(',')
    uuid = card[0].strip()
    if uuid != GPU_UUID:
        raise RuntimeError(f'physical GPU {GPU} UUID mismatch: {uuid}')
    meminfo = Path('/proc/meminfo').read_text(encoding='utf-8').splitlines()
    mem = int(next(line for line in meminfo if line.startswith('MemAvailable:')).split()[1]) * 1024
    pressure = Path('/proc/pressure/io').read_text(encoding='utf-8').splitlines()
    full10 = float(next(line for line in pressure if line.startswith('full ')).split()[1].split('=')[1])
    total, used, free, utilization = map(int, card[1:])
    return {'time': time.time(), 'physical_gpu': GPU, 'uuid': uuid, 'gpu_total': total * 2**20,
            'gpu_used': used * 2**20, 'gpu_free': free * 2**20, 'gpu_utilization_pct': utilization,
            'host_available': mem, 'cpu_load_1m': os.getloadavg()[0], 'cpu_count': len(os.sched_getaffinity(0)),
            'io_full_avg10': full10, 'disk_free': min(shutil.disk_usage(out).free, shutil.disk_usage(logs).free)}


def admissible(sample, stage):
    return (sample['gpu_free'] >= (24 if stage == 'pt' else 12) * GIB and sample['host_available'] >= 32 * GIB
            and sample['cpu_load_1m'] <= .8 * sample['cpu_count'] and sample['io_full_avg10'] < 10
            and sample['disk_free'] >= 32 * GIB)


def disk_bytes():
    report = subprocess.check_output(['du', '-s', '-B1', '--', ROOT / 'logs', ROOT / 'results'],
                                     text=True, timeout=60)
    return sum(int(line.split()[0]) for line in report.splitlines())


def consume(attempt):
    if attempt.get('launch_state') == 'NOT_STARTED':
        return {'status': 'NOT_STARTED', **dict.fromkeys(COUNTERS, 0)}
    path = Path(attempt['output']) / 'consumption.json'
    if not path.is_file():
        return None
    data = read_json(path)
    if any(field in data and (type(data[field]) is not int or data[field] < 0) for field in COUNTERS):
        raise ValueError(f'invalid consumption counters in {path}')
    return data


def accounting(jobs):
    totals = {stage: {'attempts': 0, 'started': 0, 'complete': 0, 'failed': 0, 'unknown_consumption': [],
                      'worker_seconds_observed': 0.0, **dict.fromkeys(COUNTERS, 0)} for stage in STAGES}
    for attempt in jobs['attempts']:
        stage = attempt['stage']
        total = totals[stage]
        total['attempts'] += 1
        if attempt.get('launch_state') != 'NOT_STARTED':
            total['started'] += 1
            total['worker_seconds_observed'] += max(0.0, attempt.get('end', time.time()) - attempt['start'])
        total['failed'] += attempt.get('exit') not in (None, 0)
        counters = attempt.get('consumption')
        if counters is None:
            counters = consume(attempt)
        if counters is None:
            total['unknown_consumption'].append(attempt['id'])
        else:
            for field in COUNTERS:
                total[field] += counters.get(field, 0)
    for item in jobs['accepted'].values():
        totals[item['stage']]['complete'] += 1
    return totals


def zero_consumption(attempt):
    if attempt.get('launch_state') == 'NOT_STARTED':
        return True
    state = attempt.get('consumption')
    if state is None or not {'attempted_updates', 'prepared_presentations', 'test_rows'} <= state.keys():
        return False
    return all(state.get(field, 0) == 0 for field in COUNTERS)


def validate_consumption(stage, state, expected):
    if state is None or state.get('status') != 'COMPLETE':
        raise ValueError('successful worker exit lacks a complete consumption record')
    for name, value in expected.items():
        if state.get(name) != value:
            raise ValueError(f'{stage} {name} differs from registration: {state.get(name)!r} != {value}')
    for name in set(COUNTERS) - expected.keys():
        if state.get(name, 0) != 0:
            raise ValueError(f'{stage} unregistered {name} consumption: {state[name]}')


def source_snapshot(out):
    paths = sorted((*ROOT.glob('scripts/**/*.py'), *ROOT.glob('src/**/*.py')))
    files = {str(path.relative_to(ROOT)): sha256(path) for path in paths}
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True, timeout=10).strip()
    spec = {'git_head': commit, 'files': files}
    key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    folder = out / 'source_snapshot' / key
    if not folder.exists():
        folder.mkdir(parents=True)
        for path in paths:
            dest = folder / path.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
        write_json(folder / 'source.json', spec)
    if any(sha256(folder / name) != digest for name, digest in files.items()):
        raise RuntimeError('campaign source snapshot differs')
    return key


def freeze_inventory(out, registered, jobs):
    units = {}
    for unit in registered['units']['ft']:
        item = jobs['accepted'].get(unit['id'])
        if item is None:
            raise ValueError('all registered FT BEST checkpoints are required before freezing')
        if sha256(Path(item['artifact'])) != item['sha256']:
            raise ValueError(f'BEST checkpoint differs from the accepted artifact: {unit["id"]}')
        units[unit['id']] = item
    path = out / 'frozen.json'
    if path.exists():
        current = read_json(path)
        if current['plan'] != PLAN or current['units'] != units:
            raise ValueError('existing global checkpoint freeze differs from the accepted inventory')
        return current
    now = time.time()
    if any(item['end'] > now for item in units.values()):
        raise RuntimeError('unexpected clock before the last completed FT')
    info = {'plan': PLAN, 'time': now, 'units': units}
    write_json(path, info)
    return info


def formal_summary(out, registered, jobs, cohort, *, analyze_scores=None):
    expected = registered['units']['test']
    complete = sum(unit['id'] in jobs['accepted'] for unit in expected)
    if complete != len(expected):
        return {'plan': PLAN, 'formal_status': '未完成/不可比较', 'expected_test_units': len(expected),
                'complete_test_units': complete, 'performance_pass': None, 'target_met': None,
                'confirmation': None, 'stability': None, 'independent_review': 'PENDING'}
    frozen = read_json(out / 'frozen.json')
    frozen_ids = {unit['id'] for unit in registered['units']['ft']}
    if frozen['plan'] != PLAN or frozen_ids != set(frozen['units']):
        raise ValueError('global freeze does not cover the registered FT inventory')
    predictions = {}
    by_id = {row['id']: row for row in jobs['attempts'] if row.get('exit') == 0}
    for unit in expected:
        item = jobs['accepted'][unit['id']]
        parent = frozen['units'][unit['parent_id']]
        attempt = by_id[unit['id']]
        request = read_json(Path(attempt['job_path']))
        if (parent != jobs['accepted'][unit['parent_id']] or parent['end'] > frozen['time'] or
                item['start'] <= frozen['time'] or request['parent'] != parent['artifact'] or
                request['parent_sha256'] != parent['sha256'] or
                any(request[key] != unit[key] for key in ('stage', 'arm', 'variant', 'pt_seed', 'ft_root',
                                                         'ft_seed', 'task', 'fold', 'dropout')) or
                item['exit'] != 0 or sha256(Path(item['artifact'])) != item['sha256']):
            raise ValueError(f'{unit["id"]}: formal provenance mismatch')
        prediction = prediction_scores(Path(item['artifact']), cohort[unit['task']], unit['fold'])
        predictions[unit['variant'], unit['pt_seed'], unit['ft_root'], unit['task'], unit['fold']] = prediction
    result = (analyze_scores or analyze)(predictions, ROOT)
    return {'plan': PLAN, 'freeze_time': frozen['time'], 'completed_test_units': complete,
            'budget': accounting(jobs), **result}


def render_report(results):
    rows = [f'# {PLAN}', '', '七任务 paper5_outer 的正式 TEST 覆盖全部登记的 PT／FT 组合。'
            '逐折 R² 在原单位重算，任务等权汇总。根 seed 加折编号得到 FT 实际 seed。', '',
            '|臂|六组合均值|PT42|PT142|PT242|跨 PT SD|最低 PT 均值|',
            '|---|---:|---:|---:|---:|---:|---:|']
    for arm, item in results['formal'].items():
        pt = '|'.join(f'{value:.3f}' for value in item['pt_mean_across_ft'].values())
        rows.append(f"|{arm}|{item['mean']:.3f}|{pt}|{item['sample_std_across_pt']:.3f}|{item['minimum_pt_mean']:.3f}|")
    rows.extend(['', '|匹配比较|平均 Δmacro R²|正向 PT／FT 组合|正向 PT 均值|', '|---|---:|---:|---:|'])
    for pair, item in results['matched'].items():
        rows.append(f"|{pair}|{item['mean']:+.3f}|{item['positive_cells']}/6|{item['positive_pt_means']}/3|")
    interaction = results['dropout_interaction']
    rows.append(f"|{interaction['contrast']}|{interaction['mean']:+.3f}|"
                f"{interaction['positive_cells']}/6|{interaction['positive_pt_means']}/3|")
    rows.extend(['', '|任务|E03 R²|论文最佳均值 ± SD|论文模型|项目 − 论文|', '|---|---:|---:|---|---:|'])
    for task in TASKS:
        item = results['paper_comparison']['tasks'][task]
        rows.append(f"|{TASK_LABELS[task]}|{item['project_mean']:.3f}|{item['paper_mean']:.3f} ± {item['paper_std']:.3f}|"
                    f"{item['paper_model']}|{item['project_minus_paper']:+.3f}|")
    reference = results['historical_reference']
    rows.extend(['', '论文列采用逐任务最佳配置的数值包络。项目列先取每组五折均值，再对六组合等权汇总。'
                 '数据、split 与 seed 统计口径存在差异。', '',
                 f"E03 相对历史 BASE 的差值为 {reference['primary_minus_reference']:+.3f}，"
                 f"performance_pass={results['performance_pass']}，target_met={results['target_met']}。", '',
                 *(f"{pair} 的稳定性判定为 {value['passes']}。" for pair, value in results['stability'].items()),
                 '', '独立审查待完成。完整精度、确认组合和逐折配对可查 [正式结果](results.json)。', ''])
    return '\n'.join(rows)


def execute_with_receipt(job_path, receipt, running):
    """Write a signed subprocess return code even if the controller restarts."""
    if receipt.exists() or running.exists():
        raise FileExistsError('worker ownership or exit receipt already exists')
    worker = None
    interrupted = None

    def stop(sig, _frame):
        nonlocal interrupted
        interrupted = sig
        if worker is not None and worker.poll() is None:
            worker.send_signal(sig)

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        worker = subprocess.Popen([sys.executable, '-m', WORKER, '--job-json', str(job_path)], cwd=ROOT)
    except OSError as exc:
        write_json(receipt, {'launch_state': 'NOT_STARTED', 'launch_error': repr(exc), 'exit': None,
                             'end': time.time()})
        return 125
    write_json(running, {'pid': worker.pid, 'started': time.time()})
    if interrupted is not None and worker.poll() is None:
        worker.send_signal(interrupted)
    exit_code = worker.wait()
    write_json(receipt, {'launch_state': 'EXITED', 'exit': exit_code, 'end': time.time()})
    return 128 - exit_code if exit_code < 0 else exit_code


class Campaign:
    registration_file = 'registration.json'
    extra_sources = frozenset()
    revision = 'r1'

    def __init__(self, out, logs, cache, cache_exit, registered, cohort, inherited_locks, retry_zero):
        self.out = out
        self.logs = logs
        self.cache = cache
        self.cache_exit = cache_exit
        self.cache_ready = None
        cache_config = {'path': str(cache), **CACHE_PROTOCOL, 'exit_receipt': str(cache_exit) if cache_exit else None}
        self.registered = registered
        self.cohort = cohort
        self.inherited_locks = inherited_locks
        self.retry_zero = retry_zero
        self.interrupted = None
        self.last_report = 0.0
        self.last_resources = None
        self.last_disk_bytes = None
        self.active = None
        self.source = source_snapshot(out)
        self.source_files = read_json(out / 'source_snapshot' / self.source / 'source.json')['files']
        self.active_sources = (ENTRY_SOURCES | self.extra_sources) & self.source_files.keys()
        config_path = out / self.registration_file
        if config_path.exists():
            current = read_json(config_path)
            self.started = current.pop('started')
            if current != dict(registered, target_cache=cache_config, log_dir=str(logs)):
                raise ValueError('campaign resume differs from the registered matrix, source or cache')
        else:
            if any((out / name).exists() for name in ('jobs.json', 'frozen.json', 'results.json', 'pt', 'ft', 'test')):
                raise ValueError('existing run evidence has no matching campaign registration')
            self.started = time.time()
            write_json(config_path, dict(registered, target_cache=cache_config, log_dir=str(logs), started=self.started))
        ledger = out / 'jobs.json'
        self.jobs = read_json(ledger) if ledger.exists() else {
            'plan': PLAN, 'attempts': [], 'accepted': {}, 'runtime_source_sets': {},
        }
        if self.jobs['plan'] != PLAN:
            raise ValueError('job ledger belongs to a different campaign')
        self.units = {u['id']: u for stage in STAGES for u in registered['units'][stage]}
        self.by_id = {}
        for attempt in self.jobs['attempts']:
            key = attempt['id']
            if key not in self.units or attempt['stage'] != self.units[key]['stage']:
                raise ValueError(f'unregistered serial job: {key}')
            prior = self.by_id.setdefault(key, [])
            if attempt['attempt'] != len(prior) + 1 or any(row['stage'] != attempt['stage'] for row in prior):
                raise ValueError(f'invalid attempt sequence: {key}')
            prior.append(attempt)
        if not self.jobs['accepted'].keys() <= self.by_id.keys():
            raise ValueError('accepted inventory references an absent attempt')
        source_groups = {(item['source_snapshot'], item['runtime_source_set']) for item in self.jobs['accepted'].values()}
        for snapshot, dependency_set in source_groups:
            old_source = read_json(out / 'source_snapshot' / snapshot / 'source.json')['files']
            for path in self.jobs['runtime_source_sets'][dependency_set]:
                if self.source_files.get(path) != old_source.get(path):
                    raise ValueError(f'accepted worker dependency changed on resume: {path}')
                self.active_sources.add(path)
        self.frozen = None

    def persist(self):
        write_json(self.out / 'jobs.json', self.jobs)
        write_json(self.out / 'budget.json', accounting(self.jobs))

    def status(self, state, stage, *, reason=None, report=False):
        now = time.time()
        data = {'plan': PLAN, 'started': self.started, 'time': now, 'status': state, 'phase': stage,
                'resource_sample': self.last_resources, 'reason': reason, 'physical_gpu': GPU, 'gpu_uuid': GPU_UUID,
                'source_snapshot': self.source, 'matrix_revision': self.revision, 'disk_bytes_logs_results': self.last_disk_bytes,
                'disk_threshold': DISK_LIMIT, 'target_cache': str(self.cache), 'target_cache_binding': self.cache_ready,
                'complete': dict(Counter(item['stage'] for item in self.jobs['accepted'].values())),
                'formal_status': 'COMPLETE' if state == 'COMPLETE' else '未完成/不可比较',
                'independent_review': 'PENDING'}
        if self.active is not None:
            attempt = self.active
            worker = Path(attempt['running'])
            data['running'] = dict(id=attempt['id'], attempt=attempt['attempt'], wrapper_pid=attempt.get('pid'),
                                   worker=read_json(worker) if worker.exists() else None,
                                   start=attempt['start'], log=attempt['log'], consumption=consume(attempt))
        write_json(self.out / 'status.json', data)
        if report:
            self.last_report = now
            data['budget'] = accounting(self.jobs)
            if self.last_disk_bytes is not None and self.last_disk_bytes > DISK_LIMIT:
                data['disk_review'] = {
                    'protected': ['in-flight files', 'all registered PT parents and BESTs before formal TEST',
                                  'formal predictions, job receipts and prior campaign evidence'],
                    'removed': [], 'reason': 'complete frozen-inventory and retention dependencies pending',
                }
            with (self.out / 'monitor.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(data, ensure_ascii=False, allow_nan=False) + '\n')
            print(f'{state} phase={stage} complete={data["complete"]} disk_bytes={self.last_disk_bytes}', flush=True)

    def inspect_resources(self, stage):
        self.last_resources = resource_sample(self.out, self.logs)
        report = time.time() - self.last_report >= REPORT_SECONDS
        if report:
            self.last_disk_bytes = disk_bytes()
            self.status('GPU_RUNNING' if self.active is not None else 'CHECKING_RESOURCES', stage, report=True)

    def await_cache(self):
        binding = self.out / 'cache_ready.json'
        while self.interrupted is None:
            if (self.cache / 'manifest.json').is_file():
                observed = load_cache(self.cache, verify=True)
                if binding.exists():
                    if read_json(binding)['cache'] != observed:
                        raise ValueError('production target cache binding changed')
                else:
                    write_json(binding, {'cache': observed, 'verified': time.time()})
                self.cache_ready = observed
                return True
            if binding.exists():
                raise ValueError('previously bound production target cache is missing')
            if self.cache_exit is not None and self.cache_exit.is_file():
                exit_code = int(self.cache_exit.read_text(encoding='utf-8').strip())
                raise RuntimeError(f'target cache builder exit={exit_code} without a ready manifest')
            report = time.time() - self.last_report >= REPORT_SECONDS
            if report:
                self.last_disk_bytes = disk_bytes()
            self.status('WAIT_PH_CACHE', 'pt', report=report)
            time.sleep(POLL_SECONDS)
        return False

    def await_admission(self, stage):
        while self.interrupted is None:
            self.inspect_resources(stage)
            if admissible(self.last_resources, stage):
                return True
            self.status('WAIT_RESOURCES', stage)
            time.sleep(POLL_SECONDS)
        return False

    def finish_attempt(self, attempt):
        path = Path(attempt['receipt'])
        if not path.is_file():
            raise RuntimeError(f'{attempt["id"]}: real worker exit unresolved; previous output retained')
        receipt = read_json(path)
        exit_state, exit_code = receipt.get('launch_state'), receipt.get('exit')
        valid_exit = ((exit_state == 'EXITED' and type(exit_code) is int) or
                      (exit_state == 'NOT_STARTED' and exit_code is None))
        if receipt['end'] < attempt['start'] or not valid_exit:
            raise ValueError(f'{attempt["id"]}: invalid real worker exit receipt')
        for key in receipt.keys() & attempt.keys():
            if attempt[key] != receipt[key]:
                raise ValueError(f'{attempt["id"]}: worker receipt changed')
        attempt.update(receipt)
        state = consume(attempt)
        attempt['consumption'] = {k: v for k, v in state.items() if k != 'runtime_source_paths'} if state else None
        self.active = None
        try:
            if receipt['exit'] != 0:
                return False
            unit = self.units[attempt['id']]
            stage = unit['stage']
            validate_consumption(stage, state, unit['expected'])
            if (state.get('plan'), state.get('stage'), state.get('arm'), state.get('physical_gpu'), state.get('gpu_uuid')) != (
                    PLAN, stage, unit['arm'], GPU, GPU_UUID):
                raise ValueError(f'{unit["id"]}: worker consumption identity differs from registration')
            dependencies = state.get('runtime_source_paths')
            if type(dependencies) is not list or any(not isinstance(path, str) for path in dependencies):
                raise ValueError(f'{unit["id"]}: worker runtime source inventory is missing')
            self.verify_sources(dependencies)
            self.active_sources.update(dependencies)
            dependency_set = hashlib.sha256(json.dumps(dependencies).encode()).hexdigest()
            self.jobs['runtime_source_sets'][dependency_set] = dependencies
            artifact = Path(attempt['output']) / ARTIFACT[stage]
            if not artifact.is_file() or not artifact.stat().st_size or artifact.resolve() != artifact:
                raise ValueError(f'{unit["id"]}: missing, empty or redirected worker artifact')
            if stage == 'test':
                prediction_scores(artifact, self.cohort[unit['task']], unit['fold'])
            accepted = {'stage': stage, 'start': attempt['start'], 'end': receipt['end'], 'exit': 0,
                        'attempt': attempt['attempt'], 'artifact': str(artifact), 'sha256': sha256(artifact),
                        'runtime_source_set': dependency_set, 'source_snapshot': attempt['source_snapshot']}
            if stage == 'pt':
                order = state.get('sample_order_sha256', '')
                seed = unit['pt_seed']
                if len(order) != 64 or len(bytes.fromhex(order)) != 32:
                    raise ValueError(f'{unit["id"]}: no valid PT sample-order SHA-256')
                if any(previous['sample_order_sha256'] != order for previous in self.jobs['accepted'].values()
                       if previous['stage'] == 'pt' and previous['pt_seed'] == seed):
                    raise ValueError(f'{unit["id"]}: same PT seed has a different realized sample order')
                accepted.update(pt_seed=seed, sample_order_sha256=order)
            self.jobs['accepted'][unit['id']] = accepted
            return True
        finally:
            self.persist()

    def reconcile(self):
        for key, attempts in self.by_id.items():
            latest = attempts[-1]
            accepted = self.jobs['accepted'].get(key)
            if accepted is not None:
                if (latest.get('exit'), latest['attempt'], latest.get('end')) != (0, accepted['attempt'], accepted['end']):
                    raise ValueError(f'{key}: accepted unit differs from latest job record')
                continue
            if 'end' not in latest or latest.get('exit') == 0:
                self.finish_attempt(latest)

    def verify_sources(self, names):
        for name in names:
            if name not in self.source_files or sha256(ROOT / name) != self.source_files[name]:
                raise RuntimeError(f'campaign code changed after controller start: {name}')

    def launch(self, unit):
        stage = unit['stage']
        prior = self.by_id.setdefault(unit['id'], [])
        if prior and (len(prior) != 1 or self.retry_zero != unit['id'] or not zero_consumption(prior[0])):
            raise RuntimeError(f'{unit["id"]}: retained prior failure requires a verified zero-consumption retry')
        if self.cache_ready is not None and load_cache(self.cache, verify=False) != self.cache_ready:
            raise ValueError('PH target cache manifest changed during campaign')
        self.verify_sources(self.active_sources)
        if stage == 'test':
            parent = self.frozen['units'][unit['parent_id']]
        elif stage == 'ft':
            parent = self.jobs['accepted'][unit['parent_id']]
        else:
            parent = None
        if parent is not None and sha256(Path(parent['artifact'])) != parent['sha256']:
            raise ValueError(f'{unit["id"]}: parent checkpoint differs from accepted SHA-256')
        number = len(prior) + 1
        folder = self.out / unit['id'] / f'attempt-{number:02d}'
        log_folder = self.logs / unit['id'] / f'attempt-{number:02d}'
        if folder.resolve() != folder or log_folder.resolve() != log_folder:
            raise ValueError('redirected attempt output or log directory')
        folder.mkdir(parents=True)
        log_folder.mkdir(parents=True)
        path = folder / 'job.json'
        receipt = log_folder / 'worker.exit.json'
        running = log_folder / 'worker.running.json'
        output = folder / 'output'
        cpu_headroom = self.last_resources['cpu_count'] - math.ceil(self.last_resources['cpu_load_1m']) - 2
        workers = min(4, max(0, cpu_headroom)) if stage == 'pt' else 0
        job = {key: unit[key] for key in unit.keys() - {'parent_id', 'expected'}}
        job.update(output=str(output), parent=parent['artifact'] if parent else None,
                   parent_sha256=parent['sha256'] if parent else None, cache_dir=str(self.cache),
                   cache_manifest_sha256=self.cache_ready['manifest_sha256'] if self.cache_ready else None,
                   workers=workers, prefetch_factor=1 if workers else None)
        write_json(path, job)
        worker_command = [sys.executable, '-m', WORKER, '--job-json', str(path)]
        command = [sys.executable, '-m', 'scripts.ph_stability', '_worker_receipt', str(path), str(receipt), str(running)]
        attempt = {'id': unit['id'], 'stage': stage, 'attempt': number, 'output': str(output),
                   'job_path': str(path), 'log': str(log_folder / 'worker.log'), 'cwd': str(ROOT),
                   'worker_command': worker_command, 'wrapper_command': command, 'running': str(running),
                   'receipt': str(receipt), 'start': time.time(), 'gpu_uuid': GPU_UUID, 'physical_gpu': GPU,
                   'source_snapshot': self.source, 'workers': workers, 'prefetch_factor': job['prefetch_factor'],
                   'resources_before_launch': self.last_resources}
        prior.append(attempt)
        self.jobs['attempts'].append(attempt)
        self.persist()
        try:
            with Path(attempt['log']).open('x', encoding='utf-8') as log:
                child = subprocess.Popen(command, cwd=ROOT, env=environment(), stdout=log, stderr=subprocess.STDOUT,
                                         start_new_session=True, pass_fds=self.inherited_locks)
        except OSError as exc:
            write_json(receipt, {'launch_state': 'NOT_STARTED', 'launch_error': repr(exc), 'exit': None,
                                 'end': time.time()})
            self.finish_attempt(attempt)
            return False
        attempt['pid'] = child.pid
        self.active = attempt
        try:
            stop_sent = False
            while child.poll() is None:
                if self.interrupted is not None and not stop_sent:
                    child.send_signal(self.interrupted)
                    stop_sent = True
                self.inspect_resources(stage)
                self.status('DRAINING' if stop_sent else 'GPU_RUNNING', stage)
                try:
                    child.wait(timeout=POLL_SECONDS)
                except subprocess.TimeoutExpired:
                    pass
        except Exception:
            # Resume reconciles the durable receipt after the lock-holding wrapper exits.
            self.status('WORKER_OWNED_BY_WRAPPER', stage, reason='controller monitoring interrupted', report=True)
            raise
        return self.finish_attempt(attempt)

    def summarize(self):
        return formal_summary(self.out, self.registered, self.jobs, self.cohort)

    def report_text(self, results):
        return render_report(results)

    def run(self):
        def request_stop(sig, _frame):
            self.interrupted = sig

        previous = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
        stage = 'preflight'
        try:
            self.reconcile()
            if self.retry_zero is not None:
                prior = self.by_id.get(self.retry_zero, [])
                if len(prior) != 1 or self.retry_zero in self.jobs['accepted'] or not zero_consumption(prior[0]):
                    raise ValueError('--retry-zero requires one explicitly named, closed zero-consumption attempt')
            for stage in STAGES:
                if stage == 'test':
                    self.frozen = freeze_inventory(self.out, self.registered, self.jobs)
                for unit in self.registered['units'][stage]:
                    if unit['id'] in self.jobs['accepted']:
                        continue
                    needs_cache = stage != 'pt' or unit['arm'] in ('C', 'D', 'E')
                    if ((needs_cache and self.cache_ready is None and not self.await_cache()) or
                            not self.await_admission(stage)):
                        self.status('STOPPED', stage, reason=f'controller signal {self.interrupted}', report=True)
                        return 128 + self.interrupted
                    if not self.launch(unit):
                        latest = self.by_id[unit['id']][-1]
                        self.status('STOPPED_WORKER_FAILURE', stage,
                                    reason=f'{unit["id"]} real exit={latest.get("exit")}', report=True)
                        return 128 + self.interrupted if self.interrupted is not None else 1
            stage = 'formal_audit'
            results = self.summarize()
            result_path = self.out / 'results.json'
            if result_path.exists():
                if read_json(result_path) != results:
                    raise ValueError('formal summary differs from the existing closeout record')
            else:
                write_json(result_path, results)
            report = self.out / 'report.md'
            text = self.report_text(results)
            if report.exists():
                if report.read_text(encoding='utf-8') != text:
                    raise ValueError('formal report differs from the existing closeout record')
            else:
                with report.open('x', encoding='utf-8') as handle:
                    handle.write(text)
            self.status('COMPLETE', stage, report=True)
            return 0
        except Exception as exc:
            self.status('STOPPED', stage, reason=repr(exc), report=True)
            raise
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


def run_campaign(out, logs, cache, cache_exit, registered, cohort, retry_zero):
    require_tmux()
    if PLAN not in (ROOT / 'CURRENT_PLAN.md').read_text(encoding='utf-8').replace(' / ', '/'):
        raise ValueError('campaign entry missing from CURRENT_PLAN.md')
    data = ROOT / 'data'
    if out == logs or any(path == data or data in path.parents for path in (out, logs, cache)):
        raise ValueError('separate isolated artifact and log roots outside data/ are required')
    out.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    with lock(out / 'writer.lock') as writer, lock(GPU_LOCK, blocking=True) as device:
        if (out / 'registration.r2.json').exists():
            raise ValueError('superseded matrix: use scripts.ph_stability_reduced run')
        return Campaign(out, logs, cache, cache_exit, registered, cohort, (writer, device), retry_zero).run()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == '_worker_receipt':
        if len(argv) != 4:
            raise ValueError('invalid worker receipt invocation')
        return execute_with_receipt(*map(Path, argv[1:]))
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    plan = sub.add_parser('plan', help='audit local inputs and print the CPU-only registration')
    plan.add_argument('--full', action='store_true', help='include every registered unit')
    summary = sub.add_parser('summary', help='recompute formal metrics from immutable predictions on CPU')
    summary.add_argument('--out', type=Path, required=True)
    run = sub.add_parser('run', help='execute the registered campaign in tmux Uni-Poly')
    run.add_argument('--out', type=Path, required=True)
    run.add_argument('--log-dir', type=Path)
    run.add_argument('--cache-dir', type=Path, required=True)
    run.add_argument('--cache-exit', type=Path, help='builder real exit status receipt, one signed integer')
    run.add_argument('--retry-zero', metavar='UNIT_ID', help='replay one named worker failure with proven zero consumption')
    args = parser.parse_args(argv)
    cohort, fingerprints = load_cohort(ROOT)
    registered = registration(cohort, fingerprints)
    if args.command == 'plan':
        if not args.full:
            registered.pop('units')
        print(json.dumps(registered, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    out = args.out.resolve()
    if args.command == 'summary':
        if (out / 'registration.r2.json').exists():
            from scripts.ph_stability_reduced import summary
            print(json.dumps(summary(out, cohort, fingerprints), ensure_ascii=False, indent=2, allow_nan=False))
            return 0
        if (out / 'registration.json').exists():
            saved = read_json(out / 'registration.json')
            if any(saved.get(key) != value for key, value in registered.items()):
                raise ValueError('stored formal registration differs from the current matrix or source')
        jobs = read_json(out / 'jobs.json') if (out / 'jobs.json').exists() else {'accepted': {}, 'attempts': []}
        print(json.dumps(formal_summary(out, registered, jobs, cohort), ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    if args.log_dir:
        logs = args.log_dir.resolve()
    elif out.is_relative_to(ROOT / 'results'):
        logs = ROOT / 'logs' / out.relative_to(ROOT / 'results')
    else:
        logs = out.with_name(f'{out.name}-logs')
    cache_exit = args.cache_exit.resolve() if args.cache_exit else None
    return run_campaign(out, logs, args.cache_dir.resolve(), cache_exit, registered, cohort, args.retry_zero)


if __name__ == '__main__':
    raise SystemExit(main())
