"""Execute the preregistered reduced matrix using the original PT workers and ledger."""
import argparse
import json
import os
from pathlib import Path
import shutil
import time

from scripts import ph_stability as base
from scripts import ph_stability_reduced_eval as evaluation

REGISTRY = 'registration.r2.json'
HANDOVER = 'handover.r2.json'


def registration(cohort, inputs):
    full = base.registration(cohort, inputs)
    endpoints = {(variant[0], pt) for variant, cells in evaluation.CELLS.items() for pt, _ in cells}
    units = {'pt': [unit for unit in full['units']['pt'] if (unit['arm'], unit['pt_seed']) in endpoints]}
    for stage in ('ft', 'test'):
        units[stage] = [u for u in full['units'][stage]
                        if (u['pt_seed'], u['ft_root']) in evaluation.CELLS.get(u['variant'], ())]
    budget = {stage: {'units': len(group), **{name: sum(u['expected'].get(name, 0) for u in group)
                                               for name in base.COUNTERS}} for stage, group in units.items()}
    return dict(full, matrix_revision='r2', units=units, budget=budget,
                comparison_pairs=[list(pair) for pair in evaluation.PAIRS])


def validate_prior(out, registered, original, jobs, *, check_artifacts=True):
    if jobs['plan'] != registered['plan'] or original['plan'] != registered['plan']:
        raise ValueError('prior campaign identity mismatch')
    for field in ('physical_gpu', 'gpu_uuid', 'input_sha256', 'historical_base'):
        if original[field] != registered[field]:
            raise ValueError(f'prior campaign differs at {field}')
    units = {u['id']: u for stage in base.STAGES for u in registered['units'][stage]}
    old = {u['id']: u for stage in base.STAGES for u in original['units'][stage]}
    if any(old.get(k) != v for k, v in units.items()):
        raise ValueError('revised scientific units must be a subset of the original matrix')
    if any((out / name).exists() for name in ('frozen.json', 'results.json')):
        raise ValueError('revision requires a pre-TEST handover')
    seen = set()
    active = 0
    for attempt in jobs['attempts']:
        key = attempt['id']
        if key not in units or key in seen or attempt['attempt'] != 1:
            raise ValueError(f'incompatible or repeated historical attempt: {key}')
        seen.add(key)
        u = units[key]
        if (u['stage'], attempt['stage'], attempt['gpu_uuid'], attempt['physical_gpu']) != (
                'pt', 'pt', base.GPU_UUID, base.GPU):
            raise ValueError(f'incompatible prior job or GPU: {key}')
        accept = jobs['accepted'].get(key)
        if accept is None and (attempt.get('exit') is not None or 'end' in attempt):
            raise ValueError(f'prior failed or unaccepted job: {key}')
        if accept is None:
            active += 1
        state = attempt.get('consumption') or base.consume(attempt)
        if state is None:
            raise ValueError(f'prior job without a readable consumption record: {key}')
        if any(state.get(k, 0) < 0 or state.get(k, 0) > u['expected'].get(k, 0) for k in base.COUNTERS):
            raise ValueError(f'prior job exceeds the revised budget: {key}')
        if (state['plan'], state['stage'], state['arm'], state['gpu_uuid'], state['physical_gpu']) != (
                base.PLAN, 'pt', u['arm'], base.GPU_UUID, base.GPU):
            raise ValueError(f'prior consumption identity mismatch: {key}')
        if check_artifacts:
            folder = out / key / 'attempt-01'
            request = base.read_json(Path(attempt['job_path']))
            live_state = base.consume(attempt)
            if accept is not None and (live_state is None or any(
                    live_state.get(k) != v for k, v in state.items())):
                raise ValueError(f'prior worker and ledger differ: {key}')
            receipt_path = Path(attempt['receipt'])
            if receipt_path.exists():
                receipt = base.read_json(receipt_path)
                if receipt.get('exit') != 0 or receipt.get('launch_state') != 'EXITED':
                    raise ValueError(f'failed prior worker receipt: {key}')
            if (Path(attempt['job_path']) != folder / 'job.json' or
                    Path(attempt['output']) != folder / 'output' or
                    any(request.get(name) != u[name] for name in ('id', 'stage', 'arm', 'pt_seed')) or
                    request['output'] != attempt['output'] or request.get('parent') is not None or
                    request.get('parent_sha256') is not None):
                raise ValueError(f'prior PT request does not match the registered unit: {key}')
        if accept is None:
            if state['status'] not in ('RUNNING', 'COMPLETE'):
                raise ValueError(f'incompatible in-flight state: {key}')
            continue
        if (attempt.get('exit'), accept['exit'], accept['pt_seed'], accept['stage']) != (0, 0, u['pt_seed'], 'pt'):
            raise ValueError(f'prior successful endpoint identity mismatch: {key}')
        if any(accept.get(k) != attempt.get(k) for k in ('attempt', 'start', 'end', 'source_snapshot')):
            raise ValueError(f'prior accepted and executed attempts differ: {key}')
        base.validate_consumption('pt', state, u['expected'])
        if check_artifacts:
            path = Path(attempt['output']) / 'deploy.pt'
            receipt = base.read_json(Path(attempt['receipt']))
            if (receipt.get('launch_state') != 'EXITED' or receipt.get('exit') != 0 or
                    receipt.get('end') != attempt['end'] or str(path) != accept['artifact'] or
                    base.sha256(path) != accept['sha256'] or state['sample_order_sha256'] != accept['sample_order_sha256']):
                raise ValueError(f'prior checkpoint or exit receipt mismatch: {key}')
    if active > 1 or not jobs['accepted'].keys() <= seen:
        raise ValueError('inconsistent serial handover inventory')


class ReducedCampaign(base.Campaign):
    registration_file = REGISTRY
    revision = 'r2'
    extra_sources = frozenset({'scripts/ph_stability_reduced.py', 'scripts/ph_stability_reduced_eval.py'})

    def summarize(self):
        return dict(base.formal_summary(self.out, self.registered, self.jobs, self.cohort,
                                        analyze_scores=evaluation.analyze), matrix_revision=self.revision)

    def report_text(self, results):
        return evaluation.render_report(results)


def summary(out, cohort, fingerprints):
    reduced = registration(cohort, fingerprints)
    saved = base.read_json(out / REGISTRY)
    if any(saved.get(key) != val for key, val in reduced.items()):
        raise ValueError('r2 formal registration differs')
    return dict(base.formal_summary(out, reduced, base.read_json(out / 'jobs.json'), cohort,
                                    analyze_scores=evaluation.analyze), matrix_revision='r2')


def register_successor(out, original, reduced, expected_original):
    saved = {k: original[k] for k in ('started', 'target_cache', 'log_dir')}
    if original != dict(expected_original, **saved):
        raise ValueError('original full registration differs from the pinned cohort and workers')
    revised = dict(reduced, **saved)
    path = out / REGISTRY
    if path.exists():
        if base.read_json(path) != revised:
            raise ValueError('conflicting reduced registration')
    else:
        validate_prior(out, reduced, original, base.read_json(out / 'jobs.json'))
        base.write_json(path, revised)
    return revised


def run(out, cohort, fingerprints, retry_zero=None):
    base.require_tmux()
    if not (out / 'registration.json').is_file() or out.is_relative_to((base.ROOT / 'data').resolve()):
        raise ValueError('r2 requires the original campaign output outside data/')
    original = base.read_json(out / 'registration.json')
    original_hash = base.sha256(out / 'registration.json')
    logs = Path(original['log_dir'])
    reduced = registration(cohort, fingerprints)
    with base.lock(out / 'successor.r2.lock'):
        revised = register_successor(out, original, reduced, base.registration(cohort, fingerprints))
        expected_hash = base.sha256(out / REGISTRY)
        source_hashes = {name: base.sha256(base.ROOT / name)
                         for name in sorted(base.ENTRY_SOURCES | ReducedCampaign.extra_sources)}
        handover_path = out / HANDOVER
        previous = base.read_json(handover_path) if handover_path.exists() else {}
        handover = dict(matrix_revision='r2', original_sha256=original_hash, revised_sha256=expected_hash,
                        successor_pid=os.getpid(), requested=previous.get('requested', time.time()),
                        state='WAITING_FOR_ORIGINAL_WRITER', original_start=original['started'],
                        source_sha256=source_hashes)
        if not previous.get('activated'):
            base.write_json(handover_path, handover)
        print('r2 registered; waiting for the current worker and original controller to release their locks', flush=True)
        with base.lock(out / 'writer.lock', blocking=True) as writer, base.lock(base.GPU_LOCK, blocking=True) as gpu:
            if (base.sha256(out / REGISTRY) != expected_hash or base.sha256(out / 'registration.json') != original_hash):
                raise ValueError('changed handover registration')
            if any(base.sha256(base.ROOT / name) != value for name, value in source_hashes.items()):
                raise ValueError('reduced controller or scientific code changed while awaiting writer')
            if not previous.get('activated'):
                jobs = base.read_json(out / 'jobs.json')
                validate_prior(out, reduced, original, jobs)
                if set(jobs['accepted']) != {a['id'] for a in jobs['attempts']}:
                    raise ValueError('handover requires all original PT jobs to finish with true exits')
                status = base.read_json(out / 'status.json')
                if status['status'] != 'STOPPED' or 'campaign code changed after controller start: scripts/ph_stability.py' not in (status['reason'] or ''):
                    raise ValueError(f'unexpected original controller endpoint: {status["status"]}, {status["reason"]}')
                receipt = logs / 'controller.exit'
                for _ in range(50):
                    if receipt.is_file():
                        break
                    time.sleep(.1)
                if int(receipt.read_text().strip()) != 1:
                    raise ValueError('expected original source-revision guard exit 1')
                archive = out / 'r1_at_handover'
                archive.mkdir(exist_ok=True)
                for name in ('jobs.json', 'budget.json', 'status.json', 'monitor.jsonl'):
                    shutil.copyfile(out / name, archive / name)
                base.write_json(handover_path, dict(handover, state='ACTIVE', activated=time.time(),
                                                    inherited=list(jobs['accepted']), original_controller_exit=1,
                                                    original_status=status['status'], reason=status['reason']))
            cache = revised['target_cache']
            cache_exit = Path(cache['exit_receipt']) if cache['exit_receipt'] else None
            campaign = ReducedCampaign(out, logs, Path(cache['path']), cache_exit,
                                       reduced, cohort, (writer, gpu), retry_zero)
            return campaign.run()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('plan', 'run', 'summary'))
    parser.add_argument('--out', type=Path)
    parser.add_argument('--retry-zero', metavar='UNIT_ID')
    args = parser.parse_args()
    cohort, inputs = base.load_cohort(base.ROOT)
    if args.command == 'plan':
        print(json.dumps(registration(cohort, inputs)['budget'], indent=2))
        return 0
    if args.out is None:
        parser.error('--out is required for run and summary')
    out = args.out.resolve()
    if args.command == 'summary':
        print(json.dumps(summary(out, cohort, inputs), ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    return run(out, cohort, inputs, args.retry_zero)


if __name__ == '__main__':
    raise SystemExit(main())
