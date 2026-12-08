"""Collect the audited retrained BASE and final screen for combination registration."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from scripts.opt_base_retrain import LOG as BASE_LOG, OUT as BASE, PLAN, RECIPE, ROOT, TASKS
from scripts.opt_closeout import CAMPAIGN
from scripts.opt_stack_screen import COMPARISONS
from scripts.run_ua3d_base_ptmid_r1 import read, write
from src.training.glt_dual_runtime import require_tmux

SCREEN_ROOT = CAMPAIGN / 'stack_screen'
LOG = ROOT / 'logs/ua3d_optimization_20261124/combinations/r1'
HANDOFF = CAMPAIGN / 'combinations/r1/handoff.json'


def collect(screen_path, base, base_log):
    screen = read(screen_path)
    if (screen['incomparable'] or set(screen['items']) != set(COMPARISONS)
            or not all(r['complete_formal'] for r in screen['items'].values())):
        raise ValueError('combination registration needs complete comparable screening evidence')
    result = read(base/'results.json')
    frozen = read(base/'frozen.json')
    status = read(base/'status.json')
    job = read(base_log/'audit.job.json')
    if ((base_log/'audit.exit').read_text().strip() != '0' or job['name'] != 'audit' or job['exit'] != 0
            or (result['plan'], result['recipe']) != (PLAN, RECIPE)
            or (frozen['plan'], frozen['recipe']) != (PLAN, RECIPE) or status['status'] != 'COMPLETE'):
        raise ValueError('missing successful formal audit of the retrained BASE')
    units = frozen['units']
    scores = result['formal']['r2']['tasks']
    if set(scores) != set(TASKS) or set(units) != {f'{t}/{f}' for t in TASKS for f in range(5)}:
        raise ValueError('incomplete seven-task five-fold BASE inventory')
    for task, record in scores.items():
        if len(record['folds']) != 5 or not all(map(math.isfinite, record['folds'])):
            raise ValueError(f'incomplete BASE scores for {task}')
    macro = result['reference_macro']
    measured = math.fsum(math.fsum(scores[t]['folds'])/5 for t in TASKS)/len(TASKS)
    if (macro != result['formal']['r2']['macro'] or macro != status['reference_macro']
            or not math.isclose(macro, measured, rel_tol=0., abs_tol=2e-15)):
        raise ValueError('inconsistent retrained BASE macro R2')
    endpoint = base/'pretrain/deploy.pt'
    if not endpoint.is_file():
        raise FileNotFoundError(endpoint)
    for key, unit in units.items():
        t, f = key.split('/')
        cfg = unit['config']
        best = base/'fit'/t/f'fold{f}'/'best.pt'
        if (unit['best'] != str(best) or not best.is_file()
                or (cfg['task'], cfg['fold'], cfg['seed'], cfg['pt']) != (t, int(f), 42+int(f), str(endpoint))):
            raise ValueError(f'BASE parent mismatch: {key}')
    return dict(status='READY_FOR_DESIGN', screen=str(screen_path), base_result=str(base/'results.json'),
                base_frozen=str(base/'frozen.json'), base_pt=str(endpoint), reference_macro=macro,
                required_combo_delta=result['required_combo_delta'],
                positive_main_comparisons=screen['positive_main_comparisons'],
                positive_registered_pairs=screen['positive_registered_pairs'],
                shared_development_test=True, independent_review=result['independent_review'])


def publish(design_path=None):
    require_tmux()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('combination handoff runs on CPU')
    completed = read(SCREEN_ROOT/'completed.json')
    screen = Path(completed['deltas'])
    receipt = Path(completed['receipt'])
    if receipt.read_text().strip() != '0':
        raise ValueError('the paired screening report requires review before combination registration')
    handoff = collect(screen, BASE, BASE_LOG)
    if design_path is not None:
        from scripts.opt_combo_matrix import build_matrix
        if not HANDOFF.is_file() or read(HANDOFF) != handoff:
            raise ValueError('design expansion needs the audited BASE handoff')
        draft = build_matrix(read(screen), read(design_path))
        included = {c['evidence']['item'] for c in draft['components'].values()
                    if c['role'] == 'candidate' and c['evidence']['primary']}
        outstanding = [item for item in handoff['positive_main_comparisons'] if item not in included]
        print(json.dumps(dict(status='DRAFT', handoff=str(HANDOFF), design=str(design_path),
                              reference_macro=handoff['reference_macro'], unaddressed_positive_main=outstanding,
                              **draft), indent=2, allow_nan=False))
        return
    if HANDOFF.is_file():
        if read(HANDOFF) != handoff:
            raise ValueError('existing combination handoff differs from the audited sources')
    else:
        write(HANDOFF, handoff)
    print(json.dumps(handoff, ensure_ascii=False), flush=True)


def run_after_base():
    """Keep the handoff's own process exit and evidence separate from the BASE audit."""
    pause = HANDOFF.parent / 'pause.json'
    if pause.is_file():
        print(f'Combination phase paused by user: {pause}', flush=True)
        return 0
    LOG.mkdir(parents=True, exist_ok=True)
    with (LOG/'handoff.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        number = 1
        while (LOG/f'handoff{number}.command.json').exists():
            receipt = LOG/f'handoff{number}.exit'
            if receipt.exists() and receipt.read_text().strip() == '0' and HANDOFF.is_file():
                return 0
            number += 1
        name = f'handoff{number}'
        command = [sys.executable, '-B', '-u', '-m', 'scripts.opt_combo_handoff']
        with (LOG/f'{name}.log').open('x') as stream:
            write(LOG/f'{name}.command.json', dict(command=command, cwd=str(ROOT), start=time.time(), gpu=None))
            code = subprocess.call(command, cwd=ROOT, env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''},
                                   stdout=stream, stderr=subprocess.STDOUT)
        with (LOG/f'{name}.exit').open('x') as receipt:
            receipt.write(str(code)+'\n')
        print(f'Combination handoff exit {code}: {LOG / (name+".log")}', flush=True)
        return code


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--design', type=Path,
                        help='Expand a reviewed design against the audited handoff and print its draft matrix')
    publish(parser.parse_args().design)
