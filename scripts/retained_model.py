"""Inspect, verify or run a retained Uni-Poly model through its original fold implementation."""
from src.training import seed_policy
import argparse
import json
import math
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
ARMS = {'BASE': 'F_PD_N1_F0', '06': 'MATCH', '26': 'ADD256', '28': 'RAWFP'}
TASKS = ('eea', 'egb', 'egc', 'ei', 'eps', 'nc', 'xc')


def read(path):
    return json.loads(path.read_text())


def run_id(text):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', text):
        raise argparse.ArgumentTypeError('use only letters, digits, underscores and hyphens')
    return text


def parser():
    cli = argparse.ArgumentParser(description=__doc__, epilog=(
        "Example: python -m scripts.retained_model 28 inputs eea 0. "
        "BASE refers to the retained F_PD_N1_F0 retrain. "
        "test-frozen always uses the archived frozen BEST. "
        "pretrain, train, fit-fold and test-frozen require an authorized experiment."))
    cli.add_argument('route', choices=ARMS)
    commands = cli.add_subparsers(dest='action', required=True)
    for name, help_text in (
        ('inputs', 'show the complete frozen input inventory for one fold'),
        ('verify', 'CPU-only strict loading and offline scoring of all 35 saved predictions'),
        ('pretrain', 'train one new 10K ADD256 endpoint'),
        ('fit-fold', 'fit one numbered-experiment fold from its original endpoint into a new folder'),
        ('test-frozen', 'evaluate one originally frozen BEST into a new folder'),
        ('train', 'run the standalone BASE PT, FT, freeze and TEST queue in an isolated run'),
    ):
        sub = commands.add_parser(name, help=help_text)
        if name in ('inputs', 'fit-fold', 'test-frozen'):
            sub.add_argument('task', choices=TASKS)
            sub.add_argument('fold', type=int, choices=range(5))
        if name == 'fit-fold':
            sub.add_argument('--pt-run-id', type=run_id, help='26 only: use the completed new ADD256 run with this ID')
        if name in ('pretrain', 'train', 'fit-fold', 'test-frozen'):
            sub.add_argument('--run-id', type=run_id, required=True)
    return cli


def dependencies(cfg, unit, directory, route, task, fold):
    keys = ('pt', 'head', 'source_inputs', 'source_split', 'parent_best', 'cache', 'split')
    paths = {key: cfg[key] for key in keys if key in cfg}
    if route == '06':
        from scripts.opt_protocol import SPLITS
        paths['source_split'] = str(SPLITS)
    if route in ('06', '26'):
        from scripts.path_degree_fold import SOURCE
        paths['training_scaler'] = str(SOURCE/'finetune/R42_A'/task/f'fold{fold}/scaler.json')
    if route == '28':
        from scripts.opt_residual import PARENT
        paths['parent_freeze'] = str(PARENT/'frozen.json')
    return dict(route=route, arm=ARMS[route], task=task, fold=fold, inputs=paths,
                frozen=str(directory/'frozen.json'), best=unit['best'], scaler=unit['scaler'])


def verify(route, entry, directory, frozen):
    import numpy as np
    import torch
    from sklearn.metrics import r2_score
    from src.training.frozen_fold import load_frozen_weights

    torch.set_num_threads(1)
    arm = ARMS[route]
    formal = read(directory/'results.json')['formal']
    expected = formal['r2' if route == 'BASE' else arm]
    jobs = read(directory/'jobs.json')['test'] if route != 'BASE' else {}
    model = None
    rows = missing = parents = 0
    scores = {}
    for task in TASKS:
        folds = []
        for fold in range(5):
            key = f'{task}/{fold}' if route == 'BASE' else f'{arm}/{task}/{fold}'
            unit = frozen[key]
            cfg = unit['config']
            if (cfg['task'], cfg['fold'], cfg.get('arm', cfg.get('recipe'))) != (task, fold, arm):
                raise ValueError(f'wrong frozen identity: {key}')
            live_cfg = (entry.config(task, fold) if route == 'BASE' else
                        entry.config(arm, task, fold, physical_gpu=cfg['physical_gpu']))
            if live_cfg != cfg:
                raise ValueError(f'current recipe differs from frozen configuration: {key}')
            if not np.isfinite(unit['scaler']['mean']).all() or not np.all(np.asarray(unit['scaler']['scale']) > 0):
                raise ValueError(f'invalid scaler: {key}')
            for name, path in dependencies(cfg, unit, directory, route, task, fold)['inputs'].items():
                # Split membership is verified against the frozen row list in each NPZ.
                if name not in ('split', 'source_split') and not Path(path).exists():
                    raise FileNotFoundError(path)
            if route == '28':
                parent = entry.parent_unit(task, fold)
                if cfg['parent_best'] != parent['best'] or unit['scaler'] != parent['scaler']:
                    raise ValueError(f'wrong RAWFP parent: {key}')
                entry.load_backbone(parent)
                parents += 1
            if model is None:
                if route == 'BASE':
                    model = entry.r6.BaseOptFuse(False, ft=cfg['ft'])
                elif route == '28':
                    model = entry.Residual(arm)
                else:
                    model = entry.build_model(arm)
            load_frozen_weights(model, unit, entry.SCHEMA, cfg)
            folder = Path(jobs[key]['folder']) if jobs else directory/'test'/task/f'fold{fold}'
            with np.load(folder/'predictions.npz', allow_pickle=False) as z:
                for field, source in (('sample_keys','keys'), ('smiles','smiles'), ('indices','indices')):
                    if not np.array_equal(z[field], unit[source]):
                        raise ValueError(f'frozen row mismatch: {key} {field}')
                avail = z['availability']
                y, pred = z['y_true'], z['y_pred']
                if (avail.shape != (len(unit['indices']), 3) or not avail[:, [0, 2]].all()
                        or not np.array_equal(avail[:, 1], unit['available'])
                        or y.shape != pred.shape or y.shape != (len(avail),)):
                    raise ValueError(f'prediction schema mismatch: {key}')
                value = float(r2_score(y, pred))
                if not math.isclose(value, expected['tasks'][task]['folds'][fold], abs_tol=1e-12, rel_tol=0):
                    raise ValueError(f'fold score mismatch: {key}')
                folds.append(value)
                rows += len(y)
                missing += int(np.count_nonzero(~avail[:, 1]))
        scores[task] = folds
    macro = float(np.mean([np.mean(folds) for folds in scores.values()]))
    if (rows, missing) != (5875, 15) or not math.isclose(macro, expected['macro'], abs_tol=1e-12, rel_tol=0):
        raise ValueError('incomplete formal inventory or macro mismatch')
    return dict(route=route, arm=arm, checkpoints=35, parent_loads=parents,
                rows=rows, missing_3d=missing, folds=scores, macro=macro)


def main():
    cli = parser()
    args = cli.parse_args()
    if (args.action == 'pretrain' or getattr(args, 'pt_run_id', None)) and args.route != '26':
        cli.error('new numbered PT endpoints are supported for 26 ADD256')
    env = os.environ.copy()
    if args.action in ('train', 'fit-fold', 'pretrain'):
        env.update(PYTHONHASHSEED=str(seed_policy.SEED), CUBLAS_WORKSPACE_CONFIG=':4096:8')
        env[seed_policy.ENV] = seed_policy.ORDINARY
    else:
        env.pop(seed_policy.ENV, None)
        if args.action == 'test-frozen' and args.route != 'BASE':
            env.update(PYTHONHASHSEED=seed_policy.HISTORICAL_HASH_SEED, CUBLAS_WORKSPACE_CONFIG=':4096:8')
    if env != dict(os.environ):
        os.execve(sys.executable, [sys.executable, '-m', 'scripts.retained_model', *sys.argv[1:]], env)
    if args.action == 'train':
        if args.route != 'BASE':
            cli.error('train is the complete BASE queue; use 26 pretrain for ADD256 or fit-fold for a numbered experiment')
        os.environ['UNI_BASE_RUN_ID'] = args.run_id
        os.execv(sys.executable, [sys.executable, '-m', 'scripts.opt_base_retrain_queue', 'standalone'])
    if args.action == 'fit-fold' and args.route == 'BASE':
        cli.error('use BASE train --run-id ID for a fresh registered BASE run')
    os.environ.pop('UNI_BASE_RUN_ID', None)
    if args.route != 'BASE':
        os.environ['UNI_OPT_ITEM'] = args.route
    if args.action == 'pretrain':
        from scripts.opt_pt_fit import run
        from src.training.glt_dual_runtime import require_tmux
        require_tmux()
        run('ADD256', ROOT/'results/retained_folds'/args.run_id/'26/pretrain')
        return
    if args.route == 'BASE':
        from scripts import opt_base_retrain_fold as entry
    elif args.route == '06':
        from scripts import opt_fold as entry
    elif args.route == '26':
        from scripts import opt_finetune as entry
    else:
        from scripts import opt_residual_fold as entry
    directory, arm = entry.OUT, ARMS[args.route]
    if args.action in ('verify', 'inputs'):
        frozen = read(directory/'frozen.json')['units']
        if args.action == 'verify':
            result = verify(args.route, entry, directory, frozen)
        else:
            key = f'{args.task}/{args.fold}'
            unit = frozen[key if args.route == 'BASE' else f'{arm}/{key}']
            result = dependencies(unit['config'], unit, directory, args.route, args.task, args.fold)
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    from src.training.glt_dual_runtime import require_tmux
    require_tmux()
    phase = 'fit' if args.action == 'fit-fold' else 'test'
    folder = ROOT/'results/retained_folds'/args.run_id/args.route/phase/args.task/f'fold{args.fold}'
    if args.route == 'BASE':
        entry.run(phase, args.task, args.fold, test_folder=folder)
    elif args.action == 'fit-fold' and args.pt_run_id:
        source = ROOT/'results/retained_folds'/args.pt_run_id/'26/pretrain'
        entry.run(phase, arm, args.task, args.fold, folder, pt_directory=source)
    else:
        entry.run(phase, arm, args.task, args.fold, folder)


if __name__ == '__main__':
    main()
