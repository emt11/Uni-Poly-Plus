"""P5 ordered-response pretraining and matched O/D/L Gaussian-process folds."""

import argparse
import csv
import json
import os
from statistics import fmean, stdev
import time

import numpy as np
import torch

from scripts.chain_common import CACHE, OUT as CHAIN, ROOT, SEEDS, TASKS, read_json, require, sha256, write
from scripts.ph_stability_eval import SPLITS, load_cohort, prediction_scores
from scripts.response_common import OUT as RESPONSE, checked, dump, read_features, read_y
from scripts.response_gp import fit, predict
from scripts.response_readout import features
from src.training.split_protocol import resolve_fold, split_indices


RUN = ROOT / 'results/ua3d_add_response_20261212/r1'
OUT = RUN / 'gp'
FT_SEEDS = (42, 43)
ARMS = ('O', 'D', 'L')
SCHEMA = 'add-response-gp-r1'
SOURCE_FILES = ('add_response_gp.py', 'add_response_gp_prepare.py', 'add_response_gp_pt.py',
                'response_gp.py', 'response_common.py', 'response_readout.py', 'response_axis.py',
                'chain_features.py', 'periodic_readout.py')


def groups(parent_seed, ft_seed):
    same = [(arm, parent_seed) for arm in ARMS]
    if ft_seed == 42:
        same += [('D', seed) for seed in SEEDS if seed != parent_seed]
    return same


def key_for(arm, parent_seed, ft_seed, order_seed, task, fold):
    return f'{arm}/P{parent_seed}/{ft_seed}/O{order_seed}/{task}/{fold}'


def keys():
    return [key_for(arm, parent, ft, order, task, fold)
            for parent in SEEDS for ft in FT_SEEDS for arm, order in groups(parent, ft)
            for task in TASKS for fold in range(5)]


def task_folds(part):
    return [(task, fold) for index, task in enumerate(TASKS) for fold in range(5) if (index + fold) % 4 == part]


def downstream_files():
    return [CACHE / 'rows.json', CACHE / 'metadata.json', CHAIN / 'parents.json',
            *(ROOT / SPLITS / f'{task}.json' for task in TASKS),
            *(folder / f'{task}.npz' for task in TASKS for folder in
              (CHAIN / 'structure', CHAIN / 'geometry', RESPONSE / 'axis', RESPONSE / 'electronic'))]


def register():
    source = read_json(OUT / 'input/manifest.json')
    original = read_json(RESPONSE / 'registration.json')['inputs']
    inputs = {}
    for path in downstream_files():
        name = str(path.relative_to(ROOT))
        digest = sha256(path)
        if name in original:
            require(digest == original[name], f'changed archived RESPONSE input {name}')
        inputs[name] = digest
    rows = read_json(CACHE / 'rows.json')
    old_folds = read_json(CHAIN / 'parents.json')['folds']
    cohorts = {}
    for task in TASKS:
        manifest = read_json(ROOT / SPLITS / f'{task}.json')
        n = len(rows[task])
        for fold, entry in enumerate(manifest['folds']):
            train, _, _ = resolve_fold(manifest, task, fold, cohort_rows=n)
            test = sorted(split_indices(entry, 'test', n))
            require(old_folds[f'{task}/{fold}'] == {'train': train, 'test': test}, 'paper5_outer cohort changed')
            cohorts[f'{task}/{fold}'] = dict(train=train, test=test)
    require(len(cohorts) == 35 and sum(map(len, rows.values())) == 5875, 'GP cohort size')

    parent_frozen = RUN / 'frozen_p5.json'
    parent_digest = sha256(parent_frozen)
    seal = read_json(RUN / 'seal_p5.json')
    require(seal['sha256']==parent_digest and len(seal['units'])==1190, 'P5 frozen parent inventory')
    parent_units = read_json(parent_frozen)['units']
    parents = {}
    for parent_seed in SEEDS:
        for ft_seed in FT_SEEDS:
            for task in TASKS:
                for fold in range(5):
                    key = f'A50/P{parent_seed}/{ft_seed}/{task}/{fold}'
                    entry = parent_units[key]
                    path = RUN / 'fit' / key / 'best.pt'
                    config = entry['config']
                    test = cohorts[f'{task}/{fold}']['test']
                    require(path == ROOT.joinpath(entry['best']) and entry['indices'] == test
                            and entry['keys'] == [rows[task][i]['key'] for i in test]
                            and (config['arm'], config['source'], config['seed'], config['task'], config['fold'])
                            == ('A50', f'P{parent_seed}', ft_seed, task, fold), f'wrong parent BEST {key}')
                    checked(path, entry['sha256'])
                    parents[key] = entry
    endpoints = {}
    for seed in SEEDS:
        folder = OUT / 'pt' / 'O' / str(seed)
        entry = read_json(folder / 'done.json')
        require((entry['arm'], entry['seed'], entry['input'], entry['attempted'], entry['completed'],
                 entry['epochs'], entry['rows']) == ('O', seed, source['sha256'], 3072, 3072, 24, 786432),
                'O PT budget or identity mismatch')
        checked(folder / 'deploy.pt', entry['sha256'])
        endpoints[str(seed)] = entry
    code = {f'scripts/{name}': sha256(ROOT / 'scripts' / name) for name in SOURCE_FILES}
    write(OUT / 'registration.json', dict(schema=SCHEMA, parent_freeze=parent_digest, inputs=inputs, code=code,
          cohorts=cohorts, parents=parents, endpoints=endpoints, jobs=keys(), fit_units=1260, test_units=1260))


def registration(verify_code=False):
    path = OUT / 'registration.json'
    reg = read_json(path)
    require(reg['schema'] == SCHEMA and reg['jobs'] == keys() and len(reg['parents']) == 280,
            'GP registration inventory mismatch')
    if verify_code:
        for name, digest in reg['code'].items():
            checked(ROOT / name, digest)
    return reg, sha256(path)


def frozen_jobs(reg_digest):
    frozen = read_json(OUT / 'frozen.json')
    require(frozen['registration'] == reg_digest and list(frozen['best']) == keys()
            and frozen['time'] < time.time(), 'GP formal freeze incomplete')
    return frozen


@torch.inference_mode()
def a50_prior(cache, key, entry, rows, indices, device):
    from src.dataset.ua3m_paperfuse import collate
    from src.modules.compact_attention import CompactFT
    from src.modules.glt_dual import strict_module_state

    path = checked(RUN / 'fit' / key / 'best.pt', entry['sha256'])
    pack = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    require((pack['schema'], pack['estimator'], pack['config'], pack['scaler'], pack['epoch'])
            == ('add-response-ft-r1', 'BEST', entry['config'], entry['scaler'], entry['epoch']),
            'P5 A50 checkpoint identity')
    with torch.random.fork_rng(devices=[]):
        net = CompactFT('ADD256')
    strict_module_state(net, pack['state_dict'])
    net = net.eval().requires_grad_(False).to(device)
    net.stage = 'joint'
    outputs = []
    for start in range(0, len(indices), 24):
        selected = [rows[i] for i in indices[start:start + 24]]
        samples = [dict(cache.get(row['task'], row['row'], row['key'], row['smiles']), y=torch.zeros(()))
                   for row in selected]
        batch = collate(samples)
        batch.y = None
        require(batch.identity == [row['smiles'] for row in selected]
                and batch.availability[:, 1].tolist() == [row['available'] for row in selected], 'A50 prior input order')
        outputs.append(net.predict(batch.to(device))[0].double())
    values = torch.cat(outputs)
    require(values.shape == (len(indices),) and torch.isfinite(values).all(), 'invalid A50 mean')
    return .5 * values


def check_scaler(scaler, mu, sd):
    require(sd > 0. and np.allclose([scaler['mean'][0], scaler['scale'][0]], [mu, sd], atol=1.e-10, rtol=1.e-10),
            'A50 and GP must share the same training label scale')


@torch.inference_mode()
def downstream(stage, parent_seed, ft_seed, part, device='cuda'):
    from scripts.add_response_gp_pt import load_endpoint
    from src.dataset.ua3d_pcgr_recovery_r1 import InputCache

    reg, digest = registration(verify_code=True)
    checked(RUN / 'frozen_p5.json', reg['parent_freeze'])
    formal = stage == 'test'
    if formal:
        frozen = frozen_jobs(digest)
    else:
        require(not (OUT / 'frozen.json').exists(), 'cannot fit GP after formal freeze')
    by_fold = groups(parent_seed, ft_seed)
    ordered_seeds = dict.fromkeys(seed for _, seed in by_fold)
    nets = {seed: load_endpoint(OUT, seed, reg['endpoints'][str(seed)], device) for seed in ordered_seeds}
    table = read_json(checked(CACHE / 'rows.json', reg['inputs'][str((CACHE / 'rows.json').relative_to(ROOT))]))
    cache = InputCache(CACHE)
    previous_task = None
    role = 'test' if formal else 'train'
    try:
        for task, fold in task_folds(part):
            rows = table[task]
            if task != previous_task:
                cache.memory.clear()
                arrays = read_features(task, rows, reg['inputs'], device)
                previous_task = task
            split = reg['cohorts'][f'{task}/{fold}']
            indices = split[role]
            train = torch.as_tensor(split['train'], device=device)
            query = torch.as_tensor(indices, device=device)
            identities = [rows[i]['key'] for i in split['train']]
            parent_key = f'A50/P{parent_seed}/{ft_seed}/{task}/{fold}'
            entry = reg['parents'][parent_key]
            cached = {}
            for arm, order_seed in by_fold:
                key = key_for(arm, parent_seed, ft_seed, order_seed, task, fold)
                folder = OUT / stage / key
                folder.mkdir(parents=True)
                write(folder / 'attempt.json', dict(key=key, stage=stage, rows=len(indices), pid=os.getpid(), time=time.time()))
                meta = dict(key=key, registration=digest, source=entry['sha256'], train=split['train'],
                            pt=reg['endpoints'][str(order_seed)]['sha256'])
                if formal:
                    path = checked(OUT / 'fit' / key / 'best.pt', frozen['best'][key]['sha256'])
                    state = torch.load(path, map_location='cpu', weights_only=True)
                    require(state['meta'] == meta, 'frozen GP model identity')
                    check_scaler(entry['scaler'], state['mu'], state['sd'])
                else:
                    state = None
                cached[key] = (folder, meta, state)

            prior = a50_prior(cache, parent_key, entry, rows, indices, device)
            latent = {seed: features(net, arrays, 'O', len(rows), train, query if formal else None)
                      for seed, net in nets.items()}
            if not formal:
                truth = read_y(task, fold, indices, rows, role)
                mu, sd = float(truth.mean()), float(truth.std())
                check_scaler(entry['scaler'], mu, sd)
                residual = torch.as_tensor((truth - mu) / sd, device=device) - prior
            estimates = {}
            for arm, order_seed in by_fold:
                key = key_for(arm, parent_seed, ft_seed, order_seed, task, fold)
                folder, meta, state = cached[key]
                if formal:
                    out = state['mu'] + state['sd'] * (prior + predict(state, arm, arrays, latent[order_seed], train, query))
                    require(torch.isfinite(out).all(), f'{key}: nonfinite GP estimate')
                    estimates[key] = out.cpu().tolist()
                else:
                    model = fit(arm, arrays, latent[order_seed], train, identities, residual)
                    path = folder / 'best.pt'
                    torch.save(dict(meta=meta, mu=mu, sd=sd, **model), path)
                    diagnostic = {name: value for name, value in model.items() if name != 'alpha'}
                    write(folder / 'done.json', dict(key=key, end=time.time(), rows=len(indices),
                          sha256=sha256(path), diagnostic=diagnostic))
            if formal:
                truth = read_y(task, fold, indices, rows, role)
                for key, estimate in estimates.items():
                    folder = cached[key][0]
                    path = folder / 'predictions.csv'
                    dump(path, rows, indices, truth, estimate)
                    write(folder / 'done.json', dict(key=key, end=time.time(), rows=len(indices), sha256=sha256(path)))
            print(stage, parent_seed, ft_seed, task, fold, len(indices), flush=True)
    finally:
        cache.close()


def freeze():
    reg, digest = registration(verify_code=True)
    best = {}
    for key in reg['jobs']:
        folder = OUT / 'fit' / key
        receipt = read_json(folder / 'done.json')
        attempt = read_json(folder / 'attempt.json')
        cohort = reg['cohorts']['/'.join(key.split('/')[-2:])]
        require(attempt['stage'] == 'fit' and attempt['key'] == receipt['key'] == key
                and attempt['rows'] == receipt['rows'] == len(cohort['train']) and attempt['time'] <= receipt['end'],
                f'incomplete GP fit {key}')
        path = checked(folder / 'best.pt', receipt['sha256'])
        best[key] = dict(sha256=receipt['sha256'], path=str(path))
    write(OUT / 'frozen.json', dict(registration=digest, time=time.time(), best=best))


def score_file(path, task_cohort, fold):
    with path.open(newline='', encoding='utf-8') as stream:
        order = [int(row['row']) for row in csv.DictReader(stream)]
    require(order == task_cohort['folds'][fold]['test'], 'GP prediction file row order differs')
    return prediction_scores(path, task_cohort, fold)


def audit():
    reg, digest = registration()
    frozen = frozen_jobs(digest)
    cohort, _ = load_cohort(ROOT)
    groups_by_fold = {}
    total = 0
    for key in reg['jobs']:
        folder = OUT / 'test' / key
        receipt = read_json(folder / 'done.json')
        attempt = read_json(folder / 'attempt.json')
        arm, parent_seed, ft_seed, order_seed, task, fold = key.split('/')
        fold = int(fold)
        checked(OUT / 'fit' / key / 'best.pt', frozen['best'][key]['sha256'])
        require(attempt['stage'] == 'test' and attempt['key'] == receipt['key'] == key
                and frozen['time'] < attempt['time'] <= receipt['end'], f'GP formal TEST timing or identity {key}')
        path = checked(folder / 'predictions.csv', receipt['sha256'])
        scores = score_file(path, cohort[task], fold)
        require(receipt['rows'] == attempt['rows'] == scores['rows'], f'GP TEST row count {key}')
        group = '/'.join((arm, parent_seed, ft_seed, order_seed))
        groups_by_fold.setdefault(group, {}).setdefault(task, {})[str(fold)] = scores
        total += scores['rows']
    results = {}
    for group, tasks in groups_by_fold.items():
        require(tuple(tasks) == TASKS and all(len(folds) == 5 for folds in tasks.values()), f'incomplete GP cell {group}')
        task_scores = {}
        for task, folds in tasks.items():
            values = [folds[str(fold)]['r2'] for fold in range(5)]
            task_scores[task] = dict(mean=fmean(values), std=stdev(values), folds=folds)
        results[group] = dict(macro=fmean(info['mean'] for info in task_scores.values()), tasks=task_scores)
    require(len(results) == 36 and total == 211500, 'GP formal total differs from registration')
    return dict(registration=digest, groups=results, rows=total, fit_units=len(keys()), test_units=len(keys()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='stage', required=True)
    actions.add_parser('prepare').add_argument('--workers', type=int, default=8)
    pt = actions.add_parser('pt')
    pt.add_argument('--seed', type=int, choices=SEEDS, required=True)
    pt.add_argument('--gpu', type=int, choices=range(4), required=True)
    for name in ('fit', 'test'):
        stage = actions.add_parser(name)
        stage.add_argument('--parent-seed', type=int, choices=SEEDS, required=True)
        stage.add_argument('--ft-seed', type=int, choices=FT_SEEDS, required=True)
        stage.add_argument('--part', type=int, choices=range(4), required=True)
        stage.add_argument('--gpu', type=int, choices=range(4), required=True)
    for name in ('register', 'freeze', 'audit'):
        actions.add_parser(name)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage == 'prepare':
        from scripts.add_response_gp_prepare import prepare
        from scripts.ph_stability import require_tmux
        require_tmux()
        prepare(OUT, args.workers)
    elif args.stage in ('pt', 'fit', 'test'):
        from scripts.ph_stability import require_tmux
        from scripts.ph_stability_devices import gpu_contract
        require_tmux()
        require(not (ROOT / 'logs/ua3d_add_response_20261212/r1/STOP').exists(), 'controller requested stop')
        seed = args.seed if args.stage == 'pt' else args.parent_seed
        require(args.gpu == SEEDS.index(seed), 'P5 GP GPU differs from registered root placement')
        gpu_contract(args.gpu)
        print(args.stage, seed, args.gpu, os.environ['CUDA_VISIBLE_DEVICES'], flush=True)
        if args.stage == 'pt':
            from scripts.add_response_gp_pt import pretrain
            pretrain(OUT, seed)
        else:
            downstream(args.stage, args.parent_seed, args.ft_seed, args.part)
        torch.cuda.synchronize()
        print('peak_cuda_bytes', torch.cuda.max_memory_allocated(), flush=True)
    elif args.stage == 'register':
        register()
    elif args.stage == 'freeze':
        freeze()
    else:
        print(json.dumps(audit(), ensure_ascii=False, indent=1, allow_nan=False))


if __name__ == '__main__':
    main()
