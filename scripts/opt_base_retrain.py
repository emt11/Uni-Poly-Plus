"""Fresh F_PD_N1_F0 baseline using the original r6 factories and restored inputs."""
from src.training import seed_policy
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import shutil

import lmdb
import numpy as np
import torch

from scripts.base_retrain_paths import LOG, OUT, RUN_ID
from scripts.opt_prepare_pt import RUN as SHARED_PT
from scripts.path_degree_fold import CACHE, DOWN, ROOT, SPLITS, TASKS
from scripts.run_ua3d_base_ptmid_r1 import read, write
from src.modules import ua3d_base_opt_r6 as r6
from src.modules import ua3m_paperfuse as native
from src.modules import ua2d_p10k_nofp_align as modal_rng
from src.modules.ua2d_galformer_pretrain import PretrainConfig, UA2DGalformerPretrainer
from src.training.glt_dual_runtime import require_tmux
from src.training.ua3m_paperfuse import seed_all


PLAN = 'UA3D-BASE-GLOBAL42' if seed_policy.ordinary() else 'UA3D-BASE-RETRAIN-20261125'
RECIPE = 'F_PD_N1_F0'
TEMPLATES = SHARED_PT/'pt_templates'
PT = r6.pt_config('P_CURRENT_SHARED', native_p=.1, fp_p=0.)
PT_SCHEMA = 'ua3d-base-retrain-pt-r1'


def input_inventory():
    """Read metadata, physical entry counts, and all split indices without targets."""
    pt = read(TEMPLATES/'metadata.json')
    ft = read(CACHE/'metadata.json')
    pt_fields = ('status', 'records', 'physical_keys_verified', 'geometry_missing',
                 'labels_cached', 'new_coordinates')
    if tuple(pt[k] for k in pt_fields) != ('COMPLETE', 910756, 910756, 0, False, 0):
        raise ValueError('PI1M cache identity or coverage')
    ft_fields = ('status', 'decoded_rows', 'geometry_available', 'geometry_missing',
                 'labels_cached', 'new_coordinates', 'fp_bytes_matched_rows', 'source')
    if tuple(ft[k] for k in ft_fields) != ('COMPLETE', 5875, 5860, 15, False, 0, 5875, str(DOWN)):
        raise ValueError('downstream cache identity or coverage')
    for path, expected in ((TEMPLATES/'templates.lmdb', 910756), (CACHE/'graphs.lmdb', 5875)):
        with lmdb.open(str(path), readonly=True, create=False, lock=False, readahead=False) as env:
            if env.stat()['entries'] != expected:
                raise ValueError(f'physical LMDB count differs: {path}')
    keys = np.load(TEMPLATES/'keys.npy', mmap_mode='r', allow_pickle=False)
    source_rows = np.load(TEMPLATES/'source_rows.npy', mmap_mode='r', allow_pickle=False)
    if (keys.shape, keys.dtype, source_rows.shape, source_rows.dtype) != (
            (910756,), np.dtype('V32'), (910756,), np.dtype('int64')):
        raise ValueError('PI1M key and source row mapping')
    records = read(CACHE/'rows.json')
    if set(records) != set(TASKS):
        raise ValueError('downstream task inventory')
    tasks = {}
    for task in TASKS:
        rows = records[task]
        ids = {r['row'] for r in rows}
        if len(ids) != len(rows) or any(r['task'] != task for r in rows):
            raise ValueError(f'{task} row membership')
        split = read(SPLITS/f'{task}.json')
        if split['validation_is_test'] is not False or split['sample_count'] != len(ids):
            raise ValueError(f'{task} split metadata')
        folds = split['folds']
        if [v['fold'] for v in folds] != list(range(5)):
            raise ValueError(f'{task} fold inventory')
        seen = Counter()
        steps = 0
        for f in folds:
            train, val, test = (f[k] for k in ('train_indices', 'validation_indices', 'test_indices'))
            if (set(train) | set(val) | set(test)) != ids or len(train)+len(val)+len(test) != len(ids):
                raise ValueError(f'{task} fold {f["fold"]} partition')
            seen.update(test)
            steps += 70*math.ceil(len(train)/24)
        if seen != Counter({row: 1 for row in ids}):
            raise ValueError(f'{task} test coverage')
        tasks[task] = dict(rows=len(rows), folds=len(folds), ft_updates=steps,
                           missing_3d=sum(not r['available'] for r in rows))
    totals = {k: sum(t[k] for t in tasks.values()) for k in ('rows', 'folds', 'ft_updates', 'missing_3d')}
    if totals != dict(rows=5875, folds=35, ft_updates=56000, missing_3d=15):
        raise ValueError('baseline FT and TEST budgets')
    return dict(plan=PLAN, recipe=RECIPE, pt_templates=str(TEMPLATES), pt_records=len(keys),
                ft_cache=str(CACHE), splits=str(SPLITS), tasks=tasks, totals=totals,
                historical_cache_binary_equivalence_verified=False, test_targets_read=False)


def fresh_pt_model():
    if seed_policy.ordinary():
        return r6.BaseOptFuse(True, pt=PT)
    # The UA2D V1 constructor consumes RNG for two projections before its atom head.
    # Reconstruct it in full, then transfer exactly the six modules used by r6.
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        v1 = UA2DGalformerPretrainer(PretrainConfig(strategy='mask_align'))
        names = (*native.NATIVE, *native.MASK_HEADS)
        state = {k: v for k, v in v1.state_dict().items() if k.startswith(tuple(n+'.' for n in names))}
        state.update(native.modal_modules('TMOL3M').state_dict())
        model = r6.BaseOptFuse(True, pt=PT)
        native.strict_module_state(model, state)
    return model


def head_initial(task, fold):
    if task not in TASKS or fold not in range(5):
        raise ValueError('unknown baseline task/fold')
    seed = 20261025+100*TASKS.index(task)+fold
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        head = native.property_head(.1)
    return dict(plan=PLAN, recipe=RECIPE, task=task, fold=fold, seed=seed, state_dict=head.state_dict())


def component_sizes():
    """Qualify the fresh constructors in memory, comparing with an independent reconstruction."""
    if seed_policy.ordinary():
        seed_all(42)
        first = fresh_pt_model()
        seed_all(42)
        second = fresh_pt_model()
        other = second.state_dict()
        if any(not torch.equal(v, other[k]) for k,v in first.state_dict().items()):
            raise ValueError('ordinary step-zero seed mismatch')
        return dict(seed_policy=seed_policy.ORDINARY, pt_tensor_keys=len(first.state_dict()),
                    pt_parameters=sum(p.numel() for p in first.parameters()), saved_heads=0, optimizer_updates=0)
    from src.modules.ua3d_base_ptstable_r1 import fresh_factory
    model = fresh_pt_model()
    expected, fusion, _ = fresh_factory(42)
    actual = model.state_dict()
    if set(expected) != set(actual) or any(not torch.equal(expected[k], actual[k]) for k in expected):
        raise ValueError('independent step-zero factory mismatch')
    ft = r6.BaseOptFuse(False, ft=r6.DEFAULT_FT)
    gate = ft.fusion.state_dict()
    if set(gate) != set(fusion) or any(not torch.equal(gate[k], fusion[k]) for k in fusion):
        raise ValueError('original gate initialization mismatch')
    for task in TASKS:
        for fold in range(5):
            native.strict_module_state(ft.head, head_initial(task, fold)['state_dict'])
    return dict(pt_tensor_keys=len(actual), pt_parameters=sum(p.numel() for p in model.parameters()),
                ft_parameters=sum(p.numel() for p in ft.parameters()), heads=35, gate_verified=True,
                original_factory_matches_independent_reconstruction=True,
                historical_binary_equivalence_verified=False, optimizer_updates=0)


def require_completed_screen():
    from scripts.opt_closeout import ORDER, folder
    from scripts.opt_queue import completed
    for item in ORDER:
        if item == '01':
            receipt = ROOT/'logs/ua3d_path_degree_20261124/r1/controller2.exit'
            done = (read(folder(item)/'audit.json')['exit'] == 0 and
                    (folder(item)/'results.json').is_file() and receipt.read_text().strip() == '0')
        else:
            done = completed(item)
        if not done:
            raise RuntimeError(f'baseline training follows completed item {item}')


def snapshot_training_modules(folder):
    for module in (native, r6, modal_rng, seed_policy):
        shutil.copy2(Path(module.__file__), folder)


def prepare():
    if not RUN_ID:
        require_completed_screen()
    inventory = input_inventory()
    from scripts.pretrain_ua3d_base_scratch3_r1 import checkpoint
    stage = OUT/'initialization.pending'
    target = OUT/'initialization'
    if target.exists():
        raise FileExistsError(target)
    stage.mkdir(parents=True, exist_ok=False)
    code = stage/'implementation'
    code.mkdir()
    files = ('base_retrain_paths.py', 'opt_base_retrain.py', 'opt_base_retrain_pt.py',
             'opt_base_retrain_fold.py', 'opt_base_retrain_audit.py', 'opt_base_retrain_queue.py',
             'periodic_opt_device.py', 'opt_pt_parallel.py')
    if not RUN_ID:
        files += ('opt_stack_screen.py', 'opt_combo_handoff.py', 'opt_combo_matrix.py')
    for filename in files:
        shutil.copy2(Path(__file__).with_name(filename), code/filename)
    snapshot_training_modules(code)
    seed_all(42)
    model = fresh_pt_model()
    checkpoint(stage/'step0.pt', dict(plan=PLAN, recipe=RECIPE, schema=PT_SCHEMA, config=r6.CONFIG,
                                      step=0, seed=42, pt_config=PT, stream=model.stream_state(),
                                      state_dict=model.state_dict(), rng_cpu=torch.get_rng_state()))
    if not seed_policy.ordinary():
        for task in TASKS:
            for fold in range(5):
                checkpoint(stage/'heads'/task/f'fold{fold}.pt', head_initial(task, fold))
    write(stage/'inputs.json', inventory)
    stage.rename(target)


def check_wiring():
    from scripts import opt_base_retrain_queue as queue
    from scripts.opt_base_retrain_audit import successful_job
    from scripts.opt_base_retrain_fold import config
    from scripts.opt_base_retrain_pt import validate_pt_source
    grid = [(task, fold) for task in TASKS for fold in range(5)]
    jobs = list(queue.units())
    expected = ['prepare', 'pretrain', *[f'fit_{t}_{f}' for t, f in grid], 'freeze',
                *[f'test_{t}_{f}' for t, f in grid], 'audit']
    if ([j[0] for j in jobs] != expected or sum(j[3] for j in jobs) != 71 or
            queue.OUT != OUT or queue.LOG != LOG or not callable(successful_job)):
        raise ValueError('BASE dispatcher phases or destinations')
    sample = dict(memory_kib=32*2**20, load1=0., cpu_count=1, io_full=0.,
                  disk_free=32*2**30, **{f'gpu{card}': dict(free=24*2**30) for card in queue.PHYSICAL_GPUS})
    if not queue.admissible(sample,24*2**30) or any(queue.admissible({**sample, **change},24*2**30)
            for change in (dict(memory_kib=0), dict(load1=1.), dict(io_full=10.),
                           {queue.RESOURCE_KEY: dict(free=0)})):
        raise ValueError('BASE resource thresholds')
    model = fresh_pt_model()
    step0 = dict(plan=PLAN, recipe=RECIPE, schema=PT_SCHEMA, config=r6.CONFIG, pt_config=PT,
                 step=0, seed=42, stream=model.stream_state(), state_dict=model.state_dict())
    validate_pt_source(step0,0)
    for bad in (dict(recipe='MID50'), dict(seed=41), dict(stream={**step0['stream'], 'B':0})):
        try:
            validate_pt_source({**step0, **bad},0)
        except ValueError:
            continue
        raise ValueError('foreign PT source accepted')
    ft = r6.BaseOptFuse(False, ft=r6.DEFAULT_FT)
    r6.ft_state(step0, ft)
    for task, fold in grid:
        cfg = config(task,fold)
        if (json.loads(json.dumps(cfg)) != cfg or cfg['seed'] != (42 if seed_policy.ordinary() else 42+fold) or
                (not seed_policy.ordinary() and cfg['head_seed'] != 20261025+100*TASKS.index(task)+fold)):
            raise ValueError('FT recipe serialization or seeds')
    rates = {}
    for stage, expected_lrs in [('head',[3e-4]), ('joint',[1e-4,1e-3])]:
        optimizer, _ = r6.optimizer_ft(ft,stage)
        rates[stage] = [group['lr'] for group in optimizer.param_groups]
        if rates[stage] != expected_lrs:
            raise ValueError('r6 optimizer learning rates')
    try:
        if not RUN_ID:
            require_completed_screen()
    except RuntimeError as reason:
        pending = str(reason)
    else:
        pending = None
    if torch.cuda.is_initialized():
        raise RuntimeError('CPU protocol check opened CUDA')
    return dict(jobs=len(jobs), prepare=1, pt=1, fit=35, freeze=1, formal_test=35, audit=1,
                pt_physical_gpus=list(queue.verify_command(queue.command_for(jobs[1]), jobs[1])),
                ft_test_physical_gpus=list(queue.phase_devices('fit')),
                ft_test_concurrency=2*len(queue.phase_devices('fit')),
                ft_seeds=[42] if seed_policy.ordinary() else [42,43,44,45,46], learning_rates=rates, rejected_foreign_sources=3,
                screen_barrier=pending, training_updates=0, test_targets_read=False, gpu_used=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('check', 'prepare', 'wiring'))
    args = parser.parse_args()
    require_tmux()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('baseline input checks and preparation require CPU only')
    torch.set_num_threads(1)
    if args.action == 'prepare':
        prepare()
        result = dict(initialization='COMPLETE')
        if not RUN_ID:
            from scripts.opt_stack_screen import run_after_screen
            result['stacking_screen_exit'] = run_after_screen()
        print(json.dumps(result), flush=True)
    elif args.action == 'wiring':
        print(json.dumps(check_wiring(), allow_nan=False))
    else:
        print(json.dumps(dict(inputs=input_inventory(), constructors=component_sizes()), allow_nan=False))


if __name__ == '__main__':
    main()
