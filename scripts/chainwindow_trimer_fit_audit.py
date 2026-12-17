"""CPU conformance and independent recomputation from frozen prediction carriers."""

import math
from collections import Counter
from pathlib import Path
import time

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from scripts.chainwindow_trimer_fit_data import TrimerFold, collate_views
from scripts.chainwindow_trimer_fit_registry import (
    ARMS, BASE, CACHE, DELTA, DOWN, FORMAL_SHA, GPU_UUID, MATERIALIZED, OUT, PLAN, ROOT, RUN, SPLITS, TASKS,
    read, roles, sha, write,
)
from scripts.chainwindow_trimer_fit_worker import model_for, verify_registered_inputs
from scripts.ph_stability_eval import paper_comparison
from src.dataset.ua2d_a020_fp_fusion import source_rows
from src.dataset.ua3d_pcgr_recovery_r1 import InputCache
from src.dataset import ua3m_paperfuse as native
from src.training.ua2d_a020_fp_fusion import scaler_validate
from src.training.ua2d_p10k_nofp_align import metrics
from src.training.ua3m_paperfuse import seed_all


def binding(reg):
    formal_path = RUN / 'formal_registration.json'
    if sha(formal_path) != FORMAL_SHA:
        raise ValueError('formal Trimer registration digest differs')
    formal = read(formal_path)
    arms = {'single': 'single', 'up_to_three': 'multi_equal'}
    parent = formal['common_parent']
    if (formal['fixed_repeat_units'] != 3 or not formal['smiles_only'] or
            set(formal['arms']) != set(arms.values()) or parent['sha256'] != reg['parent']['sha256'] or
            str(ROOT / parent['path']) != reg['parent']['path'] or
            formal['resources']['gpu_uuid'] != GPU_UUID or formal['resources']['max_ft_test_processes'] != 4 or
            (formal['resources']['pt'], formal['resources']['ft'], formal['resources']['test']) != (0, 70, 70) or
            len(formal['jobs']) != 70):
        raise ValueError('top-level formal trimer contract differs from worker registration')
    actual = {(arms[unit['arm']], unit['task'], unit['fold'], unit['seed']) for unit in reg['units'].values()}
    if actual != {(unit['arm'], unit['task'], unit['fold'], unit['seed']) for unit in formal['jobs']}:
        raise ValueError('top-level and worker fold matrices differ')
    for task, recorded in formal['data'].items():
        for role, filename in (('raw', ROOT / 'data/raw' / f'smi_{task}.csv'),
                               ('split', SPLITS / f'{task}.json')):
            if recorded[role] != sha(filename):
                raise ValueError('top-level data binding differs')
    return dict(formal_registration_sha256=sha(formal_path), arm_aliases=arms)


def sample(cache, task, row):
    item = cache.mapping[task][row]
    return dict(cache.get(task, row, item['key'], item['smiles']), y=torch.tensor(.25), supplements={})


def preflight():
    torch.set_num_threads(2)
    reg = read(OUT / 'registration.json')
    formal_binding = binding(reg)
    parent = verify_registered_inputs(reg)
    single, multi = [model_for(reg['units'][f'{arm}/eea/fold0'], parent=parent) for arm in ARMS]
    single_state, multi_state = single.state_dict(), multi.state_dict()
    if (single_state.keys() != multi_state.keys() or
            not all(torch.equal(single_state[k], multi_state[k]) for k in single_state)):
        raise ValueError('the two arms do not have exactly identical initialization')
    if (single.ft != multi.ft or multi.ft['p3'] != 0. or multi.ft['phead'] != .5 or
            any(module.p != 0. for module in multi.encoder3d.modules() if isinstance(module, torch.nn.Dropout))):
        raise ValueError('registered BASE dropout modality contract differs')
    scalers = check_folds(reg)
    cache = InputCache(CACHE)
    try:
        missing = sample(cache, 'egb', 553)
        second = sample(cache, 'eea', 0)
    finally:
        cache.close()
    task, row, ds, real = find_supplement(reg)
    try:
        anchor = dict(real, supplements={})
        samples = [anchor, missing, second]
        base_batch = native.collate(samples)
        lone_batch = collate_views(samples)
        true_batch = collate_views([real, missing, second])
        duplicate_batch = collate_views([dict(anchor, supplements={1: anchor['three_d'], 2: anchor['three_d']}),
                                         missing, second])
        with torch.no_grad():
            single.eval()
            multi.eval()
            y, w, z = single.predict(base_batch)
            prediction, weights, latents = multi.predict(lone_batch)
            if not all(torch.equal(a, b) for a, b in zip([y, w, *z], [prediction, weights, *latents], strict=True)):
                raise ValueError('C0-only and no-3D paths must retain exact BASE forward')
            copied_y, copied_w, copied_z = multi.predict(duplicate_batch)
            for a, b in zip([y, w, *z], [copied_y, copied_w, *copied_z], strict=True):
                torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)
            model_inputs = []
            hook = multi.norm3.register_forward_pre_hook(lambda _module, args: model_inputs.append(args[0].clone()))
            try:
                _, _, full = multi.predict(true_batch)
            finally:
                hook.remove()
            data = true_batch.three_d
            anchor_h = single.encode_3d(data)[1]
            references = [anchor_h[0]]
            for slot in real['supplements']:
                references.append(single.encode_3d(getattr(data, f'supplement_{slot}'))[1][0])
            if len(model_inputs) != 1 or not torch.equal(anchor_h[1], model_inputs[0][1]):
                raise ValueError('C0-only row diluted or norm3 called multiple times')
            torch.testing.assert_close(model_inputs[0][0], torch.stack(references).mean(0), rtol=1e-5, atol=1e-6)
            difference = float((full[1][0] - z[1][0]).abs().max())
            if torch.equal(anchor_h[0], references[1]) or difference <= 1e-7:
                raise ValueError('real supplemental geometry gives the same 3D representation as its anchor')
            if not torch.equal(full[0], z[0]) or not torch.equal(full[2], z[2]) or torch.count_nonzero(full[1][1]):
                raise ValueError('changing geometry unexpectedly alters 2D/FP or missing row')
            for model, batch in ((single, native.collate(samples)), (multi, collate_views([real, missing, second]))):
                seed_all(42)
                model.train()
                model(batch)
                rng = torch.get_rng_state().clone()
                if model is single:
                    original_rng = rng
                elif not torch.equal(original_rng, rng):
                    raise ValueError('FT shared dropout stream changed with conformer count')
        receipt = dict(passed=True, time=time.time(), plan=PLAN, **formal_binding,
                       registration_sha256=sha(OUT / 'registration.json'),
                       inputs_sha256=sha(MATERIALIZED / 'manifest.json'),
                       fold_train_scalers=scalers,
                       initial_parameter_tensors=len(single_state),
                       frozen_anchor_equivalence='exact', duplicated_view_equivalence='rtol 2e-5, atol 2e-6',
                       real_view=dict(task=task, row=row, slots=list(real['supplements']),
                                      max_abs_projected_3d_difference=difference),
                       retained_shared_dropout_rng=True, gpu_work=0)
        write(OUT / 'preflight.json', receipt)
        return receipt
    finally:
        ds.close()


def check_folds(reg):
    scalers = {}
    for task in TASKS:
        for fold in range(5):
            parts = roles(task, fold)
            unit = reg['units'][f'single/{task}/fold{fold}']
            dataset = TrimerFold(unit)
            try:
                train = [dataset.indices[i] for i in dataset.train]
                valid = [dataset.indices[i] for i in dataset.validation]
                if train != parts['train_indices'] or valid != parts['validation_indices']:
                    raise ValueError(f'{task}/{fold}: worker FT row order differs from frozen split')
                fitted = StandardScaler().fit(dataset.raw_targets[dataset.train].reshape(-1, 1))
                scaler = dict(mean=fitted.mean_.tolist(), scale=fitted.scale_.tolist(), fit='train',
                              transform='standard')
                scaler_validate(dataset.raw_targets, dataset.train, scaler)
                scalers[f'{task}/fold{fold}'] = scaler
            finally:
                dataset.close()
    return scalers


def find_supplement(reg):
    for task in TASKS:
        unit = reg['units'][f'up_to_three/{task}/fold0']
        ds = TrimerFold(unit)
        for i, row in enumerate(ds.indices):
            if len(ds.metadata[row]['slots']) == 2:
                return task, row, ds, ds[i]
        ds.close()
    raise ValueError('no real row with both supplemental conformers for the prescribed preflight')


def fold_metrics(truth, pred):
    if len(truth) < 2 or np.var(truth) == 0:
        return dict(r2=None, rmse=float(np.sqrt(np.mean((truth-pred)**2))) if len(truth) else None,
                    mae=float(np.mean(np.abs(truth-pred))) if len(truth) else None)
    return metrics(truth, pred)


def fold_summary(folds):
    result = {}
    for field in ('r2', 'rmse', 'mae'):
        values = [fold[field] for fold in folds]
        if any(v is None for v in values):
            result[field] = dict(mean=None, std=None, valid_folds=sum(v is not None for v in values))
        else:
            result[field] = dict(mean=float(np.mean(values)), std=float(np.std(values, ddof=1)), valid_folds=len(values))
    return result


def tally(entries):
    return dict(sorted(Counter(str(int(r['C0']) + len(r['slots'])) for r in entries).items()))


def summarize():
    reg = read(OUT / 'registration.json')
    frozen = read(OUT / 'frozen.json')
    ledger = read(OUT / 'jobs.json')
    inputs = read(MATERIALIZED / 'manifest.json')
    if set(ledger['accepted']['test']) != reg['units'].keys():
        raise ValueError('formal result requires all 70 true-exit accepted predictions')
    result = {}
    for task in TASKS:
        task_result = dict(folds=[], geometry_coverage=tally(inputs['rows'][task]))
        for fold in range(5):
            rows = sorted(roles(task, fold)['test_indices'])
            keys, truth, smiles = source_rows(task, rows, DOWN, SPLITS)
            counts = np.asarray([int(inputs['rows'][task][row]['C0']) + len(inputs['rows'][task][row]['slots'])
                                 for row in rows], dtype=np.int8)
            subset = counts >= 2
            pair = dict(fold=fold, rows=len(rows), coverage_rows=int(subset.sum()), scores={}, shared_subset={})
            for arm in ARMS:
                name = f'{arm}/{task}/fold{fold}'
                job = ledger['accepted']['test'][name]
                path = Path(job['output'])
                if (job['exit'] != 0 or job['started'] <= frozen['time'] or
                        job['artifact_sha256'] != sha(path / 'predictions.npz')):
                    raise ValueError('formal result receipt or prediction file differs')
                receipt = read(path / 'metrics.json')
                with np.load(path / 'predictions.npz', allow_pickle=False) as packet:
                    for field, value in (('row', rows), ('truth', truth), ('smiles', smiles),
                                         ('key', keys), ('available_conformers', counts)):
                        if not np.array_equal(packet[field], value):
                            raise ValueError(f'{name}: formal {field} differs from registered source')
                    pred = packet['pred']
                if pred.shape != truth.shape or not np.isfinite(pred).all():
                    raise ValueError(f'{name}: invalid pred')
                score = metrics(truth, pred)
                if ((receipt['epoch'], receipt['checkpoint_sha'], receipt['rows']) != (
                        frozen['units'][name]['epoch'], frozen['units'][name]['sha256'], len(rows)) or
                        any(not math.isclose(score[k], receipt[k], rel_tol=0, abs_tol=1e-12) for k in score)):
                    raise ValueError(f'{name}: frozen checkpoint metadata or metric does not reproduce')
                pair['scores'][arm] = score
                pair['shared_subset'][arm] = fold_metrics(truth[subset], pred[subset])
            for cohort in ('scores', 'shared_subset'):
                table = pair[cohort]
                table['delta_multi_minus_single'] = {k: table[ARMS[1]][k] - table[ARMS[0]][k]
                                                      if table[ARMS[1]][k] is not None else None
                                                      for k in ('r2', 'rmse', 'mae')}
            task_result['folds'].append(pair)
        for cohort in ('scores', 'shared_subset'):
            task_result[cohort] = {arm: fold_summary([fold[cohort][arm] for fold in task_result['folds']])
                                   for arm in (*ARMS, 'delta_multi_minus_single')}
        result[task] = task_result
    macro = {}
    for cohort in ('scores', 'shared_subset'):
        values = {}
        for arm in (*ARMS, 'delta_multi_minus_single'):
            task_metrics = [result[task][cohort][arm]['r2']['mean'] for task in TASKS]
            values[arm] = float(np.mean(task_metrics)) if all(value is not None for value in task_metrics) else None
        macro[cohort] = values
    threshold_delta = macro['scores'][ARMS[1]] - BASE
    numeric_reference = paper_comparison(ROOT, dict(cells=dict(
        primary=dict(tasks={task: dict(mean=result[task]['scores'][ARMS[1]]['r2']['mean']) for task in TASKS}))))
    output = dict(plan=PLAN, status='COMPLETE', task_metrics=result, macro_r2=macro,
                  candidate_historical_delta_r2=threshold_delta, reference_macro_r2=BASE, threshold_delta_r2=DELTA,
                  performance_pass=threshold_delta >= DELTA, target_met=threshold_delta >= DELTA,
                  rows_conformer_coverage=tally([item for rows in inputs['rows'].values() for item in rows]),
                  structures_conformer_coverage=tally(inputs['structures'].values()),
                  paper_comparison=numeric_reference, evaluation='shared development TEST',
                  independent_review='PENDING')
    write(OUT / 'results.json', output)
    return output
