"""Fit and evaluate a predeclared structural kernel with a frozen neural mean."""
import argparse
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import rdkit
import scipy
from scipy.linalg import solve

from scripts.run_ua3d_base_ptmid_r1 import read, write
from src.dataset.ua3d_base_scratch3_r1 import Data
from src.training.ua2d_a020_fp_fusion import scaler_validate, transform
from src.training.ua2d_p10k_nofp_align import metrics
from src.training.ua3m_paperfuse import summary

PLAN = 'UA3D-BASE-COUNTPRIOR-20261121-01'
PARENT = ROOT / 'results/ua3d_base_ptmid_20261119/r2'
PREVIOUS = ROOT / 'results/ua3d_base_fpres_20261120/r1'
CFG = read(ROOT / 'configs/ua3d_base_fpres_r1_gpu0.json')
TASKS = CFG['tasks']
UNITS = [(t, f) for t in TASKS for f in range(5)]
PRIOR, RIDGE = 0.35, 0.03
BASE = CFG['reference_macro']
PAPER = dict(eea=(.934,.013), egb=(.923,.009), egc=(.911,.008), ei=(.839,.018),
             eps=(.787,.033), nc=(.856,.032), xc=(.423,.102))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def dataset(task, fold, formal):
    return Data(task, fold, formal, *(ROOT / CFG[k] for k in
                ('source_downstream', 'source_split', 'readonly_downstream_cache')))


def progress(out, phase, completed, rows):
    write(out / f'{phase}_progress.json', dict(completed=completed, rows=rows, time=time.time()))


def features_impl(rev):
    if rev == 'r1':
        from scripts.base_count_kernel import count_features, count_kernel
        return count_features, count_kernel
    from scripts.base_periodic_kernel import periodic_features, periodic_kernel
    return periodic_features, periodic_kernel


def parent_unit(task, fold, sources):
    main, previous, registry = sources
    key = f'MID50/{task}/{fold}'
    u, p, alias = main['units'][key], previous['units'][f'{task}/{fold}'], registry[key]
    m = read(p['model'])
    require(Path(u['path']).is_file() and u['path'] == p['base'] == m['base'] and
            u['config'] == m['base_config'] and u['scaler'] == m['scaler'] and
            (u['config']['run'], u['config']['task'], u['config']['fold'], u['config']['seed']) ==
            ('MID50', task, fold, 42) and p['readout'] == m['readout'] and
            p['reference'] == alias['job']['folder'] == alias['folder'] and alias['job']['exit'] == 0 and
            p['indices'] == u['test_indices'] and p['keys'] == u['test_keys'], 'parent lineage')
    return u, p


def sources():
    require(read(PREVIOUS/'pane_exit.json')['exit'] == 0 and
            read(PREVIOUS/'results.json')['formal_status'] == 'COMPLETE', 'parent status')
    return (read(PARENT/'selection/final_frozen.json'), read(PREVIOUS/'frozen.json'),
            read(PARENT/'registry/formal.json'))


def train_inputs(task, fold, u, p):
    ds = dataset(task, fold, False)
    try:
        ids = [ds.indices[j] for j in ds.train]
        split = read(ROOT / CFG['source_split'] / f'{task}.json')['folds'][fold]
        require(ids == split['train_indices'] and len(set(ids)) == len(ids) and
                not set(ids).intersection(split['validation_indices'] + split['test_indices']), 'training membership')
        scaler_validate(ds.raw_targets, ds.train, u['scaler'])
        z = transform(ds.raw_targets[ds.train], u['scaler'])
        keys = ds.keys[ds.train]
        smiles = [ds.smiles[j] for j in ds.train]
        with np.load(p['readout'], allow_pickle=False) as saved:
            residual = saved['train_residual']
            require(saved['indices'].tolist() == ids and np.array_equal(saved['keys'], keys) and
                    residual.shape == z.shape and np.isfinite(residual).all(), 'training residual identity')
        return ids, keys, smiles, z - PRIOR * (z - residual)
    finally:
        ds.close()


def fit(out, rev):
    features, kernel = features_impl(rev)
    parents = sources()
    rows = 0
    write(out/'numerical.json', dict(python=platform.python_version(), numpy=np.__version__,
         scipy=scipy.__version__, rdkit=rdkit.__version__, dtype='float64', pt_ft_seed=42,
         local_random_draws=0, device='cpu', workers=0))
    for i, (task, fold) in enumerate(UNITS, 1):
        u, p = parent_unit(task, fold, parents)
        ids, keys, sm, rhs = train_inputs(task, fold, u, p)
        x = features(sm)
        k = kernel(x, x)
        require(k.shape == (len(ids),len(ids)) and np.allclose(np.diag(k),1) and
                np.allclose(k, k.T, rtol=0, atol=1e-13), 'training Gram matrix')
        k.flat[::len(ids)+1] += RIDGE
        coef = solve(k, rhs, assume_a='pos')
        np.testing.assert_allclose(k @ coef, rhs, rtol=1e-9, atol=1e-10)
        folder = out/'fit'/task/f'fold{fold}'
        folder.mkdir(parents=True, exist_ok=False)
        np.savez_compressed(folder/'readout.npz', indices=ids, keys=keys, smiles=sm, coef=coef)
        write(folder/'model.json', dict(plan=PLAN, revision=rev, checkpoint=u['path'], epoch=u['epoch'],
              scaler=u['scaler'], prior=PRIOR, ridge=RIDGE, readout=str(folder/'readout.npz'),
              reference=p['reference'], parent_head=p['readout'], finished_unix=time.time()))
        rows += len(ids)
        progress(out, 'fit', i, rows)
    require(rows == 18786, 'train count')


def freeze(out, rev):
    parents = sources()
    manifest = {}
    for task, fold in UNITS:
        u, p = parent_unit(task, fold, parents)
        path = out/'fit'/task/f'fold{fold}'/'model.json'
        model = read(path)
        require(model['revision'] == rev and model['checkpoint'] == u['path'] and
                model['parent_head'] == p['readout'] and Path(model['readout']).is_file(), 'freeze lineage')
        manifest[f'{task}/{fold}'] = dict(model=str(path), **model, indices=u['test_indices'], keys=u['test_keys'])
    require(not (out/'formal').exists() and not (out/'frozen.json').exists(), 'freeze chronology')
    write(out/'frozen.json', dict(plan=PLAN, revision=rev, frozen_unix=time.time(), units=manifest))


def query_inputs(task, fold, model, unit):
    ds = dataset(task, fold, True)
    try:
        folder = Path(model['reference'])
        ref = read(folder/'metrics.json')
        require(ref['estimator_config'] == unit['config'] and ref['best_epoch'] == model['epoch'] and
                ref['scaler'] == model['scaler'] and ref['status'] == 'COMPLETE', 'formal source estimator')
        true = transform(transform(ds.raw_targets, model['scaler']).astype(np.float32),model['scaler'],True)
        available = np.array([[True,ds.cache.mapping[task][j]['available'],True] for j in ds.indices])
        with np.load(folder/'predictions.npz',allow_pickle=False) as a:
            require(a['indices'].tolist() == ds.indices == model['indices'] and
                    ds.keys.tolist() == model['keys'] and np.array_equal(ds.keys, a['sample_keys']) and
                    np.array_equal(true, a['y_true']) and np.array_equal(available, a['availability']), 'formal row identity')
            return ds.indices, ds.keys, ds.smiles, true, available, a['y_pred']
    finally:
        ds.close()


def evaluation(out, rev, audit):
    features, kernel = features_impl(rev)
    frozen, parents = read(out/'frozen.json'), sources()
    require(frozen['revision'] == rev and len(frozen['units']) == 35, 'formal matrix')
    scores, reference = ({t:[] for t in TASKS} for _ in range(2))
    rows = 0
    for i, (task, fold) in enumerate(UNITS, 1):
        model = frozen['units'][f'{task}/{fold}']
        u, p = parent_unit(task, fold, parents)
        require(model['prior'] == PRIOR and model['ridge'] == RIDGE and model['checkpoint'] == u['path']
                and model['scaler'] == u['scaler'] and model['reference'] == p['reference'], 'frozen predictor')
        ids, keys, smiles, y, avail, m = query_inputs(task, fold, model, u)
        with np.load(model['readout'], allow_pickle=False) as saved:
            train, coef = features(saved['smiles'].tolist()), saved['coef']
            require(not set(ids).intersection(saved['indices']) and np.isfinite(coef).all(), 'query membership')
            if audit:
                tids, tkeys, tsmiles, rhs = train_inputs(task, fold, u, p)
                require(saved['indices'].tolist() == tids and np.array_equal(saved['keys'],tkeys) and
                        saved['smiles'].tolist() == tsmiles, 'saved training dictionary')
                np.testing.assert_allclose(kernel(train,train) @ coef + RIDGE*coef, rhs, rtol=1e-9, atol=1e-10)
        correction = kernel(features(smiles),train) @ coef
        pred = transform(PRIOR*transform(m,model['scaler']) + correction, model['scaler'], True)
        measured = metrics(y, pred)
        folder = out/'formal'/task/f'fold{fold}'
        fields = dict(indices=ids, sample_keys=keys, availability=avail, y_true=y, y_pred=pred,
                      base_prediction=m, correction_standard=correction)
        if audit:
            with np.load(folder/'predictions.npz',allow_pickle=False) as file:
                require(all(np.array_equal(file[k],v) for k,v in fields.items()), 'saved formal predictions')
            require(measured == read(folder/'metrics.json')['metrics'], 'saved metrics')
        else:
            folder.mkdir(parents=True,exist_ok=False)
            np.savez_compressed(folder/'predictions.npz', **fields)
            write(folder/'metrics.json', dict(metrics=measured, finished_unix=time.time()))
        rows += len(y)
        scores[task].append(measured['r2'])
        reference[task].append(metrics(y,m)['r2'])
        if not audit:
            progress(out,'test',i,rows)
    require(rows == 5875, 'test count')
    if audit:
        jobs = read(out/'jobs.json')
        jobs = {j['kind']:j for j in jobs}
        require(all(jobs[k]['exit'] == 0 for k in ('fit','freeze','test')) and
                jobs['fit']['ended_unix'] <= frozen['frozen_unix'] <= jobs['test']['started_unix'] and
                jobs['test']['ended_unix'] <= jobs['audit']['started_unix'], 'audit chronology')
        cand, ctrl = summary(scores), summary(reference)
        require(ctrl == read(PARENT/'results.json')['formal']['MID50'], 'paired macro')
        delta = cand['macro'] - BASE
        result = dict(plan=PLAN, revision=rev, formal_status='COMPLETE', candidate=cand,
                      matched_control=ctrl, matched_delta=cand['macro']-ctrl['macro'], base_reference=BASE,
                      base_delta=delta, target_met=cand['macro'] >= .805, performance_pass=delta >= .010,
                      independent_review='PENDING', shared_development_test=True)
        write(out/'results.json',result)
        lines = [f'# {PLAN} / {rev}', '', f"正式 macro R² {cand['macro']:.3f}，相对匹配 MID50 {result['matched_delta']:+.3f}，相对历史 BASE {delta:+.3f}。",
                 f"target_met={result['target_met']}，performance_pass={result['performance_pass']}。独立复核见本目录 review.json（如已完成）。",
                 '', '|任务|候选 mean ± std|MID50|论文最佳 mean ± std|Δ论文|论文模型|',
                 '|---|---:|---:|---:|---:|---|']
        for t in TASKS:
            v, b, (paper, sd) = cand['tasks'][t], ctrl['tasks'][t]['mean'], PAPER[t]
            lbl = 'Periodic-TDL (+Chem, +RC)' if t in ('egb','egc') else 'Periodic-TDL'
            lines.append(f"|{t}|{v['mean']:.3f} ± {v['std']:.3f}|{b:.3f}|{paper:.3f} ± {sd:.3f}|{v['mean']-paper:+.3f}|{lbl}|")
        lines += ['', '共享开发 TEST，七任务各五折、FT seed 42、样本标准差 ddof=1；35次拟合18,786行，35个 TEST 共5,875行，新增神经网络更新为0。跨 seed 和独立重复训练尚未评估。统计协议和图过滤后样本未证明与论文等价。论文包络取自 SOTA_RESULT.md。完整精度、冻结身份和真实退出见 results.json、frozen.json、jobs.json。']
        (out/'report.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('fit','freeze','test','audit'))
    parser.add_argument('revision', choices=('r1','r2'))
    args = parser.parse_args()
    out = ROOT/'results/ua3d_base_countprior_20261121'/args.revision
    if args.phase in ('fit','freeze'):
        {'fit':fit,'freeze':freeze}[args.phase](out,args.revision)
    else:
        evaluation(out,args.revision,args.phase == 'audit')
