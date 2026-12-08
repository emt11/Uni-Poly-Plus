"""Reuse the two completed training cohorts and audit the predeclared TEST matrix."""
import time
from pathlib import Path


def reuse_training(root, config, out, read, write):
    previous = root/config['previous']
    registry = read(previous/'registry/canonical.json')
    budget = read(previous/'budget.json')
    expected = {f'{arm}/{t}/{f}' for arm in config['arms'] for t in config['tasks'] for f in config['folds']}
    if (set(registry['units']) != expected or budget['test_starts'] != 0
            or not read(previous/'closeout_static.json')['all_jobs_exited']):
        raise ValueError('previous matrix or ledger identity mismatch')
    for key, unit in registry['units'].items():
        arm,t,f = key.split('/')
        cfg = unit['config']
        artifact = Path(unit['best'])
        if ((cfg['run'],cfg['task'],cfg['fold']) != (arm,t,int(f)) or unit['job']['exit'] != 0
                or not artifact.is_relative_to(previous/'finetune'/arm/t/f'fold{f}')
                or not artifact.is_file()):
            raise ValueError('checkpoint identity mismatch '+key)
    write(out/'registry/canonical.json',registry)
    write(out/'protocol.json',dict(candidate=config['fixed_candidate'],control='C0_GPU0',
        repeat='MID50_REPRO',registered_unix=time.time(),previous=str(previous),
        reused_units=len(expected),previous_test_starts=0,validation_gate=False))


def audit_predictions(config, out, read, write):
    import numpy as np
    from src.training.ua2d_p10k_nofp_align import metrics
    from src.training.ua3m_paperfuse import summary

    frozen = read(out/'selection/final_frozen.json')
    formal = read(out/'registry/formal.json')
    results = read(out/'results.json')
    jobs = read(out/'jobs.json')
    tasks,folds = config['tasks'],config['folds']
    runs = ('C0_GPU0','MID50','MID50_REPRO')
    expected = {f'{arm}/{t}/{f}' for arm in runs for t in tasks for f in folds}
    if set(frozen['units']) != expected or set(formal) != expected:
        raise ValueError('incomplete formal matrix')
    if any(a['ended_unix'] > b['started_unix'] for a,b in zip(jobs,jobs[1:])):
        raise ValueError('overlapping jobs')
    scores = {arm:{t:[] for t in tasks} for arm in runs}
    rows = 0
    for t in tasks:
        for f in folds:
            identity = None
            for arm in runs:
                key = f'{arm}/{t}/{f}'
                unit = frozen['units'][key]
                job = formal[key]['job']
                folder = Path(job['folder'])
                if job['started_unix'] < frozen['frozen_unix'] or job['exit'] != 0:
                    raise ValueError('formal job chronology or exit')
                with np.load(folder/'predictions.npz',allow_pickle=False) as pred:
                    if (pred['indices'].tolist() != unit['test_indices'] or
                            pred['sample_keys'].tolist() != unit['test_keys']):
                        raise ValueError('frozen TEST row/key mismatch '+key)
                    if identity is None:
                        identity = {k:pred[k] for k in ('indices','sample_keys','availability','y_true')}
                    elif any(not np.array_equal(pred[k],v) for k,v in identity.items()):
                        raise ValueError('paired TEST identity mismatch '+key)
                    m = metrics(pred['y_true'],pred['y_pred'])
                    rows += len(pred['indices'])
                recorded = read(folder/'metrics.json')
                if any(recorded[k]!=v for k,v in m.items()):
                    raise ValueError('formal prediction metric mismatch '+key)
                scores[arm][t].append(m['r2'])
    if rows != 17625 or any(summary(scores[arm])!=results['formal'][arm] for arm in runs):
        raise ValueError('formal aggregation mismatch')
    write(out/'formal/audit.json',dict(verified_unix=time.time(),freeze_before_test=True,
        serial_jobs=True,verified_units=len(expected),verified_rows=rows,metrics_recomputed=True))
