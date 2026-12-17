"""Label-free audit of the three input kernels. No model, predictor or GP fitting."""
import os
import time

import numpy as np
import torch

from scripts import order_response as run
from scripts.chainmap_common import CACHE, TASKS, FOLDS, ROOT, iso, read_json, require, write
from scripts.chainmap_kernel import switched
from scripts.order_response_kernel import additions, diagnostics, order_similarity, sorted_vectors


def inputs_for_check(a, train):
    out = {'order': order_similarity(a['O'], train, train)}
    for name in ('response', 'tensor'):
        out[name] = switched(name, {**a, 'has'+name[0]: a['valid']}, train, train)
    return out


@torch.inference_mode()
def main():
    require(os.environ.get('TMUX') and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
            and not torch.cuda.is_initialized() and ROOT == ROOT.cwd(), 'CPU preflight in tmux only')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    started = time.time()
    out = run.OUT.parent/'preflight'
    out.mkdir(exist_ok=False, parents=True)
    dep = run.inventory()
    write(out/'dependencies.json', dep)
    prep = read_json(run.SOURCE/'prepare.json')
    rows = read_json(run.checked(CACHE/'rows.json', prep['rows']))
    splits = read_json(run.checked(run.SOURCE/'inputs.json', prep['inputs']))['splits']
    matrix_sha = read_json(run.SOURCE/'features.json')['manifest']
    matrix = read_json(run.checked(CACHE/'features/manifest.json', matrix_sha))['matrix']
    require(read_json(CACHE/'features/manifest.json')['rows'] == prep['rows'], 'feature binding')
    overlap = run.check_pt_keys(rows)
    folds, counts = {}, {}
    train_steps = {k:70*((len(splits[f'{t}/{f}']['train'])+23)//24)
                   for k,(_,_,t,f) in run.GRID.items() if k in dep['missing']}
    require(sum(70*((len(v['train'])+23)//24) for v in splits.values()) == 56000
            and sum(len(v['validation']) for v in splits.values()) == 4714
            and sum(len(v['test']) for v in splits.values()) == 5875, 'split counts')
    for t in TASKS:
        table = rows[t]
        with np.load(run.checked(CACHE/f'features/{t}.npz', matrix[t]), allow_pickle=False) as data:
            require(data['keys'].tolist() == [r['key'] for r in table]
                    and data['hasC0'].tolist() == [r['available'] for r in table]
                    and all(r['row'] == i and r['task'] == t for i,r in enumerate(table)), 'row drift')
            a = {k: torch.from_numpy(data[k]) for k in ('O','ground','valid','tensor','response')}
        require(a['valid'].dtype == a['ground'].dtype == torch.bool
                and not (a['valid'] & ~a['ground']).any() and all(torch.isfinite(v).all() for v in a.values()),
                'descriptor validity')
        a['sorted'] = sorted_vectors(table, a['O'])
        counts[t] = dict(total=len(table), valid=int(a['valid'].sum()), ground=int(a['ground'].sum()),
                         sequence_changed=int((a['O'] != a['sorted']).any(1).sum()),
                         missing=sum(not r['available'] for r in table))
        for f in FOLDS:
            key = f'{t}/{f}'
            split = splits[key]
            require(sorted(split['train']+split['validation']+split['test']) == list(range(len(table))),
                    'invalid partition')
            train = torch.tensor(split['train'])
            seen = {a['O'][j].numpy().tobytes() for j in split['train']}
            shared = sum(a['O'][j].numpy().tobytes() in seen for j in split['test'])
            extra, stats = additions(a, train, train, inputs_for_check(a, train))
            folds[key] = dict(n=len(train), query_order_matches_train=shared, valid=int(a['valid'][train].sum()), **diagnostics(extra),
                              scales={k:v['scale'] for k,v in stats.items()})
            del extra
        print(iso(), t, counts[t], flush=True)
    changed = {k:sum(f['changes'][k]['changed_rows'] > 0 for f in folds.values())
               for k in next(iter(folds.values()))['changes']}
    require(len(folds) == 35 and sum(v['n'] for v in folds.values()) == 18786
            and sum(v['total'] for v in counts.values()) == 5875
            and sum(v['missing'] for v in counts.values()) == 15, 'coverage')
    write(out/'preflight.json', dict(plan=run.PLAN, pid=os.getpid(), start=started, end=time.time(),
          utc=iso(), folds=folds, counts=counts, distinct=changed, manifest=matrix_sha, rows=prep['rows'],
          inputs=prep['inputs'], overlap=overlap, code=run.sources(), verified=dep['verified'], missing=dep['missing_count'],
          missing_ft_updates=sum(train_steps.values()), gpu_jobs=0, solves=0, formal_test='NOT_STARTED'))
    require(min(changed.values()) > 0, 'indistinguishable intervention')
    print(iso(), changed, 'missing dependencies', dep['missing_count'], flush=True)


if __name__ == '__main__':
    main()
