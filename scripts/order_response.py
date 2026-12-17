"""P1 independent registry, four paired GP fits, atomic freeze and single TEST."""
import argparse
import hashlib
import os
import time
from itertools import product

import numpy as np
import torch

from scripts import chainmap_audit as previous
from scripts import chainmap_gp as parent
from scripts import order_response_kernel as kernel
from scripts.chainmap_common import (ROOT, CACHE, OUT as SOURCE, SEEDS, TUNES, TASKS, FOLDS,
    GPU, digest, iso, read_json, require, sha256, write, append)
from scripts.chainmap_control import sources
from scripts.chainmap_network import checked, save_pack
from scripts.chainmap_stages import unit
from scripts.response_common import read_y
from scripts.response_readout import features

PLAN = 'UA3D-ORDER-RESPONSE-20261216/r1'
NAME = 'ua3d_order_response_20261216/r1'
OUT, LOG = (ROOT / p / NAME for p in ('results', 'logs'))
GRID = {unit(row): row for row in product(SEEDS, TUNES, TASKS, FOLDS)}
ARMS = kernel.ARMS


def contract():
    return dict(plan=PLAN, arms=list(ARMS), primary='TRUE_CROSS', control='TRUE_SEP',
                slots=list(kernel.SLOTS), parent_multiplier=.5, seed_pairs=list(map(list, product(SEEDS, TUNES))),
                folds=840, predictions=141000, pilot=512, iters=40, log_sd=1.6, noise=.08,
                prior=.92 / 16, min_scale=.03, score=.815, floor=.810, gain=.003,
                stability=dict(pt_sd=.003, pt_range=.005, ft_range=.005, task_range=.020))


def inventory():
    """Read-only prerequisite report, including interrupted unsealed directories."""
    files = {}
    for s in SEEDS:
        for kind, name in [('P', 'step10000.pt'), ('O', 'deploy.pt')]:
            files[f'{kind}-{s}'] = SOURCE / 'pretrain' / kind / str(s) / name
    files.update({k: SOURCE / 'parent' / k / 'best.pt' for k in GRID})
    sealed, missing = [], []
    for key, path in files.items():
        marker = path.parent / 'sealed.json'
        if not marker.exists():
            missing.append(key)
            continue
        rec = read_json(marker)
        checked(path, rec['sha256'])
        checked(path.parent / 'consumption.json', rec['work_sha'])
        sealed.append(key)
    return dict(verified=len(sealed), missing_count=len(missing), missing=missing,
                source_closed=(SOURCE/'summary.json').is_file() and (SOURCE/'seal.json').is_file())


def validate_info(uid, info, split, table, endpoints):
    s, ft, task, f = GRID[uid]
    cfg = info['parent']['config']
    require((info['seed'], info['ft'], info['task'], info['fold']) == GRID[uid]
            and all(cfg[k] == v for k, v in previous.parent_config(s, ft, task, f).items())
            and cfg['pt_sha'] == endpoints[f'P-{s}'] and info['O'] == endpoints[f'O-{s}'], 'wrong parent')
    train, test = info['train'], info['test']
    val = split['validation']
    rows = [table[i] for i in test]
    require(train == split['train'] and test == split['test']
            and sorted(train + val + test) == list(range(len(table)))
            and len(set(table[i]['key'] for i in train)) == len(train)
            and info['test_keys'] == [r['key'] for r in rows] and digest(rows) == info['test_identity'],
            'fold membership or TEST identity')
    parent.scale(info)


def check_pt_keys(rows):
    prep = read_json(SOURCE/'prepare.json')
    pt = CACHE/'pt_templates'
    manifest = read_json(checked(pt/'chainmap.json', prep['pt']))
    keys = np.load(checked(pt/'keys.npy', manifest['sha256']['keys.npy']), allow_pickle=False)
    down = {r['key'] for table in rows.values() for r in table}
    require(len(down) == 3654 and all(hashlib.sha256(r['smiles'].encode()).hexdigest() == r['key']
            for table in rows.values() for r in table), 'SMILES binding')
    require(len(keys) > 0 and keys[0].nbytes == 32
            and not any(k.tobytes().hex() in down for k in keys), 'PT key overlap')
    order = read_json(CACHE/'order/manifest.json')
    require(order['pt'] == prep['pt'] and order['rows'] == 32768 and order['overlap'] == 0,
            'order PT source mismatch')
    return dict(pt_keys=len(keys), key_sha=manifest['sha256']['keys.npy'], downstream=len(down),
                exact_overlap=0, periodic_equivalence='unverified')


def register():
    check = inventory()
    require(not check['missing'] and check['source_closed'], 'incomplete parent cohort')
    source, signature = parent.registered()
    seal = read_json(SOURCE/'seal.json')
    frozen = read_json(checked(SOURCE/'frozen.json', seal['sha256']))
    summary = read_json(SOURCE/'summary.json')
    require(seal['registration'] == frozen['registration'] == signature
            and frozen['plan'] == summary['plan'] == previous.PLAN
            and frozen['units'].keys() == source['units'].keys() == GRID.keys()
            and summary['formal_test'] == 'COMPLETE' and summary['formal_folds'] == 1470
            and summary['predictions'] == 246750, 'source not closed')
    jobs = read_json(SOURCE/'jobs.json')
    previous.good(jobs, 'recompute')
    require(read_json(SOURCE/'status.json')['status'] == 'PHASE_COMPLETE'
            and seal['n'] == 1470 and seal['rows'] == 246750
            and previous.endpoints(jobs) == source['endpoints'], 'incomplete source ledger')
    rows, splits = previous.verify_splits()
    overlap = check_pt_keys(rows)
    parent.current_files(source['common'])
    parent.current_files(source['source'])
    for key, info in source['units'].items():
        task, f = info['task'], info['fold']
        validate_info(key, info, splits[f'{task}/{f}'], rows[task], source['endpoints'])
        verified, _ = previous.verify_parent(previous.good(jobs, 'fit-'+key), GRID[key],
            splits[f'{task}/{f}'], source['endpoints'][f"P-{info['seed']}"])
        require(verified == info['parent'], 'parent ledger mismatch')
        entry = frozen['units'][key]
        require(entry['registered'] == digest(info) and entry['sha']['P'] == info['parent']['sha256']
                and entry['order'] == info['O'] and entry['matrix'] == info['matrix'], 'parent seal')
        checked(SOURCE/'parent'/key/'best.pt', info['parent']['sha256'])
    for s in SEEDS:
        checked(SOURCE/'pretrain/O'/str(s)/'deploy.pt', source['endpoints'][f'O-{s}'])
        checked(SOURCE/'pretrain/P'/str(s)/'step10000.pt', source['endpoints'][f'P-{s}'])
    sorted_hash = {}
    for task in TASKS:
        path = CACHE/'features'/f'{task}.npz'
        expected = {v['matrix'] for v in source['units'].values() if v['task'] == task}
        require(expected == {sha256(path)}, 'matrix identity')
        with np.load(path, allow_pickle=False) as a:
            require([r['key'] for r in rows[task]] == a['keys'].tolist()
                    and np.all(~a['valid'] | a['ground']), 'sequence keys or mask')
            control = kernel.sorted_vectors(rows[task], torch.from_numpy(a['O']))
        dest = OUT/f'{task}.npy'
        with dest.open('xb') as h:
            np.save(h, control.numpy(), allow_pickle=False)
        sorted_hash[task] = sha256(dest)
    data = dict(contract=contract(), overlap=overlap, units=source['units'], common=source['common'], source=source['source'],
                parent_registry=signature, parent_seal=seal['sha256'], parent_report=sha256(SOURCE/'summary.json'),
                code=sources(), sorted=sorted_hash, time=time.time(), utc=iso())
    write(OUT/'registration.json', data)
    write(OUT/'registered.json', dict(sha256=sha256(OUT/'registration.json'), time=time.time()))


def registered():
    sha = read_json(OUT/'registered.json')['sha256']
    reg = read_json(checked(OUT/'registration.json', sha))
    require(reg['contract'] == contract() and reg['units'].keys() == GRID.keys(), 'changed registration')
    parent.current_files(reg['code'])
    checked(SOURCE/'registration.json', reg['parent_registry'])
    return reg, sha


def verify_freeze(seal, frozen, reg, sha):
    require(seal['plan'] == frozen['plan'] == PLAN and seal['registration'] == frozen['registration'] == sha
            and seal['folds'] == 840 and seal['rows'] == 141000
            and sum(len(e['test']) for e in frozen['units'].values())*len(ARMS) == seal['rows']
            and reg['time'] < frozen['time'] <= seal['time'] < time.time()
            and frozen['units'].keys() == GRID.keys(), 'incomplete freeze')
    for uid, entry in frozen['units'].items():
        require(entry['input'] == digest(reg['units'][uid]) and set(entry['sha']) == set(ARMS)
                and entry['test'] == reg['units'][uid]['test']
                and all(len(v) == 64 for v in [*entry['sha'].values(), entry['centers']]), 'changed frozen unit')


def frozen_registry(reg, sha):
    seal = read_json(OUT/'seal.json')
    frozen = read_json(checked(OUT/'frozen.json', seal['sha256']))
    verify_freeze(seal, frozen, reg, sha)
    require(job('seal')['end_time'] >= seal['time'], 'seal worker did not exit')
    return frozen, seal


def job(name):
    j = read_json(OUT/'jobs.json')[name]
    require(j['exit'] == 0 and j['time'] < j['end_time'], 'failed or incomplete job')
    return j


def load_state(folder, arm, checksum, identity, n):
    state = parent.read_weights(folder/arm/'best.pt', checksum)
    require(state['identity'] == identity and state['arm'] == arm
            and tuple(state['weights']) == kernel.SLOTS and state['alpha'].shape == (n,)
            and torch.isfinite(state['alpha']).all() and state['status'] in (0, 1)
            and 0 <= state['iterations'] <= 40 and state['noise'] > 0
            and np.isfinite([*state['weights'].values(), state['offset'], state['noise']]).all(),
            'corrupt estimator or wrong fold')
    return state


def claim(mode, uid):
    require(mode in ('solve','test') and uid in GRID, 'invalid work unit')
    if mode == 'test':
        require((OUT/'seal.json').is_file(), 'unsealed TEST')
    folder = OUT/mode/uid
    folder.mkdir(parents=True, exist_ok=False)
    return folder


@torch.inference_mode()
def worker(mode, uid):
    reg, sha = registered()
    info = reg['units'][uid]
    formal = mode == 'test'
    identity = dict(uid=uid, registration=sha, input=digest(info))
    seal = None
    if formal:
        frozen, seal = frozen_registry(reg, sha)
        item = frozen['units'][uid]
        fit = OUT/'solve'/uid
        states = {a: load_state(fit, a, item['sha'][a], identity, len(info['train'])) for a in ARMS}
        centers = parent.read_weights(fit/'centers.pt', item['centers'])
    else:
        require(not (OUT/'frozen.json').exists() and not (OUT/'test').exists(), 'late fitting')
        centers = None
    rows, arrays = parent.bind_inputs(reg, info)
    task, fold = info['task'], info['fold']
    path = checked(OUT/f'{task}.npy', reg['sorted'][task])
    device = arrays['O'].device
    arrays['sorted'] = torch.as_tensor(np.load(path, allow_pickle=False), device=device)
    role = 'test' if formal else 'train'
    idx = info[role]
    train = torch.tensor(info['train'], device=device)
    query = torch.tensor(idx, device=device)
    mu, sd = parent.scale(info)
    network, encoder = parent.parent_model(uid, info), parent.ordering(info)
    folder = claim(mode, uid)
    write(folder/'claim.json', dict(**identity, time=time.time(), pid=os.getpid(), role=role,
          seal=seal['sha256'] if formal else None, indices=idx, uuid=os.environ['CUDA_VISIBLE_DEVICES']))
    prediction = parent.forward(network, rows, idx)
    latent = features(encoder, arrays, 'O', len(rows), train, query if formal else None)
    base, extra, centers = kernel.bank(arrays, latent, train, query, centers)
    receipt = dict(time_started=time.time(), identity=identity, mode=mode, rows=len(idx), arms={},
                   parent=hashlib.sha256(prediction.cpu().numpy().tobytes()).hexdigest())
    if not formal:
        truth = read_y(task, fold, idx, rows, role)
        require(np.allclose([mu, sd], [truth.mean(), truth.std()], rtol=1e-10, atol=1e-10), 'scaler')
        rhs = torch.as_tensor((truth-mu)/sd, device=device) - .5*prediction
        pilot = sorted(range(len(idx)), key=lambda i: rows[idx[i]]['key'])[:512]
        receipt.update(pilot=pilot, diagnostics=kernel.diagnostics(extra),
                       centers=save_pack(folder/'centers.pt', centers))
    estimates = {}
    for arm in ARMS:
        dest = folder/arm
        dest.mkdir()
        append(folder/'calls.jsonl', dict(arm=arm, mode=mode, time=time.time()))
        if formal:
            estimates[arm] = mu + sd*(.5*prediction + kernel.predict(states[arm], base, extra[arm]))
            require(torch.isfinite(estimates[arm]).all(), 'nonfinite prediction')
        else:
            model = kernel.fit(base, extra[arm], torch.tensor(pilot, device=device), rhs)
            model.update(identity=identity, arm=arm)
            checksum = save_pack(dest/'best.pt', model)
            restored = load_state(folder, arm, checksum, identity, len(idx))
            require(torch.equal(restored.pop('alpha'), model.pop('alpha')) and restored == model, 'readback')
            receipt['arms'][arm] = dict(sha=checksum, fit=model)
    if formal:
        truth = read_y(task, fold, idx, rows, role)
        for arm, estimate in estimates.items():
            path = folder/arm/'predictions.csv'
            parent.save_csv(path, arm, info, rows, idx, truth, estimate.cpu().numpy())
            receipt['arms'][arm] = dict(sha=sha256(path), model=item['sha'][arm])
    receipt.update(time=time.time(), peak=torch.cuda.max_memory_allocated(), claim=sha256(folder/'claim.json'))
    write(folder/'complete.json', receipt)


def audit_unit(mode, uid, info, sha, seal=None):
    folder = OUT/mode/uid
    j = job(mode+'-'+uid)
    receipt = read_json(folder/'complete.json')
    c = read_json(checked(folder/'claim.json', receipt['claim']))
    role = 'test' if mode == 'test' else 'train'
    expected = dict(uid=uid, registration=sha, input=digest(info))
    require(receipt['identity'] == expected and all(c[k] == v for k,v in expected.items())
            and c['indices'] == info[role] and c['role'] == role and receipt['mode'] == mode
            and c['pid'] == j['pid'] and c['uuid'] == j['uuid'] == GPU[j['gpu']]
            and c['seal'] == (seal['sha256'] if seal else None)
            and j['time'] <= c['time'] <= receipt['time_started'] <= receipt['time'] <= j['end_time']
            and len(info[role]) == receipt['rows'] and set(receipt['arms']) == set(ARMS),
            'unverified claim or receipt')
    calls = previous.lines(folder/'calls.jsonl')
    require([v['arm'] for v in calls] == list(ARMS) and all(v['mode'] == mode and
            c['time'] <= v['time'] <= receipt['time'] for v in calls), 'duplicate or missing arm')
    if seal:
        require(job('seal')['end_time'] < j['time'], 'premature TEST')
    return receipt


def seal_all():
    reg, sha = registered()
    require(not (OUT/'test').exists(), 'unsealed TEST')
    parent.current_files(reg['common'])
    parent.current_files(reg['source'])
    rows = read_json(CACHE/'rows.json')
    entries = {}
    distinct = {ARMS[i]+'-'+ARMS[j]: 0 for i,j in kernel.PAIRS}
    for uid, info in reg['units'].items():
        require(job('register')['end_time'] < job('solve-'+uid)['time'], 'late registration')
        receipt = audit_unit('solve', uid, info, sha)
        ids = [rows[info['task']][i]['key'] for i in info['train']]
        require(receipt['pilot'] == sorted(range(len(ids)), key=ids.__getitem__)[:512], 'pilot')
        for k in distinct:
            distinct[k] += int(receipt['diagnostics']['changes'][k]['changed_rows'] > 0)
        folder = OUT/'solve'/uid
        checked(folder/'centers.pt', receipt['centers'])
        checked(SOURCE/'parent'/uid/'best.pt', info['parent']['sha256'])
        hashes = {k: v['sha'] for k,v in receipt['arms'].items()}
        for arm, code in hashes.items():
            load_state(folder, arm, code, receipt['identity'], len(ids))
        entries[uid] = dict(input=digest(info), test=info['test'], centers=receipt['centers'], sha=hashes)
    for t in TASKS:
        checked(OUT/f'{t}.npy', reg['sorted'][t])
        checked(CACHE/'features'/f'{t}.npz', reg['units'][f'42-42-{t}-0']['matrix'])
    for seed in SEEDS:
        checked(SOURCE/f'pretrain/O/{seed}/deploy.pt', reg['units'][f'{seed}-42-egc-0']['O'])
    require(min(distinct.values()) > 0, 'indistinguishable intervention')
    frozen = dict(plan=PLAN, registration=sha, units=entries, distinguishable=distinct, time=time.time())
    write(OUT/'frozen.json', frozen)
    seal = dict(plan=PLAN, registration=sha, sha256=sha256(OUT/'frozen.json'), time=time.time(),
                folds=sum(len(e['sha']) for e in entries.values()),
                rows=sum(len(e['test'])*len(ARMS) for e in entries.values()))
    verify_freeze(seal, frozen, reg, sha)
    write(OUT/'seal.json', seal)


def setup_device():
    gpu = int(os.environ['ORDER_GPU'])
    require(gpu in (2, 3) and os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8'
            and not os.environ.get('UNI_POLY_SEED_POLICY'), 'device or numerical policy')
    uuid = GPU[gpu]
    require(os.environ['CUDA_VISIBLE_DEVICES'] == uuid and not torch.cuda.is_initialized(), 'device visibility')
    from pathlib import Path
    base = ROOT/'results/.gpu-slots'/uuid.lower()
    card, slot = [Path(os.readlink('/proc/self/fd/'+fd)) for fd in os.environ['ORDER_FDS'].split(',')]
    require(card == base/'card' and slot.parent == base and slot.name.startswith('downstream-'), 'lease')
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    require(torch.cuda.device_count() == 1 and
            'GPU-'+str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-') == uuid, 'GPU UUID')
    print(iso(), gpu, uuid, slot.name, str(torch.__version__), torch.version.cuda, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('inventory', 'register', 'solve', 'seal', 'test', 'report'))
    parser.add_argument('uid', nargs='?', choices=GRID)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.mode == 'inventory':
        require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU only')
        print(inventory())
    else:
        require(os.environ.get('TMUX') and os.environ.get('ORDER_PLAN') == PLAN
                and int(os.environ['ORDER_CONTROLLER']) == os.getppid()
                and time.time() < float(os.environ['ORDER_STOP']), 'controller required')
        if args.mode in ('solve', 'test'):
            require(args.uid in GRID, 'missing fold')
            setup_device()
            worker(args.mode, args.uid)
        else:
            require(os.environ['CUDA_VISIBLE_DEVICES'] == '' and args.uid is None, 'CPU mode')
            if args.mode == 'report':
                from scripts.order_response_report import recompute
                recompute()
            else:
                {'register': register, 'seal': seal_all}[args.mode]()
