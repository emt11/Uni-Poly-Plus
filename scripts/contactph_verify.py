"""Read-only evidence audit for UA3D-CONTACTPH-20261217/r1."""

import csv
import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from datetime import datetime
from itertools import product
from pathlib import Path
from statistics import fmean, stdev
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
PLAN = 'UA3D-CONTACTPH-20261217/r1'
OUT = ROOT / 'results/ua3d_contactph_20261217/r1'
LOG = ROOT / 'logs/ua3d_contactph_20261217/r1'
CACHE = ROOT / 'Data/ua3d_contactph_20261217/r1'
PARENT = ROOT / 'results/ua3d_chainmap_20261215/r1'
PARENT_CACHE = ROOT / 'Data/ua3d_chainmap_20261215/r1'
SOURCE = ROOT / 'data/processed/mcl_ph_r4_20260930/downstream_direct_01.staging'
SPLITS = ROOT / 'data/splits/mips_paper5_outer'
PARENT_PLAN = 'UA3D-CHAINMAP-20261215/r1'
PARENT_SHA = '6390bb285c205183b3ad4e3559a4f1d0c7b904103c99f4e435f95eb6bcb3e411'
PARENT_SUMMARY_SHA = 'e0326c38225d796ee1b94f7157df1c94a6999c8509a812690267f537e17c9b39'
ADMIT = datetime.fromisoformat('2026-12-18T00:10:00+00:00').timestamp()
STOP = datetime.fromisoformat('2026-12-18T00:35:00+00:00').timestamp()
PT = (42, 142, 242)
FT = (42, 43)
LABELS = dict(zip(('eea', 'egb', 'egc', 'ei', 'eps', 'nc', 'xc'),
                  ('Eea', 'Egb', 'Egc', 'Ei', 'EPS', 'Nc', 'Xc'), strict=True))
FOLDS = range(5)
GRID = {'-'.join(map(str, row)): row for row in product(PT, FT, LABELS, FOLDS)}
ARMS = ('B', 'C', 'S', 'H', 'J', 'L3', 'L5', 'L7', 'AREA', 'NORM', 'SAME', 'CROSS')
PAIRS = ('J-C', 'J-B', 'S-C', 'H-C', 'J-S', 'J-H', 'L3-J', 'L5-J', 'L7-J', 'NORM-AREA',
         'J-NORM', 'SAME-S', 'CROSS-S', 'J-SAME', 'J-CROSS', 'C-B')
GPU = {2: 'GPU-31456dd5-a421-142b-644b-7a80f482dfb9',
       3: 'GPU-665c4372-2ad2-31f1-7b34-8ec763ef6b38'}
BASE = 0.804675462276949
ROWS_PER_ARM = 35250
NUM_FOLDS = 2520
NUM_ROWS = 423000
NUM_MISSING = 1080
CSV_FIELDS = ['arm', 'pt_seed', 'ft_seed', 'task', 'fold', 'row', 'y_true', 'y_pred',
              'sample_key', 'geometry_available', 'normalized_smiles']
KERNEL_SLOTS = {'periodic', 'fp', 'order', 'latent', 'trimer', 'comp', 'backbone', 'density', 'homo', 'lumo',
                'gap', 'frontier', 'charge', 'response', 'tensor', 'contactph'}


def require(condition, context):
    if not condition:
        raise ValueError(context)


def unique_object(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), 'duplicate JSON object key')
    return result


def reject_constant(value):
    raise ValueError(f'nonfinite JSON number {value}')


def decode(text):
    return json.loads(text, object_pairs_hook=unique_object, parse_constant=reject_constant)


def read(path):
    return decode(path.read_text(encoding='utf-8'))


def read_lines(path):
    with path.open(encoding='utf-8') as handle:
        return [decode(line) for line in handle]


def sha256(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def checked(path, expected):
    require(sha256(path) == expected, f'{path}: SHA-256 mismatch')
    return path


def canonical_sha(record):
    payload = json.dumps(record, ensure_ascii=False, allow_nan=False, sort_keys=True,
                         separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def compare(expected, observed, context):
    """Compare full precision values with a tolerance for independent floating-point reductions."""
    if isinstance(expected, dict):
        for key, value in expected.items():
            compare(value, observed[key], f'{context}/{key}')
    elif isinstance(expected, list):
        require(len(expected) == len(observed), f'{context}: list length')
        for index, (value, actual) in enumerate(zip(expected, observed, strict=True)):
            compare(value, actual, f'{context}/{index}')
    elif type(expected) is float:
        require(type(observed) in (float, int) and math.isfinite(observed)
                and math.isclose(expected, observed, rel_tol=2e-12, abs_tol=2e-12),
                f'{context}: recomputed {expected!r}, recorded {observed!r}')
    else:
        require(type(expected) is type(observed) and expected == observed,
                f'{context}: recomputed {expected!r}, recorded {observed!r}')


def audit_source(registration):
    material = {**registration['common'], **registration['source'], **registration['code']}
    for manifest in (registration['common'], registration['source'], registration['code']):
        require(all(material[name] == checksum for name, checksum in manifest.items()),
                'inconsistent input hashes')
    for name, checksum in material.items():
        rel = Path(name)
        require(not rel.is_absolute() and '..' not in rel.parts, f'invalid source path {name}')
        checked(ROOT / rel, checksum)

    old_seal = read(PARENT / 'seal.json')
    require(old_seal['plan'] == PARENT_PLAN and old_seal['sha256'] == registration['parent_seal']
            and old_seal['registration'] == registration['parent_registry'] == PARENT_SHA
            and (old_seal['n'], old_seal['rows']) == (1470, 246750), 'parent global seal')
    old = read(checked(PARENT / 'registration.json', registration['parent_registry']))
    old_frozen = read(checked(PARENT / 'frozen.json', registration['parent_seal']))
    require(old['plan'] == old_frozen['plan'] == PARENT_PLAN
            and old_frozen['registration'] == registration['parent_registry']
            and old['units'].keys() == old_frozen['units'].keys() == GRID.keys(),
            'parent fold grid')
    for seed in PT:
        for family, name in (('P', 'step10000.pt'), ('O', 'deploy.pt')):
            path = PARENT / 'pretrain' / family / str(seed) / name
            seal = read(path.parent / 'sealed.json')
            require(seal['seed'] == seed and seal['sha256'] == old['endpoints'][f'{family}-{seed}'],
                    f'{family}/{seed}: parent endpoint identity')
            checked(path, seal['sha256'])

    metadata_path = SOURCE / 'direct_source.json'
    meta = read(checked(metadata_path, material[str(metadata_path.relative_to(ROOT))]))
    require((SOURCE / '.frozen').is_file() and
            (meta['schema'], meta['kind'], meta['protocol'], meta['conclusion'],
             meta['coordinate_generation_calls']) ==
            ('mcl-ph-direct-source-v1', 'downstream', 'paper5_outer', 'PASS', 0),
            'downstream source freeze')
    row_cache = PARENT_CACHE / 'rows.json'
    require(material[str(row_cache.relative_to(ROOT))] == registration['rows_sha'], 'unregistered row cache')
    parents = read(row_cache)
    require(parents.keys() == LABELS.keys(), 'parent row task inventory')
    cohort, train_indices = {}, {}
    for task, label in LABELS.items():
        paths = (SPLITS / f'{task}.json', SOURCE / f'{task}.jsonl',
                 ROOT / 'data/raw' / f'smi_{task}.csv')
        split_path, source_path, raw_path = paths
        require(all(str(path.relative_to(ROOT)) in material for path in paths),
                f'{task}: unregistered cohort files')
        rows = read_lines(source_path)
        split = read(split_path)
        require((split['protocol'], split['task'], split['validation_is_test'], split['source_csv']) ==
                ('paper5_outer', task, False, str(raw_path.relative_to(ROOT)))
                and len(rows) == len(parents[task]) == split['sample_count'] == meta['task_rows'][task]
                and [entry['fold'] for entry in split['folds']] == list(FOLDS),
                f'{task}: split or row count')
        roles = {}
        for fold, entry in enumerate(split['folds']):
            sets = {name: entry[f'{name}_indices'] for name in ('train', 'validation', 'test')}
            merged = [index for indices in sets.values() for index in indices]
            require(all(type(index) is int for index in merged)
                    and sorted(merged) == list(range(len(rows)))
                    and entry['sets_disjoint'] is True and entry['union_equals_full_cohort'] is True,
                    f'{task}/{fold}: split partition')
            roles[fold] = {index: name for name, indices in sets.items() for index in indices}
            train_indices[task, fold] = sets['train']
        require(Counter(i for role in roles.values() for i, name in role.items() if name == 'test')
                == Counter(range(len(rows))), f'{task}: outer TEST partition')
        with raw_path.open(newline='', encoding='utf-8') as handle:
            reader = csv.DictReader(handle)
            require(reader.fieldnames == ['smiles', label], f'{task}: raw CSV fields')
            for index, (record, row, parent) in enumerate(zip(reader, rows, parents[task], strict=True)):
                key = hashlib.sha256(row['normalized_smiles'].encode('utf-8')).hexdigest()
                mask = row['geometry_status'] == 'PASS'
                require(math.isfinite(float(record[label])) and
                        (row['task'], row['original_row'], row['source_smiles'], row['label'], row['sample_key']) ==
                        (task, index, record['smiles'], float(record[label]), key) and
                        row['fold_membership'] == [{'fold': fold, 'role': roles[fold][index]} for fold in FOLDS]
                        and (parent['task'], parent['row'], parent['key'], parent['smiles'], parent['available']) ==
                        (task, index, key, row['normalized_smiles'], mask), f'{task}/{index}: source identity')
        cohort[task] = (rows, roles)
    require(sum(len(rows) for rows, _ in cohort.values()) == 5875
            and sum(row['geometry_status'] != 'PASS' for rows, _ in cohort.values() for row in rows) == 15,
            'cohort and geometry coverage')

    for uid, (pt, ft, task, fold) in GRID.items():
        rows, roles = cohort[task]
        info = registration['units'][uid]
        previous = old['units'][uid]
        frozen = old_frozen['units'][uid]
        parent = info['parent']
        config = parent['config']
        path = PARENT / 'parent' / uid / 'best.pt'
        marker = read(path.parent / 'sealed.json')
        train = train_indices[task, fold]
        test = sorted(index for index, name in roles[fold].items() if name == 'test')
        require((info['seed'], info['ft'], info['task'], info['fold']) == (pt, ft, task, fold)
                and all(info[key] == previous[key] for key in ('parent', 'train', 'test', 'test_keys',
                                                               'test_identity', 'matrix', 'O'))
                and (config['pt_seed'], config['seed'], config['task'], config['fold']) == (pt, ft, task, fold)
                and config['pt_sha'] == old['endpoints'][f'P-{pt}'] and info['O'] == old['endpoints'][f'O-{pt}']
                and info['train'] == train and info['test'] == test
                and info['test_keys'] == [rows[index]['sample_key'] for index in test]
                and info['test_identity'] == canonical_sha([parents[task][index] for index in test])
                and frozen['registered'] == canonical_sha(previous)
                and frozen['sha']['P'] == parent['sha256'] and frozen['order'] == info['O']
                and frozen['matrix'] == info['matrix'] and frozen['test'] == test
                and all(marker[key] == value for key, value in parent.items()),
                f'{uid}: parent source or row identity')
        checked(path, parent['sha256'])
        scaler = parent['scaler']
        train_y = [rows[index]['label'] for index in train]
        mean = fmean(train_y)
        scale = math.sqrt(fmean((value - mean) ** 2 for value in train_y))
        compare(dict(fit='train', transform='standard', mean=[mean], scale=[scale]), scaler, f'{uid}/scaler')
    for task in LABELS:
        sha = registration['units'][f'42-42-{task}-0']['matrix']
        checked(PARENT_CACHE / 'features' / f'{task}.npz', sha)
    return cohort


def schedule_snapshot():
    """Wait for the controller to record the auditor's own launch."""
    deadline = time.monotonic() + 30
    while True:
        jobs = read(OUT / 'jobs.json')
        text = (OUT / 'events.jsonl').read_text(encoding='utf-8')
        complete_lines = text[:text.rfind('\n') + 1].splitlines()
        events = [decode(line) for line in complete_lines]
        if 'verify' in jobs and any(event['event'] == 'launch' and event['name'] == 'verify' for event in events):
            require(text.endswith('\n'), 'unfinished controller event')
            return jobs, events
        require(time.monotonic() < deadline, 'controller did not record verify launch within 30 seconds')
        time.sleep(.1)


def audit_schedule(jobs, events, start):
    cpu_jobs = {'suite', 'register', 'features', 'assemble', 'seal', 'report'}
    gpu_jobs = {f'{mode}-{uid}' for mode, uid in product(('solve', 'test'), GRID)}
    expected = cpu_jobs | gpu_jobs
    require(jobs.keys() == expected | {'verify'}, 'job inventory or repeated attempt')
    ordered = defaultdict(list)
    active = {}
    peak_cpus = 0
    by_gpu = Counter()
    for event in events:
        name, kind = event['name'], event['event']
        require(name in jobs, f'{name}: unregistered ledger event')
        job = jobs[name]
        compare({key: job[key] for key in ('name', 'mode', 'time', 'gpu', 'uuid', 'slot', 'cmd', 'cpus', 'log', 'cwd')},
                event, f'{name}/{kind}')
        ordered[name].append(kind)
        require(ordered[name] == ['claim', 'launch', 'reap'][:len(ordered[name])],
                f'{name}: claim, launch or reap duplication')
        if kind == 'launch':
            compare({'pid': job['pid'], 'start_tick': job['start_tick']}, event, name)
            active[name] = job
            current = sum(record['cpus'] for record in active.values())
            occupied = [record['gpu'] for record in active.values() if record['gpu'] is not None]
            require(current <= 16 and len(occupied) == len(set(occupied)), 'CPU or per-card concurrency exceeded')
            peak_cpus = max(peak_cpus, current)
        if kind == 'reap':
            compare({key: job[key] for key in ('pid', 'start_tick', 'exit', 'end_time', 'interrupted')}, event, name)
            del active[name]
    require(active.keys() <= {'verify'}, 'prior jobs still running')

    for name, job in jobs.items():
        stage = name.split('-', 1)[0]
        command = job['cmd']
        path = Path(job['log'])
        require(job['name'] == name and job['mode'] == stage and type(job['cpus']) is int
                and job['cpus'] == (15 if stage == 'features' else 1)
                and type(job['pid']) is int and job['pid'] > 0 and type(job['start_tick']) is int
                and job['start_tick'] > 0 and job['cwd'] == str(ROOT)
                and path == LOG / f'{name}.log' and path.is_file()
                and command[:4] == [start['exec'], '-B', '-u', '-m']
                and start['time'] <= job['time'] < start['admit'] < start['stop'],
                f'{name}: job launch, resource or clock evidence')
        if name == 'verify' and job['exit'] is None:
            require(ordered[name] == ['claim', 'launch'], 'verify dispatch evidence')
        else:
            require(ordered[name] == ['claim', 'launch', 'reap'] and type(job['exit']) is int
                    and job['exit'] == 0 and job['interrupted'] is False
                    and job['time'] < job['end_time'] <= start['stop'],
                    f'{name}: true exit, ledger or stop time')
        if name in gpu_jobs:
            require(job['gpu'] in GPU and job['uuid'] == GPU[job['gpu']] and job['cpus'] == 1
                    and isinstance(job['slot'], str) and job['slot'].startswith('downstream-')
                    and command[4:] == ['scripts.contactph_model', stage, name.split('-', 1)[1]],
                    f'{name}: physical device or shared lease receipt')
            with path.open(encoding='utf-8') as handle:
                require(any(line.split()[1:4] == [str(job['gpu']), job['uuid'], job['slot']] for line in handle),
                        f'{name}: actual worker device and slot log')
            by_gpu[job['gpu']] += 1
        else:
            require(job['gpu'] is None and job['uuid'] in ('', None) and job['slot'] is None,
                    f'{name}: unexpected accelerator')
    for left, right in (('suite', 'register'), ('register', 'features'), ('features', 'assemble')):
        require(jobs[left]['end_time'] <= jobs[right]['time'], f'{left}/{right}: phase order')
    for uid in GRID:
        solve, test = jobs[f'solve-{uid}'], jobs[f'test-{uid}']
        require(jobs['assemble']['end_time'] <= solve['time'] < solve['end_time'] <= jobs['seal']['time']
                and jobs['seal']['end_time'] < test['time'] < test['end_time'] <= jobs['report']['time'],
                f'{uid}: fit, freeze, TEST or report phase order')
    require(jobs['report']['end_time'] <= jobs['verify']['time'], 'verification before report exit')
    for gpu in GPU:
        intervals = sorted((job['time'], job['end_time']) for job in jobs.values() if job['gpu'] == gpu)
        require(all(first[1] <= second[0] for first, second in zip(intervals, intervals[1:])),
                f'GPU {gpu}: overlapping launch-to-reap intervals')
    return {'completed_prerequisite_jobs': len(expected), 'peak_cpus': peak_cpus,
            'jobs_per_gpu': dict(by_gpu), 'fit_jobs': len(GRID), 'test_jobs': len(GRID)}


def audit_admission(jobs):
    admissions = {}
    for item in read_lines(OUT / 'admission.jsonl'):
        require(item['name'] in jobs, 'unregistered admission path')
        admissions[item['name']] = item
    require(admissions.keys() == jobs.keys(), 'missing resource admission record')
    for name, job in jobs.items():
        item = admissions[name]
        host, devices = item['host'], item['gpu']
        require((item['request'], item['cpus']) == (job['gpu'], job['cpus'])
                and host['time'] <= job['time'] and host['ram'] >= 48 * 2**30
                and host['io'] <= 8 and host['cpu'] <= .75 and host['disk'] >= 120 * 2**30
                and {int(key): value['uuid'] for key, value in devices.items()} == GPU
                and (set(item['active']) <= jobs.keys())
                and item['cpus'] + sum(jobs[other]['cpus'] for other in item['active']) <= 16,
                f'{name}: admitted host load, resources or devices')
        if job['gpu'] is not None:
            card = devices[str(job['gpu'])]
            require(not card['apps'] and card['free'] >= 14336 and card['temp'] < 80 and card['util'] <= 95,
                    f'{name}: GPU admission load')
    checks = read_lines(OUT / 'inspection.jsonl')
    require(bool(checks), 'missing disk inspections')
    for item in checks:
        require(item['total'] == int(item['du'].strip().splitlines()[-1].split()[0])
                and 0 <= item['total'] <= 300_000_000_000 and 0 <= item['cache'] < 12_000_000_000,
                'disk inspection ceiling')
    return {'admitted_jobs': len(admissions), 'disk_inspections': len(checks),
            'recorded_peak_cache_bytes': max(item['cache'] for item in checks),
            'recorded_peak_logs_and_results_bytes': max(item['total'] for item in checks)}


def audit_features(registration, jobs, cohort):
    sealed = read(OUT / 'feature_seal.json')
    report = read(checked(OUT / 'features.json', sealed['sha256']))
    require(jobs['assemble']['time'] <= sealed['time'] <= jobs['assemble']['end_time'], 'feature seal clock')
    counts = report['counts']
    compare(dict(keys=3654, eligible=3646, attempts=3646, ph=3646), counts, 'features/counts')
    available, poses = counts['available'], counts['poses']
    require(type(available) is int and 0 <= available <= 3646 and type(poses) is int
            and poses == available * 288 <= 1050048, 'feature pose budget')
    all_keys = {row['sample_key'] for rows, _ in cohort.values() for row in rows}
    valid_keys = {row['sample_key'] for rows, _ in cohort.values() for row in rows
                  if row['geometry_status'] == 'PASS'}
    require((len(all_keys), len(valid_keys)) == (3654, 3646), 'structure key inventory')
    calculated = read(OUT / 'calculated.json')
    index = read(checked(CACHE / 'index.json', calculated['index']))
    require(calculated['index'] == report['index'] and calculated['attempts'] == len(index['keys'])
            and index['keys'].keys() == valid_keys and index['poses'] == poses
            and {folder.name for folder in (CACHE / 'keys').iterdir() if folder.is_dir()} == valid_keys,
            'feature result or attempt inventory')
    chains, geometry = (read(checked(PARENT_CACHE / name / 'manifest.json',
                                    registration['manifests'][name]))['entries'] for name in ('chains', 'geometry'))
    require(chains.keys() == all_keys and geometry.keys() == valid_keys, 'feature parent manifests')
    outcomes, status = {}, Counter()
    lengths = {length: Counter() for length in ('3', '5', '7')}
    central = {block: Counter() for block in ('same', 'cross')}
    full = {block: Counter() for block in ('same', 'cross')}
    for key, checksum in index['keys'].items():
        folder = CACHE / 'keys' / key
        done = read(checked(folder / 'done.json', checksum))
        claim = read(checked(folder / 'claim.json', done['claim']))
        embed = read(checked(folder / 'embed.json', done['embed']))
        surface, ph = done['S'], done['H']
        require(done['key'] == claim['key'] == embed['key'] == surface['key'] == key
                and claim['pid'] == done['pid'] and claim['time'] == done['start']
                and jobs['features']['time'] <= claim['time'] <= embed['time'] <= done['time']
                <= jobs['features']['end_time'] and claim['chain'] == chains[key]['sha256']
                and claim['geometry'] == geometry[key]['receipt'],
                f'{key}: feature source, attempt or time')
        seed = (int.from_bytes(hashlib.sha256(('contactph-r1:' + key).encode()).digest()[:4], 'big')
                & 0x7fffffff) or 1
        require(surface['seed'] == seed and type(surface['available']) is bool and type(surface['charged']) is bool
                and (surface['available'] or not surface['charged'])
                and surface['pose_count'] == 288 * int(surface['available'])
                and ph['views'] in (2, 3) and ph['view_pairs'] == ph['views'] * (ph['views'] - 1) // 2,
                f'{key}: surface or PH account')
        checked(folder / 'features.npz', done['sha256'])
        status[surface['status']] += 1
        outcomes[key] = surface['available'], surface['charged']
        if surface['available']:
            for length, totals in lengths.items():
                stats = surface['lengths'][length]
                require(stats['first_hit'] + stats['no_contact'] == 96
                        and stats['first_hit'] == stats['central_first'] + stats['endpoint_first']
                        and stats['endpoint_only'] <= stats['endpoint_first']
                        and 0 <= stats['effective'] <= stats['first_hit'], f'{key}/{length}: pose counts')
                for field in ('first_hit', 'no_contact', 'central_first', 'endpoint_first', 'endpoint_only',
                              'effective', 'new_hits_vs_shorter', 'earlier_hits_vs_shorter'):
                    if field in stats and field in report['lengths'][length]:
                        totals[field] += stats[field]
                totals['endpoint_dominant'] += int(2 * stats['endpoint_first'] > stats['first_hit'])
                totals['central_surface_missing'] += int(not stats['central_surface_available'])
        for block, intervals in (('same', 9), ('cross', 36)):
            scope = ph[block]
            require(scope['comparisons'] == 6 * intervals * ph['view_pairs']
                    and scope['full']['comparisons'] == intervals * ph['view_pairs'],
                    f'{key}/{block}: PH denominators')
            central[block].update({name: value for name, value in scope.items() if type(value) is int})
            full[block].update(scope['full'])
    require(dict(status) == index['status'] == report['status'] and
            sum(valid for valid, _ in outcomes.values()) == available
            and sum(charged for _, charged in outcomes.values()) == counts['charged'],
            'feature outcomes')
    compare(lengths, report['lengths'], 'surface lengths')
    compare(central, report['ph'], 'typed PH comparisons')
    compare(full, report['full'], 'full PH comparisons')
    for task, (rows, _) in cohort.items():
        compare(dict(rows=len(rows), has_ph=sum(r['sample_key'] in valid_keys for r in rows),
                     has_surface=sum(outcomes.get(r['sample_key'], (False, False))[0] for r in rows),
                     has_charge=sum(outcomes.get(r['sample_key'], (False, False))[1] for r in rows)),
                report['coverage'][task], f'{task}: feature coverage')
        for fold in FOLDS:
            train = [rows[index]['sample_key'] for index in registration['units'][f'42-42-{task}-{fold}']['train']]
            require(sum(key in valid_keys for key in train) >= 2
                    and sum(outcomes.get(key, (False, False))[0] for key in train) >= 2
                    and sum(outcomes.get(key, (False, False))[1] for key in train) >= 2,
                    f'{task}/{fold}: support for fold-local centering')
        checked(CACHE / f'{task}.npz', report['matrix'][task])
    size = sum(path.stat().st_blocks * 512 for path in CACHE.rglob('*') if path.is_file())
    require(size <= 12_000_000_000, 'cache size budget')
    return dict(**counts, feature_manifest=sealed['sha256'], cache_allocated_file_bytes=size)


def audit_unit(mode, uid, info, reg_sha, features_sha, seal, job):
    directory = OUT / mode / uid
    receipt = read(directory / 'complete.json')
    claim = read(checked(directory / 'claim.json', receipt['claim']))
    role = 'train' if mode == 'solve' else 'test'
    identity = dict(uid=uid, registration=reg_sha, input=canonical_sha(info))
    require(receipt['identity'] == identity and all(claim[key] == value for key, value in identity.items())
            and claim['indices'] == info[role] and claim['role'] == role and receipt['mode'] == mode
            and claim['pid'] == job['pid'] and claim['uuid'] == job['uuid']
            and claim['features'] == features_sha
            and claim['seal'] == (seal['sha256'] if mode == 'test' else None)
            and job['time'] <= claim['time'] <= receipt['time_started'] <= receipt['time'] <= job['end_time']
            and receipt['rows'] == len(info[role]) and receipt['arms'].keys() == set(ARMS),
            f'{mode}/{uid}: claim and completion identity')
    calls = read_lines(directory / 'calls.jsonl')
    require([call['arm'] for call in calls] == list(ARMS)
            and all(call['mode'] == mode and claim['time'] <= call['time'] <= receipt['time'] for call in calls)
            and [call['time'] for call in calls] == sorted(call['time'] for call in calls),
            f'{mode}/{uid}: repeated, missing or misordered arm call')
    subdirectories = {item.name for item in directory.iterdir() if item.is_dir()}
    require(subdirectories == set(ARMS), f'{mode}/{uid}: unexpected arm directory')
    return receipt


def audit_estimator(state, receipt, arm, features_sha):
    values = [state['noise'], state['offset'], state['residual_max'], *state['weights'].values()]
    require(state['identity'] == receipt['identity'] and state['arm'] == arm
            and state['features'] == features_sha and state['weights'].keys() == KERNEL_SLOTS
            and all(type(value) in (int, float) and math.isfinite(value) for value in values)
            and all(value > 0 for value in state['weights'].values()) and state['noise'] > 0
            and state['residual_max'] >= 0 and type(state['status']) is int and state['status'] in (0, 1)
            and type(state['iterations']) is int and 0 <= state['iterations'] <= 40,
            f"{receipt['identity']['uid']}/{arm}: invalid numerical fit receipt")


def score_prediction(path, checksum, arm, unit, indices, source):
    seed, ft, task, fold = unit
    truth, estimates = [], []
    missing = 0
    with checked(path, checksum).open(newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        require(reader.fieldnames == CSV_FIELDS, f'{path}: prediction columns')
        for index, prediction in zip(indices, reader, strict=True):
            record = source[index]
            value, guess = float(prediction['y_true']), float(prediction['y_pred'])
            mask = record['geometry_status'] == 'PASS'
            require(None not in prediction and
                    (prediction['arm'], int(prediction['pt_seed']), int(prediction['ft_seed']),
                     prediction['task'], int(prediction['fold']), int(prediction['row']),
                     prediction['sample_key'], prediction['normalized_smiles'],
                     prediction['geometry_available']) ==
                    (arm, seed, ft, task, fold, index, record['sample_key'], record['normalized_smiles'],
                     str(int(mask))) and record['label'] == value and math.isfinite(guess),
                    f'{path}/{index}: ordered TEST identity, mask or predictions')
            truth.append(value)
            estimates.append(guess)
            missing += not mask
    average = fmean(truth)
    sst = math.fsum((x - average) ** 2 for x in truth)
    residuals = [y - guess for y, guess in zip(truth, estimates, strict=True)]
    sse = math.fsum(error ** 2 for error in residuals)
    require(math.isfinite(sse) and math.isfinite(sst) and sst > 0, f'{path}: undefined fold R²')
    return dict(r2=1.0 - sse / sst, rmse=math.sqrt(sse / len(truth)), mae=fmean(map(abs, residuals)),
                rows=len(truth), geometry_missing=missing, sha256=checksum), estimates


def cell(scores):
    tasks = {task: dict(folds=values, mean=fmean(values), std=stdev(values))
             for task, values in scores.items()}
    return dict(tasks=tasks, macro=fmean(task['mean'] for task in tasks.values()))


def spread(values):
    return max(values) - min(values)


def aggregate(cells):
    by_pt = {str(pt): fmean(cells[f'{pt}/{ft}']['macro'] for ft in FT) for pt in PT}
    by_ft = {str(ft): fmean(cells[f'{pt}/{ft}']['macro'] for pt in PT) for ft in FT}
    within_pt = {str(pt): abs(cells[f'{pt}/{FT[0]}']['macro'] - cells[f'{pt}/{FT[1]}']['macro']) for pt in PT}
    macros = [v['macro'] for v in cells.values()]
    roots = list(by_pt.values())
    return dict(cells=cells, mean=fmean(macros), pt_mean_across_ft=by_pt, mean_by_ft_root=by_ft,
                same_pt_ft_macro_absolute_difference=within_pt, minimum_pt_mean=min(roots),
                maximum_pt_mean=max(roots), range_across_pt=spread(roots), sample_std_across_pt=stdev(roots),
                minimum_cell=min(macros), maximum_cell=max(macros), sample_std_across_cells=stdev(macros))


def summarize(folds):
    cells = {f'{pt}/{ft}': cell({task: [folds[f'{pt}-{ft}-{task}-{fold}']['r2'] for fold in FOLDS]
                                 for task in LABELS}) for pt, ft in product(PT, FT)}
    for value in cells.values():
        value['performance_pass'] = value['macro'] - BASE >= .010
    data = aggregate(cells)
    fixed_ft = {str(ft): [cells[f'{pt}/{ft}']['macro'] for pt in PT] for ft in FT}
    stability_by_ft = {key: dict(pt_sd=stdev(values), pt_range=spread(values))
                       for key, values in fixed_ft.items()}
    pt_sd = max(item['pt_sd'] for item in stability_by_ft.values())
    pt_range = max(item['pt_range'] for item in stability_by_ft.values())
    ft_range = max(data['same_pt_ft_macro_absolute_difference'].values())
    task_ranges = {task: spread([value['tasks'][task]['mean'] for value in cells.values()]) for task in LABELS}
    return dict(**data, by_ft=stability_by_ft, pt_sd=pt_sd, pt_range=pt_range, ft_range=ft_range,
                task_ranges=task_ranges, delta_base=data['mean'] - BASE,
                stability_pass=pt_sd <= .003 and pt_range <= .005 and ft_range <= .005
                and max(task_ranges.values()) <= .020,
                performance_pass=data['mean'] - BASE >= .010, target_met=data['mean'] > .810,
                over=sum(value['macro'] > .810 for value in cells.values()))


def paired(left, right):
    cells = {}
    for key, candidate in left['cells'].items():
        control = right['cells'][key]
        cells[key] = cell({task: [a - b for a, b in zip(candidate['tasks'][task]['folds'],
                                                       control['tasks'][task]['folds'], strict=True)]
                           for task in LABELS})
    data = aggregate(cells)
    roots = data['pt_mean_across_ft']
    by_task = {task: fmean(item['tasks'][task]['mean'] for item in cells.values()) for task in LABELS}
    positive = sum(value['macro'] > 0 for value in cells.values())
    gain = data['mean'] > .003
    return dict(**data, by_task=by_task, positive_cells=positive, retention_gain_pass=gain,
                positive_pt_means=sum(value > 0 for value in roots.values()),
                leave_task_out={held: fmean(by_task[task] for task in LABELS if task != held) for held in LABELS},
                leave_pt_out={held: fmean(value for pt, value in roots.items() if pt != held) for held in roots},
                gain_evidence=gain and positive >= 5 and min(roots.values()) > 0)


def variance_terms(predictions, truth):
    rows = list(zip(*predictions, strict=True))
    truth_mean = fmean(truth)
    sst = math.fsum((value - truth_mean) ** 2 for value in truth)
    terms = defaultdict(list)
    for vector, target in zip(rows, truth, strict=True):
        overall = fmean(vector)
        by_pt = [fmean(vector[index:index + len(FT)]) for index in range(0, len(vector), len(FT))]
        by_ft = [fmean(vector[index::len(FT)]) for index in range(len(FT))]
        terms['common'].append((overall - target) ** 2)
        terms['V'].append(fmean((value - overall) ** 2 for value in vector))
        terms['first'].append(fmean((value - overall) ** 2 for value in by_pt))
        terms['second'].append(fmean((value - overall) ** 2 for value in by_ft))
        terms['interaction'].append(fmean((value + overall - by_pt[i // len(FT)] - by_ft[i % len(FT)]) ** 2
                                          for i, value in enumerate(vector)))
        terms['loss'].append(fmean((value - target) ** 2 for value in vector))
    return {key: math.fsum(values) / sst for key, values in terms.items()}


def paper_reference():
    path = ROOT / 'SOTA_RESULT.md'
    section = path.read_text(encoding='utf-8').split('## 各任务最佳 R²', 1)[1].split('\n## ', 1)[0]
    reference = {}
    for line in section.splitlines():
        if not line.startswith('| '):
            continue
        name, model, stats = (part.strip() for part in line.strip('|').split('|'))
        task = name.lower()
        if task in LABELS:
            require(task not in reference, f'{task}: duplicate paper reference')
            mean, sd = map(float, stats.strip('*').split('±'))
            reference[task] = dict(paper_mean=mean, paper_std=sd, paper_model=model)
    require(reference.keys() == LABELS.keys(), 'paper reference task inventory')
    return reference


def audit_paper(arm, reference, observed):
    tasks = {}
    for task, row in reference.items():
        mean = fmean(cell['tasks'][task]['mean'] for cell in arm['cells'].values())
        tasks[task] = dict(**row, project_mean=mean, project_minus_paper=mean - row['paper_mean'])
    expected = dict(tasks=tasks, paper_macro_best_value_envelope=fmean(r['paper_mean'] for r in tasks.values()),
                    scope='numerical_reference_only', evidence=str(ROOT / 'SOTA_RESULT.md'))
    compare(expected, observed, 'paper')


def audit_summary(summary, scores, predictions, cohort):
    require(summary['arms'].keys() == set(ARMS) and set(PAIRS) <= summary['pairs'].keys(),
            'summary arm or pair inventory')
    arms, reference = {}, paper_reference()
    for arm, folds in scores.items():
        require((sum(row['rows'] for row in folds.values()), sum(row['geometry_missing'] for row in folds.values()))
                == (ROWS_PER_ARM, 90), f'{arm}: TEST row or mask total')
        cells = {(pt, ft): [folds[f'{pt}-{ft}-{task}-{fold}'] for task, fold in product(LABELS, FOLDS)]
                 for pt, ft in product(PT, FT)}
        require(all((sum(row['rows'] for row in group), sum(row['geometry_missing'] for row in group))
                    == (5875, 15) for group in cells.values()), f'{arm}: per-cell coverage')
        arm_data = summarize(folds)
        observed = summary['arms'][arm]
        compare(arm_data, observed, f'arms/{arm}')
        audit_paper(arm_data, reference, observed['paper'])
        terms = {}
        for task, fold in product(LABELS, FOLDS):
            rows, roles = cohort[task]
            truth = [rows[index]['label'] for index in sorted(roles[fold]) if roles[fold][index] == 'test']
            terms[f'{task}/{fold}'] = variance_terms(
                [predictions[arm][f'{pt}-{ft}-{task}-{fold}'] for pt, ft in product(PT, FT)], truth)
        require(observed['error_folds'].keys() == terms.keys(), f'{arm}: error-decomposition grid')
        compare(terms, observed['error_folds'], f'arms/{arm}/error_folds')
        average = {key: fmean(row[key] for row in terms.values()) for key in next(iter(terms.values()))}
        compare(average, observed['errors'], f'arms/{arm}/errors')
        require(math.isclose(average['loss'], 1 - arm_data['mean'], abs_tol=2e-12)
                and math.isclose(average['common'] + average['V'], average['loss'], abs_tol=2e-12)
                and math.isclose(average['first'] + average['second'] + average['interaction'], average['V'],
                                 abs_tol=2e-12), f'{arm}: SST decomposition identity')
        arm_data['errors'] = average
        arms[arm] = arm_data

    pairs = {}
    for name in PAIRS:
        left, right = name.split('-')
        expected = paired(arms[left], arms[right])
        expected.update(delta_E=arms[left]['errors']['common'] - arms[right]['errors']['common'],
                        delta_V=arms[left]['errors']['V'] - arms[right]['errors']['V'])
        compare(expected, summary['pairs'][name], f'pairs/{name}')
        pairs[name] = expected
    main = {key: arms['J'][key] for key in ('target_met', 'performance_pass', 'stability_pass')}
    compare(dict(**main, main_gain=pairs['J-C']['gain_evidence'], folds=NUM_FOLDS, rows=NUM_ROWS),
            summary, 'summary')
    old = read(checked(PARENT / 'summary.json', PARENT_SUMMARY_SHA))
    require(old['formal_test'] == 'COMPLETE' and old['plan'] == PARENT_PLAN, 'historical D reference')
    historic = old['arms']['D']
    compare(arms['J']['mean'] - historic['macro'], summary['delta_D'], 'summary/delta_D')
    if 'delta_D_cells' in summary:
        contrast = {name: cell['macro'] - historic['cells'][name.replace('/', '-')]['macro']
                    for name, cell in arms['J']['cells'].items()}
        compare(contrast, summary['delta_D_cells'], 'summary/delta_D_cells')
    return arms['J']['mean'], pairs['J-C']['mean'], dict(**main, main_gain=pairs['J-C']['gain_evidence'])


def verify():
    marker = read(OUT / 'registered.json')
    reg_sha = marker['sha256']
    registration = read(checked(OUT / 'registration.json', reg_sha))
    start = read(OUT / 'start.json')
    jobs, events = schedule_snapshot()
    contract = registration['contract']
    require(contract == start['contract'] and contract['plan'] == start['plan'] == PLAN
            and (start['admit'], start['stop']) == (ADMIT, STOP)
            and registration['plan'] == PLAN and registration['units'].keys() == GRID.keys()
            and registration['code'] == start['files'] and registration['parent_report'] == PARENT_SUMMARY_SHA,
            'registration contract')
    compare(dict(arms=list(ARMS), pairs=list(PAIRS), primary='J', control='C', folds=NUM_FOLDS,
                 rows=NUM_ROWS, seed_pairs=[list(pair) for pair in product(PT, FT)], keys=3654, attempts=3646,
                 max_poses=1050048, lengths=[3, 5, 7], poses_per_length=96, parent_multiplier=.5,
                 pilot=512, steps=40, noise=.08, log_sd=1.6, prior=.92 / 16, mixture=[.875, .0625, .0625],
                 target=.810, gain=.003, base=BASE, performance=.010,
                 stability=dict(pt_sd=.003, pt_range=.005, ft_range=.005, task_range=.020)),
            contract, 'contract')
    schedule = audit_schedule(jobs, events, start)
    schedule.update(audit_admission(jobs))
    require(jobs['register']['time'] <= registration['time'] <= marker['time'] <= jobs['register']['end_time'],
            'registration receipt time')
    with ZipFile(checked(OUT / 'source.zip', start['sha'])) as snapshot:
        require(len(snapshot.namelist()) == len(set(snapshot.namelist())), 'duplicate snapshot entry')
        for name, checksum in registration['code'].items():
            require(hashlib.sha256(snapshot.read(name)).hexdigest() == checksum, f'{name}: launch snapshot SHA')
    cohort = audit_source(registration)
    counts = audit_features(registration, jobs, cohort)
    features_sha = counts['feature_manifest']
    seal = read(OUT / 'seal.json')
    frozen = read(checked(OUT / 'frozen.json', seal['sha256']))
    require(seal['plan'] == frozen['plan'] == PLAN and seal['registration'] == frozen['registration'] == reg_sha
            and frozen['features'] == features_sha
            and frozen['units'].keys() == GRID.keys() and (seal['folds'], seal['rows']) == (NUM_FOLDS, NUM_ROWS)
            and jobs['seal']['time'] <= frozen['time'] <= seal['time'] <= jobs['seal']['end_time'],
            'global freeze identity, coverage or clock')
    for mode in ('solve', 'test'):
        require({entry.name for entry in (OUT / mode).iterdir() if entry.is_dir()} == GRID.keys(),
                f'{mode}: missing or extra formal unit directory')
    summary = read(OUT / 'summary.json')
    require(summary['plan'] == PLAN and summary['formal_test'] == 'COMPLETE'
            and summary['seal'] == seal and summary['features'] == features_sha,
            'summary plan, formal completion or freeze')
    when = datetime.fromisoformat(summary['utc']).timestamp()
    require(jobs['report']['time'] <= when <= jobs['report']['end_time'], 'formal report time')
    checked(ROOT / 'SOTA_RESULT.md', summary['paper_sha'])
    metrics = read(checked(OUT / 'metrics.json', summary['metrics']))
    require(metrics.keys() == set(ARMS) and all(metrics[arm].keys() == GRID.keys() for arm in ARMS),
            'fold metrics inventory')
    scores, predictions = {arm: {} for arm in ARMS}, {arm: {} for arm in ARMS}
    optimizer = {'0': 0, '1': 0}
    distinct = dict.fromkeys(PAIRS, 0)
    for uid, unit in GRID.items():
        task = unit[2]
        info = registration['units'][uid]
        entry = frozen['units'][uid]
        fit = audit_unit('solve', uid, info, reg_sha, features_sha, seal, jobs[f'solve-{uid}'])
        test = audit_unit('test', uid, info, reg_sha, features_sha, seal, jobs[f'test-{uid}'])
        require(entry['input'] == canonical_sha(info) and entry['test'] == info['test']
                and entry['test_keys'] == info['test_keys']
                and entry['centers'] == fit['centers'] and entry['sha'].keys() == set(ARMS),
                f'{uid}: frozen input identity or arm inventory')
        rows, _ = cohort[task]
        train_keys = [rows[index]['sample_key'] for index in info['train']]
        require(fit['pilot'] == sorted(range(len(train_keys)), key=train_keys.__getitem__)[:512],
                f'{uid}: training-only pilot order')
        require(fit['diagnostics'].keys() == distinct.keys(), f'{uid}: fit diversity inventory')
        for pair, record in fit['diagnostics'].items():
            changed = record['changed_rows']
            require(type(changed) is int and 0 <= changed <= len(train_keys)
                    and math.isfinite(record['relative']) and record['relative'] >= 0,
                    f'{uid}/{pair}: fit diversity receipt')
            distinct[pair] += int(changed > 0)
        checked(OUT / 'solve' / uid / 'centers.pt', entry['centers'])
        for arm in ARMS:
            model = entry['sha'][arm]
            require(model == fit['arms'][arm]['sha'] == test['arms'][arm]['model'],
                    f'{uid}/{arm}: fitted, frozen and evaluated model SHA')
            state = fit['arms'][arm]['fit']
            audit_estimator(state, fit, arm, features_sha)
            optimizer[str(state['status'])] += 1
            checked(OUT / 'solve' / uid / arm / 'best.pt', model)
            path = OUT / 'test' / uid / arm / 'predictions.csv'
            score, prediction = score_prediction(path, test['arms'][arm]['sha'], arm, unit, info['test'], rows)
            compare(score, metrics[arm][uid], f'metrics/{arm}/{uid}')
            scores[arm][uid], predictions[arm][uid] = score, prediction
    missing = sum(score['geometry_missing'] for folds in scores.values() for score in folds.values())
    require(missing == NUM_MISSING and frozen['optimizer'] == optimizer and sum(optimizer.values()) == NUM_FOLDS
            and frozen['distinguishable'] == distinct and min(distinct.values()) > 0,
            'overall geometry, optimizer or intervention coverage')
    macro, delta, gates = audit_summary(summary, scores, predictions, cohort)
    return dict(plan=PLAN, evidence='VERIFIED', registration=reg_sha, frozen=seal['sha256'],
                metrics=summary['metrics'], summary=sha256(OUT / 'summary.json'), folds=NUM_FOLDS,
                rows=NUM_ROWS, missing_3d_rows=missing, primary_macro=macro, primary_pair='J-C', primary_delta=delta,
                gates=gates, optimizer=optimizer, budget=dict(**schedule, features=counts))


if __name__ == '__main__':
    print(json.dumps(verify(), allow_nan=False, sort_keys=True, separators=(',', ':')))
