"""Independent, read-only evidence checks for UA3D-TDRPH-20261217/r1."""

import hashlib
import json
import time
from collections import Counter, defaultdict
from datetime import datetime
from itertools import combinations, product
from math import fsum, isfinite
from pathlib import Path
from statistics import fmean
from zipfile import ZipFile

from scripts.contactph_verify import (
    GPU,
    GRID,
    FOLDS,
    FT,
    LABELS,
    PARENT,
    PARENT_CACHE,
    PARENT_PLAN,
    PARENT_SUMMARY_SHA,
    PT,
    ROOT,
    audit_estimator,
    audit_paper,
    audit_source,
    canonical_sha,
    checked,
    compare,
    decode,
    paired,
    paper_reference,
    read,
    read_lines,
    require,
    score_prediction,
    sha256,
    summarize,
    variance_terms,
)


PLAN = 'UA3D-TDRPH-20261217/r1'
RUN = 'ua3d_tdrph_20261217/r1'
OUT = ROOT / 'results' / RUN
LOG = ROOT / 'logs' / RUN
CACHE = ROOT / 'Data' / RUN
CONTACT_OUT = ROOT / 'results/ua3d_contactph_20261217/r1'
CONTACT_CACHE = ROOT / 'Data/ua3d_contactph_20261217/r1'
ADMIT = datetime.fromisoformat('2026-12-18T01:25:00+00:00').timestamp()
STOP = datetime.fromisoformat('2026-12-18T01:50:00+00:00').timestamp()
CACHE_LIMIT = 16_000_000_000
PREREG_SHA = 'ebfd72ff49c56cf0e739b875db4732ad2834cc4bb5693d297d2ee357d1d638e1'
ENTRY_SHA = '0f520f00e39344c5fb46027b25c58a42ea1fa8260dde2f4b40c251886dd550c2'
CONTACT_SHA = 'e961c04b73c4a19e6e5b4f5670a093d65bde5ceb289520dd092db5adaa07ec6b'
FACTORS = 'TWHS'
MAIN, CONTROL = 'F1111', 'F0000'
MAIN_PAIR = f'{MAIN}-{CONTROL}'
FACTORIAL = tuple('F' + format(index, '04b') for index in range(16))
ARMS = FACTORIAL + ('K', 'TO', 'TB', 'TD', 'TR', 'TQ', 'TX', 'WP', 'HV', 'HJ', 'SZ', 'SC', 'SA', 'SN')
ARM_SET = set(ARMS)
EDGES = tuple(f'{FACTORIAL[index | bit]}-{FACTORIAL[index]}' for bit in (8, 4, 2, 1)
              for index in range(16) if index & bit == 0)
PAIRS = (MAIN_PAIR, 'F1111-K', 'F0000-K', *EDGES,
         'F0000-TO', 'TB-TO', 'TD-TB', 'TR-TD', 'F0000-TB', 'F1000-TR', 'F1000-TQ', 'F1000-TX',
         'F0000-WP', 'F0100-WP', 'HJ-HV', 'F0000-HJ', 'F0010-HJ',
         'SC-SZ', 'SA-SC', 'SN-SA', 'F0001-SN', 'F0000-SZ')
FOLDS_TOTAL = 6300
ROWS_TOTAL = 1057500
MISSING_TOTAL = 2700
ROWS_PER_ARM = 35250
MISSING_PER_ARM = 90


def audit_contract(registration, start):
    expected = dict(plan=PLAN, primary=MAIN, control=CONTROL, factors=FACTORS,
                    arms=list(ARMS), pairs=list(PAIRS), seed_pairs=[list(pair) for pair in product(PT, FT)],
                    folds=FOLDS_TOTAL, rows=ROWS_TOTAL, keys=3654, geometry=3646,
                    contact_sha=CONTACT_SHA, prereg=PREREG_SHA, resolution=.50, probe=1.4,
                    refinement=.35, probe_check=1.35, levels=8, audit_keys=128, parent_multiplier=.5,
                    pilot=512, steps=40, noise=.08, log_sd=1.6, prior=.92 / 16, mixture=[.875, .125],
                    target=.810, gain=.003, base=.804675462276949, performance=.010,
                    stability=dict(pt_sd=.003, pt_range=.005, ft_range=.005, task_range=.020))
    require(registration['contract'].keys() == expected.keys()
            and start['contract'] == registration['contract'] and registration['plan'] == PLAN
            and registration['units'].keys() == GRID.keys()
            and registration['code'] == start['files']
            and registration['contact_sha'] == CONTACT_SHA
            and registration['prereg'] == PREREG_SHA
            and registration['parent_report'] == PARENT_SUMMARY_SHA, 'registered campaign contract')
    compare(expected, registration['contract'], 'contract')
    prereg = read(checked(OUT.parent / 'preregistration.json', ENTRY_SHA))
    checked(OUT.parent / 'preregistered-plan.md', PREREG_SHA)
    require(prereg['sha256'] == PREREG_SHA and prereg['prior_test_exists'] is False
            and prereg['prior_frozen'] is False and prereg['previous']['completed']['test'] == 0
            and prereg['plan_time'] <= datetime.fromisoformat(prereg['utc']).timestamp() <= start['time'],
            'preregistration predates the preceding campaign TEST and this launch')


def schedule_snapshot():
    """Read the ledger after the controller records this auditor's launch."""
    deadline = time.monotonic() + 30
    while True:
        jobs = read(OUT / 'jobs.json')
        text = (OUT / 'events.jsonl').read_text(encoding='utf-8')
        lines = text[:text.rfind('\n') + 1].splitlines()
        events = [decode(line) for line in lines]
        if 'verify' in jobs and any(item['name'] == 'verify' and item['event'] == 'launch' for item in events):
            require(text.endswith('\n'), 'unfinished controller event')
            return jobs, events
        require(time.monotonic() < deadline, 'controller did not record verify launch within 30 seconds')
        time.sleep(.1)


def audit_schedule(jobs, events, start):
    cpu_jobs = {'suite', 'register', 'features', 'assemble', 'seal', 'report', 'verify'}
    gpu_jobs = {f'{mode}-{uid}' for mode, uid in product(('solve', 'test'), GRID)}
    require(jobs.keys() == cpu_jobs | gpu_jobs and len(jobs) == 427,
            'missing, extraneous or repeated job')
    require(start['plan'] == PLAN and (start['admit'], start['stop']) == (ADMIT, STOP)
            and start['cwd'] == str(ROOT), 'launch contract or worktree')

    ordered = defaultdict(list)
    active = {}
    peak_cpus = 0
    by_gpu = Counter()
    fields = ('name', 'mode', 'time', 'gpu', 'uuid', 'slot', 'cmd', 'cpus', 'log', 'cwd')
    for event in events:
        name, kind = event['name'], event['event']
        require(name in jobs, f'{name}: unregistered ledger event')
        job = jobs[name]
        compare({field: job[field] for field in fields}, event, f'{name}/{kind}')
        ordered[name].append(kind)
        require(ordered[name] == ['claim', 'launch', 'reap'][:len(ordered[name])], f'{name}: event order')
        if kind == 'launch':
            compare(dict(pid=job['pid'], start_tick=job['start_tick']), event, name)
            active[name] = job
            cpus = sum(record['cpus'] for record in active.values())
            occupied = [record['gpu'] for record in active.values() if record['gpu'] is not None]
            require(cpus <= 16 and len(occupied) == len(set(occupied)), 'recorded CPU or device oversubscription')
            peak_cpus = max(peak_cpus, cpus)
        if kind == 'reap':
            compare({key: job[key] for key in ('pid', 'start_tick', 'exit', 'end_time', 'interrupted')},
                    event, name)
            del active[name]
    require(active.keys() <= {'verify'}, 'prerequisite job still active')

    for name, job in jobs.items():
        stage = name.split('-', 1)[0]
        path = Path(job['log'])
        require(job['name'] == name and job['mode'] == stage and type(job['cpus']) is int
                and job['cpus'] == (15 if stage == 'features' else 1)
                and type(job['pid']) is int and job['pid'] > 0 and type(job['start_tick']) is int
                and job['start_tick'] > 0 and job['cwd'] == str(ROOT)
                and path == LOG / f'{name}.log' and path.is_file()
                and job['cmd'][:4] == [start['exec'], '-B', '-u', '-m']
                and start['time'] <= job['time'] < ADMIT, f'{name}: launch identity or budget')
        if name == 'verify' and job['exit'] is None:
            require(ordered[name] == ['claim', 'launch'], 'verify dispatch evidence')
        else:
            require(ordered[name] == ['claim', 'launch', 'reap'] and type(job['exit']) is int
                    and job['exit'] == 0 and job['interrupted'] is False
                    and job['time'] < job['end_time'] <= STOP, f'{name}: true exit or clock')
        if name in gpu_jobs:
            require(job['gpu'] in GPU and job['uuid'] == GPU[job['gpu']]
                    and isinstance(job['slot'], str) and job['slot'].startswith('downstream-')
                    and job['cmd'][4:] == ['scripts.tdrph_model', stage, name.split('-', 1)[1]],
                    f'{name}: physical device, slot or GPU entry point')
            with path.open(encoding='utf-8') as handle:
                require(any(line.split()[1:4] == [str(job['gpu']), job['uuid'], job['slot']] for line in handle),
                        f'{name}: worker device or slot log')
            by_gpu[job['gpu']] += 1
        else:
            require(job['gpu'] is None and job['uuid'] in ('', None) and job['slot'] is None,
                    f'{name}: unexpected GPU')
    for left, right in (('suite', 'register'), ('register', 'features'), ('features', 'assemble'),
                        ('report', 'verify')):
        require(jobs[left]['end_time'] <= jobs[right]['time'], f'{left}/{right}: phase order')
    for uid in GRID:
        fit, test = jobs[f'solve-{uid}'], jobs[f'test-{uid}']
        require(jobs['assemble']['end_time'] < fit['time'] < fit['end_time'] <= jobs['seal']['time']
                and jobs['seal']['end_time'] < test['time'] < test['end_time'] <= jobs['report']['time'],
                f'{uid}: fit, seal, TEST and report phase order')
    for card in GPU:
        intervals = sorted((job['time'], job['end_time']) for job in jobs.values() if job['gpu'] == card)
        require(all(first[1] <= second[0] for first, second in zip(intervals, intervals[1:])),
                f'GPU {card}: overlapping worker intervals')
    return dict(completed_prerequisite_jobs=len(jobs) - 1, peak_cpus=peak_cpus, jobs_per_gpu=dict(by_gpu),
                fit_jobs=len(GRID), test_jobs=len(GRID), fits=FOLDS_TOTAL, formal_test_folds=FOLDS_TOTAL)


def audit_admission(jobs):
    admissions = {}
    for item in read_lines(OUT / 'admission.jsonl'):
        require(item['name'] in jobs, 'unregistered admission')
        admissions[item['name']] = item
    require(admissions.keys() == jobs.keys(), 'missing job admission record')
    for name, job in jobs.items():
        item = admissions[name]
        host, devices = item['host'], item['gpu']
        active = set(item['active'])
        require((item['request'], item['cpus']) == (job['gpu'], job['cpus'])
                and host['time'] <= job['time'] and host['ram'] >= 48 * 2**30
                and host['io'] <= 8 and host['cpu'] <= .75 and host['disk'] >= 120 * 2**30
                and {int(key): value['uuid'] for key, value in devices.items()} == GPU
                and len(active) == len(item['active']) and active <= jobs.keys()
                and item['cpus'] + sum(jobs[other]['cpus'] for other in active) <= 16,
                f'{name}: host admission or device mapping')
        if job['gpu'] is not None:
            card = devices[str(job['gpu'])]
            require(not card['apps'] and card['free'] >= 14336 and card['temp'] < 80 and card['util'] <= 95,
                    f'{name}: GPU admission')
    inspections = read_lines(OUT / 'inspection.jsonl')
    require(bool(inspections), 'missing disk inspections')
    for item in inspections:
        require(item['total'] == int(item['du'].strip().splitlines()[-1].split()[0])
                and 0 <= item['total'] <= 300_000_000_000 and 0 <= item['cache'] < CACHE_LIMIT,
                'logged space ceiling')
    cache_bytes = sum(path.stat().st_blocks * 512 for path in CACHE.rglob('*') if path.is_file())
    require(cache_bytes < CACHE_LIMIT, 'current cache ceiling')
    return dict(admitted_jobs=len(admissions), disk_inspections=len(inspections),
                recorded_peak_cache_bytes=max(item['cache'] for item in inspections),
                recorded_peak_logs_and_results_bytes=max(item['total'] for item in inspections),
                cache_allocated_file_bytes=cache_bytes)


def audit_contact_features(eligible, registered_matrices):
    """Check readout inputs from CONTACTPH through its unlabeled feature seal."""
    seal = read(CONTACT_OUT / 'feature_seal.json')
    require(seal['sha256'] == CONTACT_SHA, 'prior CONTACTPH feature seal')
    report = read(checked(CONTACT_OUT / 'features.json', CONTACT_SHA))
    calculated = read(CONTACT_OUT / 'calculated.json')
    index = read(checked(CONTACT_CACHE / 'index.json', report['index']))
    require(calculated['index'] == report['index'] and index['keys'].keys() == eligible
            and calculated['attempts'] == len(eligible) and report['matrix'].keys() == LABELS.keys()
            and report['matrix'] == registered_matrices,
            'prior CONTACTPH feature index')
    available = set()
    for key, checksum in index['keys'].items():
        folder = CONTACT_CACHE / 'keys' / key
        receipt = read(checked(folder / 'done.json', checksum))
        require(receipt['key'] == receipt['S']['key'] == key and type(receipt['S']['available']) is bool,
                f'{key}: CONTACTPH surface availability identity')
        checked(folder / 'features.npz', receipt['sha256'])
        if receipt['S']['available']:
            available.add(key)
    require(len(available) == report['counts']['available'] == 3523, 'prior surface coverage')
    for task, checksum in report['matrix'].items():
        checked(CONTACT_CACHE / f'{task}.npz', checksum)
    return available, report['coverage']


def audit_features(registration, jobs, cohort):
    marker = read(OUT / 'feature_seal.json')
    report = read(checked(OUT / 'features.json', marker['sha256']))
    require(jobs['assemble']['time'] <= marker['time'] <= jobs['assemble']['end_time']
            and report['contact_sha'] == registration['contact_sha'] == CONTACT_SHA,
            'feature seal clock or CONTACTPH source')
    counts = report['counts']
    compare(dict(keys=3654, attempts=3654, geometry=3646, charged=3646, sensitivity=128, available=3523),
            counts, 'feature counts')

    all_keys = {row['sample_key'] for rows, _ in cohort.values() for row in rows}
    eligible = {row['sample_key'] for rows, _ in cohort.values() for row in rows
                if row['geometry_status'] == 'PASS'}
    require((len(all_keys), len(eligible)) == (3654, 3646), 'source feature key coverage')
    old_available, old_coverage = audit_contact_features(eligible, registration['contact_matrix'])
    sensitivity_keys = set(sorted(eligible)[:128])
    chains, fields = (read(checked(PARENT_CACHE / name / 'manifest.json',
                                  registration['manifests'][name]))['entries'] for name in ('chains', 'field'))
    require(chains.keys() == all_keys and fields.keys() == eligible, 'registered source feature matrices')

    calculated = read(OUT / 'calculated.json')
    index = read(checked(CACHE / 'index.json', calculated['index']))
    require(calculated['index'] == report['index'] and calculated['attempts'] == len(all_keys)
            and report['matrix'].keys() == report['coverage'].keys() == LABELS.keys()
            and index['keys'].keys() == all_keys
            and {folder.name for folder in (CACHE / 'keys').iterdir() if folder.is_dir()} == all_keys,
            'feature result or attempt inventory')
    has_t, status = set(), Counter()
    for key, checksum in index['keys'].items():
        folder = CACHE / 'keys' / key
        receipt = read(checked(folder / 'done.json', checksum))
        claim = read(checked(folder / 'claim.json', receipt['claim']))
        with_geometry = key in eligible
        with_audit = key in sensitivity_keys
        expected_field = fields[key]['receipt'] if with_geometry else None
        expected_status = 'ok' if with_geometry else 'no_C0'
        require(receipt['key'] == claim['key'] == key and claim['pid'] == receipt['pid']
                and claim['time'] == receipt['start']
                and jobs['features']['time'] <= claim['time'] <= receipt['time'] <= jobs['features']['end_time']
                and chains[key]['available'] is with_geometry and claim['chain'] == chains[key]['sha256']
                and claim['field'] == expected_field and claim['audit'] is with_audit
                and receipt['status'] == expected_status, f'{key}: feature claim or source identity')
        winding = receipt['W']
        require(type(winding['distinguishable']) is bool and type(winding['tau_constant']) is bool,
                f'{key}: periodic winding diagnostics')
        t, mesh, sensitivity = receipt['T'], receipt['mesh'], receipt['sensitivity']
        require(isinstance(sensitivity, dict) and
                sensitivity.keys() == ({'refine', 'rotate', 'probe'} if with_audit else set()) and
                all(isinstance(value, dict) for value in sensitivity.values()),
                f'{key}: preregistered sensitivity sample')
        if with_audit:
            checked(folder / 'audit_mesh.npz', receipt['check']['mesh_sha'])
        if with_geometry:
            require(isinstance(t, dict) and isinstance(mesh, dict) and type(t['empty_reference']) is bool
                    and type(t['reference_area']) in (float, int) and isfinite(t['reference_area'])
                    and t['reference_area'] >= 0 and t['empty_reference'] is (t['reference_area'] == 0),
                    f'{key}: H0 reference area or mask')
            if not t['empty_reference']:
                has_t.add(key)
        else:
            require(t is None and mesh is None, f'{key}: reference geometry for missing C0')
        checked(folder / 'features.npz', receipt['sha256'])
        status[expected_status] += 1
    require(dict(status) == index['status'] == report['status'] == {'ok': 3646, 'no_C0': 8},
            'feature completion statuses')
    for task, (rows, _) in cohort.items():
        keys = [row['sample_key'] for row in rows]
        masks = dict(rows=len(keys), has_T=sum(key in has_t for key in keys),
                     has_ph=sum(key in eligible for key in keys),
                     has_surface=sum(key in old_available for key in keys))
        compare(masks, report['coverage'][task], f'{task}: feature masks')
        compare({key: masks[key] for key in ('rows', 'has_ph', 'has_surface')}, old_coverage[task],
                f'{task}: matched CONTACTPH surface and C0 masks')
        checked(CACHE / f'{task}.npz', report['matrix'][task])
    return dict(**counts, usable_T=len(has_t), feature_manifest=marker['sha256'], contact_features=CONTACT_SHA)


def audit_unit(mode, uid, info, registration_sha, features_sha, seal, job):
    directory = OUT / mode / uid
    receipt = read(directory / 'complete.json')
    claim = read(checked(directory / 'claim.json', receipt['claim']))
    role = 'train' if mode == 'solve' else 'test'
    identity = dict(uid=uid, registration=registration_sha, input=canonical_sha(info))
    require(receipt['identity'] == identity and all(claim[key] == value for key, value in identity.items())
            and claim['indices'] == info[role] and claim['role'] == role and receipt['mode'] == mode
            and claim['pid'] == job['pid'] and claim['uuid'] == job['uuid'] and claim['features'] == features_sha
            and claim['seal'] == (seal['sha256'] if mode == 'test' else None)
            and job['time'] <= claim['time'] <= receipt['time_started'] <= receipt['time'] <= job['end_time']
            and receipt['rows'] == len(info[role]) and receipt['arms'].keys() == ARM_SET,
            f'{mode}/{uid}: claim, provenance or completion')
    calls = read_lines(directory / 'calls.jsonl')
    require([call['arm'] for call in calls] == list(ARMS) and
            all(call['mode'] == mode and claim['time'] <= call['time'] <= receipt['time'] for call in calls) and
            [call['time'] for call in calls] == sorted(call['time'] for call in calls),
            f'{mode}/{uid}: missing, repeated or out-of-order call')
    require({item.name for item in directory.iterdir() if item.is_dir()} == ARM_SET,
            f'{mode}/{uid}: arm directories')
    return receipt


def audit_predictions(registration, registration_sha, frozen, seal, features_sha, jobs, metrics, cohort):
    """Bind all fold predictions to registered rows and recompute the fold metrics."""
    require(seal['plan'] == frozen['plan'] == PLAN
            and seal['registration'] == frozen['registration'] == registration_sha
            and frozen['features'] == features_sha and frozen['contact_sha'] == CONTACT_SHA
            and frozen['prereg'] == PREREG_SHA
            and (seal['folds'], seal['rows']) == (FOLDS_TOTAL, ROWS_TOTAL)
            and frozen['units'].keys() == registration['units'].keys() == GRID.keys()
            and jobs['seal']['time'] <= frozen['time'] <= seal['time'] <= jobs['seal']['end_time'],
            'global freeze source, clock or grid')
    require(metrics.keys() == ARM_SET and all(values.keys() == GRID.keys() for values in metrics.values()),
            'recorded fold inventory')
    for mode in ('solve', 'test'):
        require({item.name for item in (OUT / mode).iterdir() if item.is_dir()} == GRID.keys(),
                f'{mode}: missing or extraneous unit')
    scores, predictions = {arm: {} for arm in ARMS}, {arm: {} for arm in ARMS}
    optimizer = {'0': 0, '1': 0}
    for uid, unit in GRID.items():
        info = registration['units'][uid]
        entry = frozen['units'][uid]
        fit = audit_unit('solve', uid, info, registration_sha, features_sha, seal, jobs[f'solve-{uid}'])
        test = audit_unit('test', uid, info, registration_sha, features_sha, seal, jobs[f'test-{uid}'])
        rows, _ = cohort[unit[2]]
        train_keys = [rows[index]['sample_key'] for index in info['train']]
        require(fit['pilot'] == sorted(range(len(train_keys)), key=train_keys.__getitem__)[:512]
                and entry['input'] == canonical_sha(info) and entry['test'] == info['test']
                and entry['test_keys'] == info['test_keys'] and entry['centers'] == fit['centers']
                and entry['sha'].keys() == ARM_SET, f'{uid}: frozen rows, pilot or centers')
        checked(OUT / 'solve' / uid / 'centers.pt', entry['centers'])
        for arm in ARMS:
            model_sha = entry['sha'][arm]
            require(model_sha == fit['arms'][arm]['sha'] == test['arms'][arm]['model'],
                    f'{uid}/{arm}: model SHA provenance')
            state = fit['arms'][arm]['fit']
            audit_estimator(state, fit, arm, features_sha)
            optimizer[str(state['status'])] += 1
            checked(OUT / 'solve' / uid / arm / 'best.pt', model_sha)
            path = OUT / 'test' / uid / arm / 'predictions.csv'
            observed, estimates = score_prediction(path, test['arms'][arm]['sha'], arm, unit, info['test'], rows)
            compare(observed, metrics[arm][uid], f'metrics/{arm}/{uid}')
            scores[arm][uid], predictions[arm][uid] = observed, estimates
    require(optimizer == frozen['optimizer'] and sum(optimizer.values()) == FOLDS_TOTAL,
            'frozen optimizer counts')
    total_rows, missing_rows = 0, 0
    for arm, folds in scores.items():
        rows = sum(score['rows'] for score in folds.values())
        missing = sum(score['geometry_missing'] for score in folds.values())
        require((rows, missing) == (ROWS_PER_ARM, MISSING_PER_ARM), f'{arm}: coverage')
        cells = defaultdict(Counter)
        for uid, score in folds.items():
            cells[GRID[uid][:2]].update(rows=score['rows'], missing=score['geometry_missing'])
        require(len(cells) == 6 and all((cell['rows'], cell['missing']) == (5875, 15) for cell in cells.values()),
                f'{arm}: per-cell coverage')
        total_rows += rows
        missing_rows += missing
    require((total_rows, missing_rows) == (ROWS_TOTAL, MISSING_TOTAL), 'formal prediction coverage')
    return scores, predictions, optimizer


def factorial_effects(arms):
    """Compute conditional factorial differences averaged over unselected factors."""
    data = {}
    labels = [f'{pt}/{ft}' for pt, ft in product(PT, FT)]
    for size in range(1, len(FACTORS) + 1):
        for selected in combinations(range(len(FACTORS)), size):
            name = ''.join(FACTORS[index] for index in selected)
            signs = {arm: (-1) ** sum(arm[index + 1] == '0' for index in selected) for arm in FACTORIAL}
            denominator = 2 ** (len(FACTORS) - size)
            cells = {label: fsum(signs[arm] * arms[arm]['cells'][label]['macro'] for arm in FACTORIAL)
                     / denominator for label in labels}
            by_task = {task: fmean(fsum(signs[arm] * arms[arm]['cells'][label]['tasks'][task]['mean']
                                        for arm in FACTORIAL) / denominator for label in labels)
                       for task in LABELS}
            mean = fmean(cells.values())
            compare(mean, fmean(by_task.values()), f'{name}: factorial task identity')
            data[name] = dict(mean=mean, cells=cells, by_task=by_task,
                              no_xc=fmean(value for task, value in by_task.items() if task != 'xc'))
    return data


def audit_summary(summary, scores, predictions, cohort):
    require(summary['arms'].keys() == ARM_SET and summary['pairs'].keys() == set(PAIRS),
            'summary arms or contrasts')
    reference = paper_reference()
    arms = {}
    for arm, folds in scores.items():
        observed = summary['arms'][arm]
        statistics = summarize(folds)
        compare(statistics, observed, f'arms/{arm}')
        audit_paper(statistics, reference, observed['paper'])
        terms = {}
        for task, fold in product(LABELS, FOLDS):
            rows, roles = cohort[task]
            truth = [rows[index]['label'] for index in sorted(roles[fold]) if roles[fold][index] == 'test']
            values = [predictions[arm][f'{pt}-{ft}-{task}-{fold}'] for pt, ft in product(PT, FT)]
            terms[f'{task}/{fold}'] = variance_terms(values, truth)
        require(observed['error_folds'].keys() == terms.keys(), f'{arm}: error decomposition fold grid')
        average = {key: fmean(values[key] for values in terms.values()) for key in next(iter(terms.values()))}
        compare(terms, observed['error_folds'], f'arms/{arm}/error_folds')
        compare(average, observed['errors'], f'arms/{arm}/errors')
        compare(1 - statistics['mean'], average['common'] + average['V'], f'arms/{arm}/SST identity')
        compare(average['V'], average['first'] + average['second'] + average['interaction'],
                f'arms/{arm}/seed decomposition')
        arms[arm] = dict(**statistics, errors=average)

    primary_delta = None
    main_gain = None
    for name in PAIRS:
        left, right = (arms[arm] for arm in name.split('-'))
        pair = paired(left, right)
        pair.update(delta_E=left['errors']['common'] - right['errors']['common'],
                    delta_V=left['errors']['V'] - right['errors']['V'])
        compare(pair, summary['pairs'][name], f'pairs/{name}')
        compare(-pair['mean'], pair['delta_E'] + pair['delta_V'], f'pairs/{name}/SST identity')
        if name == MAIN_PAIR:
            primary_delta, main_gain = pair['mean'], pair['gain_evidence']

    effects = factorial_effects(arms)
    require(effects.keys() == summary['effects'].keys(), 'incomplete factorial effect inventory')
    for effect, expected in effects.items():
        recorded = summary['effects'][effect]
        require(expected['cells'].keys() == recorded['cells'].keys()
                and expected['by_task'].keys() == recorded['by_task'].keys(),
                f'{effect}: incomplete factorial cells or tasks')
    compare(effects, summary['effects'], 'factorial effects')

    old = read(checked(PARENT / 'summary.json', PARENT_SUMMARY_SHA))
    require(old['formal_test'] == 'COMPLETE' and old['plan'] == PARENT_PLAN, 'historical D reference identity')
    main = arms[MAIN]
    gates = {name: main[name] for name in ('target_met', 'performance_pass', 'stability_pass')}
    gates['main_gain'] = main_gain
    compare(dict(**gates, folds=FOLDS_TOTAL, rows=ROWS_TOTAL, delta_D=main['mean'] - old['arms']['D']['macro']),
            summary, 'summary')
    return main['mean'], primary_delta, gates


def verify():
    marker = read(OUT / 'registered.json')
    registration_sha = marker['sha256']
    registration = read(checked(OUT / 'registration.json', registration_sha))
    start = read(OUT / 'start.json')
    jobs, events = schedule_snapshot()
    audit_contract(registration, start)
    schedule = audit_schedule(jobs, events, start)
    schedule.update(audit_admission(jobs))
    require(jobs['register']['time'] <= registration['time'] <= marker['time'] <= jobs['register']['end_time'],
            'registration receipt time')
    with ZipFile(checked(OUT / 'source.zip', start['sha'])) as archive:
        entries = archive.namelist()
        require(len(entries) == len(set(entries)), 'duplicate source snapshot file')
        for name, checksum in registration['code'].items():
            require(hashlib.sha256(archive.read(name)).hexdigest() == checksum, f'{name}: launch source snapshot SHA')

    cohort = audit_source(registration)
    feature_counts = audit_features(registration, jobs, cohort)
    features_sha = feature_counts['feature_manifest']
    seal = read(OUT / 'seal.json')
    frozen = read(checked(OUT / 'frozen.json', seal['sha256']))
    summary_path = OUT / 'summary.json'
    summary = read(summary_path)
    require(summary['plan'] == PLAN and summary['formal_test'] == 'COMPLETE' and summary['seal'] == seal
            and summary['features'] == features_sha, 'formal report provenance')
    when = datetime.fromisoformat(summary['utc']).timestamp()
    require(jobs['report']['time'] <= when <= jobs['report']['end_time'], 'formal report time')
    checked(ROOT / 'SOTA_RESULT.md', summary['paper_sha'])
    metrics = read(checked(OUT / 'metrics.json', summary['metrics']))
    scores, predictions, optimizer = audit_predictions(
        registration, registration_sha, frozen, seal, features_sha, jobs, metrics, cohort)
    macro, delta, gates = audit_summary(summary, scores, predictions, cohort)
    return dict(plan=PLAN, evidence='VERIFIED', registration=registration_sha, frozen=seal['sha256'],
                features=features_sha, metrics=summary['metrics'], summary=sha256(summary_path),
                folds=FOLDS_TOTAL, rows=ROWS_TOTAL, missing_3d_rows=MISSING_TOTAL,
                primary_macro=macro, primary_pair=MAIN_PAIR, primary_delta=delta,
                gates=gates, optimizer=optimizer, budget=dict(**schedule, features=feature_counts))


if __name__ == '__main__':
    print(json.dumps(verify(), allow_nan=False, sort_keys=True, separators=(',', ':')))
