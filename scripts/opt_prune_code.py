"""Find disposable source files from completed optimization studies."""

import fcntl
import hashlib
import json
from pathlib import Path
import re
import stat
import subprocess


ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = 'ua3d_optimization_20261124'
ITEMS = {f'{i:02d}' for i in range(1, 29)}

# These entry points finish after a study or its preflight. Keep data builders,
# formal diagnostics, the model registry and the PT checks called by the queue.
ONE_SHOT = {
    'run_path_degree_parallel.py': {'01'},
    'opt_check.py': {'06'},
    'opt_gate_check.py': {'07'},
    'opt_depth_check.py': {'20'},
    'opt_rank_check.py': {'21'},
    'opt_ft_loss_check.py': {'22', '23'},
    'opt_ema_check.py': {'24'},
    'opt_missing_check.py': {'25'},
    'opt_compact_check.py': {'26'},
    'opt_residual_check.py': {'27', '28'},
}
# These implementations have one registered owner and no shared production caller.
# Keep the modules used by 22/23, 27/28, or the cost-accounting tests.
EXCLUSIVE_MODELS = {
    'opt_fp_midpoint.py': '18',
    'opt_sampling.py': '19',
    'opt_rank.py': '21',
    'opt_ema.py': '24',
    'opt_missing.py': '25',
    'opt_missing_audit.py': '25',
    'opt_surface.py': '27',
}
PATH_DEGREE_SOURCES = {
    'run_path_degree_parallel.py', 'run_path_degree.py', 'path_degree_fold.py',
    'path_degree_model.py', 'native_path_model.py', 'path_degree_check.py',
    'prepare_path_degree.py',
}
PT_SOURCES = {
    'opt_pt_fit.py', 'opt_path_pretrain.py', 'opt_pt_paths.py', 'opt_pt_suite.py',
    'opt_pt_objectives.py', 'opt_pt_data.py', 'opt_window_align.py', 'opt_compact.py',
    'opt_io_guard.py',
}
PATH_DEGREE_HELPERS = {
    'handoff_controller2.py': 'controller2.exit',
    'monitor_controller1.py': 'monitor_controller1.exit',
}


def snapshot_lock_path():
    path = ROOT / 'results' / CAMPAIGN / 'source_snapshot.lock'
    if path.resolve() != path:
        raise ValueError(f'linked source snapshot lock: {path}')
    return path


def locations(item):
    study = 'ua3d_path_degree_20261124' if item == '01' else f'{CAMPAIGN}/{item}'
    return ROOT / 'results' / study / 'r1', ROOT / 'logs' / study / 'r1'


def read_json(path):
    return json.loads(path.read_text())


def completion(item):
    out, log = locations(item)
    try:
        audit = read_json(out / 'audit.json')
        result = read_json(out / 'results.json')
        status = read_json(out / 'status.json')
    except FileNotFoundError:
        return None
    receipts = [p for p in log.glob('controller*.exit')
                if re.fullmatch(r'controller\d+\.exit', p.name)]
    receipts.sort(key=lambda p: p.stat().st_mtime_ns)
    expected = 'UA3D-PATH-DEGREE-20261124-01' if item == '01' else f'UA3D-OPT-{item}-20261124'
    if (audit['exit'] != 0 or status.get('audit_exit') != 0 or status.get('running') != [] or
            result['plan'] != expected or not receipts or receipts[-1].read_text().strip() != '0'):
        return None
    try:
        frozen = read_json(out / 'frozen.json')
    except FileNotFoundError:
        return None
    if (frozen['plan'] != expected or frozen['primary'] != result['primary'] or
            status['test_done'] != len(frozen['units']) or
            status['test_done'] != 35 * len(result['formal'])):
        return None
    previous = receipts[-2].stat().st_mtime_ns if len(receipts) > 1 else 0
    finished = receipts[-1].stat().st_mtime_ns
    snapshots = []
    for path in (out / 'source_snapshot').glob('*'):
        match = re.fullmatch(r'(?:parallel|controller)_(\d+)', path.name)
        if match and previous < int(match[1]) < finished and path.resolve() == path:
            snapshots.append(path)
    snapshot = snapshots[0] if len(snapshots) == 1 else None
    return out, result['formal'], snapshot


def regular(path):
    # Do not follow symlinks in either the candidate or any parent directory.
    if path.resolve() != path:
        return False
    try:
        mode = path.lstat()
    except FileNotFoundError:
        return False
    return stat.S_ISREG(mode.st_mode) and mode.st_nlink == 1


def same_source(copy, source):
    return regular(copy) and regular(source) and copy.read_bytes() == source.read_bytes()


def terminal_helpers(out):
    _, log = locations('01')
    return {out / name for name, receipt in PATH_DEGREE_HELPERS.items()
            if regular(out / name) and (log / receipt).is_file()
            and (log / receipt).read_text().strip() == '0'
            and (out / name).stat().st_mtime_ns < (log / receipt).stat().st_mtime_ns}


def pt_copies(out, kept):
    ledger = out / 'pt_jobs.json'
    if not ledger.is_file():
        return
    for arm, job in read_json(ledger)['successful'].items():
        if arm in kept or job['exit'] != 0 or job['arm'] != arm:
            continue
        folder = Path(job['folder'])
        if folder.parent != out / 'pretrain' / arm or not re.fullmatch(r'attempt\d+', folder.name):
            continue
        for name in PT_SOURCES:
            yield folder / name


def source_fingerprint(path):
    if regular(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()


def exclusive_sources(item, snapshot, existing):
    names = {name for name, owner in EXCLUSIVE_MODELS.items() if owner == item}
    names.update(name for name, owners in ONE_SHOT.items() if owners == {item})
    recorded = {name: digest for name, digest in existing.items()
                if name in names and re.fullmatch('[0-9a-f]{64}', digest)}
    for name in sorted(names):
        digest = source_fingerprint(snapshot / name) if snapshot is not None else None
        if digest is not None:
            if name in recorded and recorded[name] != digest:
                raise ValueError(f'distinct exclusive source: {snapshot / name}')
            recorded[name] = digest
    return recorded


def exclusive_copies(item, sources, report):
    candidates = {}
    for other in sorted(ITEMS - {item}):
        out, _ = locations(other)
        snapshots = out / 'source_snapshot'
        if not snapshots.is_dir():
            continue
        matches = {}
        for name, digest in sources.items():
            for path in snapshots.glob(f'parallel_*/{name}'):
                if source_fingerprint(path) == digest:
                    matches[path] = digest
                else:
                    report['skipped'][str(path.relative_to(ROOT))] = 'distinct source copy'
        if not matches:
            continue
        status_path = out / 'status.json'
        status = read_json(status_path) if status_path.is_file() else {}
        if status.get('status') != 'FORMAL_COMPLETE_REVIEW_PENDING' or status.get('running'):
            report['skipped'].update({str(path.relative_to(ROOT)): 'active snapshot copy, retry after closeout'
                                      for path in matches})
            continue
        candidates.update(matches)
    return candidates


def cleanup(item, kept_arms, apply=False, *, remove_worktree=True, exclusive=False, prune_snapshots=False,
            fingerprints=None, record_sources=None):
    """Remove unused copies before worktree sources when called in two passes."""
    if item not in ITEMS:
        raise ValueError(f'unknown optimization item {item!r}')
    kept = set(kept_arms)
    report = dict(item=item, candidates=[], skipped={}, removed=[])
    if fingerprints:
        report['source_fingerprints'] = dict(fingerprints)
    done = completion(item)
    if done is None:
        report['skipped'][item] = 'formal audit and controller exit are incomplete'
        return report
    out, formal, snapshot = done
    if not kept <= formal.keys():
        raise ValueError(f'unknown retained arms for {item}: {sorted(kept - formal.keys())}')

    copies = list(pt_copies(out, kept))
    worktree = {}
    if snapshot is not None:
        for path in sorted(snapshot.glob('*.py')):
            source = ROOT / 'scripts' / path.name
            owners = ONE_SHOT.get(path.name, set())
            if exclusive and EXCLUSIVE_MODELS.get(path.name) == item:
                owners = {item}
            owner = max(owners) if owners else None
            campaign_source = path.name.startswith('opt_') and not path.name.startswith('opt_base_retrain')
            archived_source = path.name in PATH_DEGREE_SOURCES if item == '01' else campaign_source
            if item == owner and (not remove_worktree or not all(completion(other) for other in owners - {item})):
                continue
            if owners or ((not kept or prune_snapshots) and archived_source):
                copies.append(path)
            if item == owner:
                if same_source(path, source):
                    worktree[source] = path
                elif source.exists():
                    report['skipped'][str(source.relative_to(ROOT))] = 'differs from the successful snapshot'

    # The same short lock protects the controller's glob and source copies.
    with snapshot_lock_path().open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            report['skipped'][item] = 'source snapshot lock held, retry'
            return report

        candidates = {source: copy for source, copy in worktree.items()}
        candidates.update({path: ROOT / 'scripts' / path.name for path in copies
                           if same_source(path, ROOT / 'scripts' / path.name)})
        if exclusive and remove_worktree:
            sources = exclusive_sources(item, snapshot, fingerprints or {})
            report['source_fingerprints'] = sources
            if apply and sources and record_sources is not None:
                record_sources(sources)
            candidates.update(exclusive_copies(item, sources, report))
            for name, digest in sources.items():
                source = ROOT / 'scripts' / name
                if source_fingerprint(source) == digest:
                    candidates[source] = digest
                if snapshot is not None:
                    original = snapshot / name
                    if source_fingerprint(original) == digest:
                        candidates[original] = digest
                for cache in (source.parent / '__pycache__').glob(f'{source.stem}.cpython-*.pyc'):
                    if regular(cache):
                        candidates[cache] = None
        if item == '01':
            candidates.update(dict.fromkeys(terminal_helpers(out)))
        if not candidates:
            return report
        paths = {path: str(path.relative_to(ROOT)) for path in candidates}
        tracked = subprocess.run(['git', 'ls-files', '-z', '--', *paths.values()], cwd=ROOT,
                                 capture_output=True, text=True, check=True).stdout.split('\0')
        selected = {path: source for path, source in candidates.items() if paths[path] not in tracked}
        for path in candidates.keys() - selected.keys():
            report['skipped'][paths[path]] = 'tracked by git'
        report['candidates'] = sorted(paths[path] for path in selected)
        if apply:
            # Compare both sides before removing either, since a preflight source
            # and its matching copy may be in the same batch.
            helpers = terminal_helpers(out) if item == '01' else set()
            verified = {path for path, source in selected.items()
                        if path in helpers or (source is None and regular(path)) or
                        (isinstance(source, str) and source_fingerprint(path) == source) or
                        (isinstance(source, Path) and same_source(path, source))}
            for path in verified:
                path.unlink()
                report['removed'].append(paths[path])
            for path in selected.keys() - verified:
                report['skipped'].setdefault(paths[path], 'source changed during cleanup')
            report['removed'].sort()
    return report
