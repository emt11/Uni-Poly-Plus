"""Recover the certified prefix and rebuild only the missing item-13 PT inputs."""
from collections import Counter
import json
import pickle
import shutil
import time

import lmdb

from scripts.opt_prepare_pt import SOURCE, headroom
from scripts.opt_pt_sidecache import materialize
from scripts.opt_recut_cache import OUT, worker
from scripts.periodic_opt_views import make_views
from scripts.run_ua3d_base_ptmid_r1 import write


def verify_previous_trigger(attempt, keys, rows):
    from scripts import opt_recut_cache
    problem = 160789
    problem_key = keys[problem].tobytes()
    problem_row = int(rows[problem])
    if problem_row != 169446 or problem_key.hex() != '103d2a80996a7799ed63c91d8dbeb2bdf6226b448ed89028a398a3c604c7256b':
        raise ValueError('incident identity')
    recovered = pickle.loads(worker([(problem_key,problem_row)])[0][1])
    try:
        make_views(recovered['smiles'])
    except ValueError as exc:
        if str(exc) != 'reverse serialization changed chemistry':
            raise
    else:
        raise ValueError('original failure did not reproduce')
    opt_recut_cache._reader.close()
    opt_recut_cache._reader = None
    opt_recut_cache._reads = 0
    write(attempt/'trigger.json',dict(row=problem_row,key=problem_key.hex(),smiles=recovered['smiles'],
          repaired_reason=recovered['reason'],available=recovered['available'],old_error='reverse serialization changed chemistry'))
    return problem_row


def qualified_prefix(pending, attempt, keys, rows, *, after_reboot=False, after_mapping=False):
    from scripts import periodic_opt_views

    for source in (__file__, periodic_opt_views.__file__):
        shutil.copy2(source, attempt)
    if pending.exists():
        raise FileExistsError(pending)
    if after_mapping:
        original = OUT/'views_recovery3.pending'
        incident = OUT/'views_attempt_1795855975605853400'
        expected = Counter(json.loads((incident/'carry.json').read_text())['categories'])
        expected.update(json.loads((incident/'workers.json').read_text())['rows_by_category'])
        shutil.copy2(OUT/'views_progress.json', attempt/'previous_progress.json')
        problem = 906380
        key, problem_row = keys[problem].tobytes(), int(rows[problem])
        if problem_row != 954982 or key.hex() != '39dbdd328a7401d4b53bab1447ac295caaa925a7fa2c370ee5cfcb95e24f4d8c':
            raise ValueError('alternate mapping incident identity')
        fixed = pickle.loads(worker([(key, problem_row)])[0][1])
        if fixed['available'] or fixed['reason'] != 'candidate_canonical_mapping_unsupported':
            raise ValueError('unsupported alternate should retain the renumber-only row')
        write(attempt/'trigger.json',dict(row=problem_row,key=key.hex(),smiles=fixed['smiles'],
              repaired_reason=fixed['reason'],available=False,old_error='no validated graph isomorphism'))
    else:
        original = OUT/('views_recovery2.pending' if after_reboot else 'views.pending')
        incident = OUT/'views_attempt_1795516293599909116'
        expected = json.loads((incident/'workers.json').read_text())['rows_by_category']
        problem_row = verify_previous_trigger(attempt,keys,rows)

    counts = Counter()
    checked = Counter()
    # Validate physical keys against the registered order and canonical identities
    # in the immutable source manifest. Copy verbatim, with bounded write transactions.
    with lmdb.open(str(original),readonly=True,lock=False,create=False) as src, \
         lmdb.open(str(pending),map_size=96*2**30,max_readers=128) as dst, \
         (SOURCE/'records.jsonl').open() as raw, src.begin() as source_tx:
        target = src.stat()['entries']
        if after_reboot:
            saved=json.loads((OUT.parent.parent/'incident_20261124_1140/13_views_progress.json').read_text())
            if not saved['written']<=target<=len(keys):
                raise ValueError('post-reboot physical count disagrees with last committed progress')
        elif target != sum(expected.values()):
            raise ValueError('source counts differ from preserved attempt')
        copied = 0
        manifest = (json.loads(line) for line in raw)
        record = next(manifest)
        for first in range(0,len(rows),256):
            while not headroom():
                time.sleep(5)
            with dst.begin(write=True) as tx:
                for idx in range(first,min(first+256,len(rows))):
                    key = keys[idx].tobytes()
                    payload = source_tx.get(key)
                    if payload is None:
                        continue
                    row = int(rows[idx])
                    while record['source_index'] < row:
                        record = next(manifest)
                    item = pickle.loads(payload)
                    if (record['source_index']!=row or record['sample_key']!=key.hex()
                        or record['pretrain_role']!='train' or item['key']!=key or item['row']!=row
                        or item['smiles']!=record['normalized_smiles']):
                        raise ValueError(f'carried row identity {row}')
                    reason = item['reason']
                    if reason not in ('verified','no_eligible_recut','candidate_failed_periodic_equivalence') or (reason=='verified')!=item['available']:
                        raise ValueError(f'carried row reason {row}')
                    if checked[reason]<64:
                        new = make_views(item['smiles'],recut_only=True).get('recut')
                        if (not after_mapping and make_views(item['smiles']).get('recut')!=new) or (item['available'] and
                             (new is None or item['alternate']!=new[0] or list(item['order'])!=new[1])):
                            raise ValueError(f'old/new recut differs at row {row}')
                        checked[reason]+=1
                    if not tx.put(key,payload,overwrite=False):
                        raise ValueError('duplicate carried key')
                    counts[reason]+=1
                    copied+=1
            if copied==target:
                break
        if sum(counts.values())!=target or dst.stat()['entries']!=target or (not after_reboot and counts!=Counter(expected)):
            raise ValueError('incomplete carry')
        dst.sync()
    write(attempt/'carry.json',dict(source=str(original),copy=str(pending),source_rows_verified=copied,
          categories=counts,old_new_recut_checks=checked,trigger_row=problem_row))
    return counts


if __name__=='__main__':
    import argparse
    from functools import partial
    import scripts.opt_recut_cache as cache
    parser=argparse.ArgumentParser()
    recovery=parser.add_mutually_exclusive_group()
    recovery.add_argument('--after-reboot',action='store_true')
    recovery.add_argument('--after-mapping',action='store_true')
    args=parser.parse_args()
    revision='4' if args.after_mapping else ('3' if args.after_reboot else '2')
    materialize(OUT,'views',worker,cache.__file__,96,
                pending=OUT/f'views_recovery{revision}.pending',
                carry=partial(qualified_prefix,after_reboot=args.after_reboot,after_mapping=args.after_mapping),
                workers=1 if args.after_reboot or args.after_mapping else 3)
