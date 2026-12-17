"""Registered compact PT adapter, historical imports and cost accounting."""
import json
import math
from pathlib import Path

from src.modules.compact_attention import WIDTH, Block, CompactFT, EdgeAttention, WidthEncoder
from scripts.opt_pt_objectives import Objective
from scripts.periodic_opt_device import attempt_gpu
from scripts.run_ua3d_base_ptmid_r1 import read, write


class CompactPT(WidthEncoder,Objective):
    def __init__(self,initial,arm,*,restoration_weight=None):
        super().__init__('26',arm,initial)
        self.compact(arm,initial['state_dict'])
        if restoration_weight is not None:
            self.add_restoration(WIDTH, restoration_weight)


def attempt_interval(job):
    path = Path(job['folder']) / 'consumption.json'
    if path.is_file():
        state = read(path)
        if state.get('started') is not None and state.get('ended') is not None:
            return dict(source='worker_consumption', start=state['started'], end=state['ended'])
    if job.get('end') is not None:
        return dict(source='controller_ledger_bound', start=job['start'], end=job['end'])
    return None


def queue_cost_context(costs, job, attempts):
    started = costs.get('inference_started_at')
    ended = costs.get('inference_ended_at')
    if started is None and ended is None:
        interval = attempt_interval(job)
    elif started is None or ended is None or not (math.isfinite(started) and math.isfinite(ended) and 0 < started < ended):
        raise ValueError('invalid measured inference interval')
    else:
        interval = dict(source='measured_inference', start=started, end=ended)
    measured = interval is not None and interval['source'] == 'measured_inference'
    physical_gpu = attempt_gpu(job)
    identity = (job['phase'], job['key'], job['attempt'])
    overlapping, unknown = [], []
    for peer, peer_interval in attempts:
        peer_identity = (peer['phase'], peer['key'], peer['attempt'])
        if peer_identity == identity or attempt_gpu(peer) != physical_gpu:
            continue
        record = dict(zip(('phase', 'key', 'attempt'), peer_identity))
        if peer_interval is None or interval is None:
            if interval is None or peer['start'] < interval['end']:
                unknown.append(record)
            continue
        seconds = min(interval['end'], peer_interval['end']) - max(interval['start'], peer_interval['start'])
        if seconds <= 0:
            continue
        record['interval'] = peer_interval
        if measured and peer_interval['source'] == 'worker_consumption':
            record['overlap_seconds'] = seconds
        else:
            record['overlap_upper_bound_seconds'] = seconds
        overlapping.append(record)
    return dict(scope='other_attempts_in_same_item_queue', physical_gpu=physical_gpu, clock='unix_seconds',
                interval=interval, measured_inference_interval=measured,
                overlapping_attempts=overlapping, unknown_intervals=unknown)


def audit_cost(formal,jobs,splits,out):
    attempts = [(job, attempt_interval(job)) for job in jobs['attempts']
                if job.get('launch_state') != 'NOT_STARTED']
    info={}
    for arm,data in formal.items():
        rows={}
        for task,entry in data['tasks'].items():
            for fold,split in enumerate(read(splits/(task+'.json'))['folds']):
                k=f'{arm}/{task}/{fold}'
                folder=Path(jobs['fit'][k]['folder'])
                history=[json.loads(s) for s in (folder/'history.jsonl').read_text().splitlines()]
                job=jobs['test'][k]
                costs=read(Path(job['folder'])/'cost.json')
                measurements=('inference_seconds','peak_allocated_bytes','rows','parameters')
                if costs['rows']!=len(split['test_indices']) or any(
                        not math.isfinite(costs[field]) or costs[field]<=0 for field in measurements):
                    raise ValueError('inference resource inventory')
                rows[f'{task}/{fold}']=dict(train_rows=len(split['train_indices']),r2=entry['folds'][fold],
                         head=history[0]['groups'],joint=history[10]['groups'],**costs,
                         queue_context=queue_cost_context(costs, job, attempts))
        info[arm]=rows
    write(out/'capacity_and_cost.json',info)
