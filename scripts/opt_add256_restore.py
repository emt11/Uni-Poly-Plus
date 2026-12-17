"""Run the matched ADD256 geometry restoration experiment."""

import argparse
import fcntl
import json
import multiprocessing as mp
from pathlib import Path
import shutil
import time

import torch

from scripts import opt_pt_suite as pt
from scripts.opt_add256_scratch import ORIGINAL, call, digest
from scripts.opt_base_retrain_queue import admissible, resource_sample
from scripts.opt_registry import CACHE, LOG, OUT, PLAN, ROOT, SOURCE, SPLITS, TASKS, ADD256_RESTORE
from scripts.periodic_opt_device import PHYSICAL_GPUS, UUIDS
from scripts.run_ua3d_base_ptmid_r1 import read, write
from src.dataset.ua3m_paperfuse import pt_batch
from src.training.glt_dual_runtime import require_tmux
from src.training.ua3m_paperfuse import window_objective


def same_values(a, b):
    if a.keys() != b.keys():
        return False
    for key, left in a.items():
        right = b[key]
        if torch.is_tensor(left):
            if not torch.is_tensor(right) or left.dtype != right.dtype or not torch.equal(left, right):
                return False
        elif torch.is_tensor(right) or left != right:
            return False
    return True


def check_interface():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        raise ValueError('the registered interface check runs on CPU')
    initial = torch.load(pt.INITIAL, map_location='cpu', weights_only=False, mmap=True)
    if initial['step'] != 0 or 'optimizer' in initial:
        raise ValueError('expected an untrained step-zero source')

    models = {arm: pt.initial_model(initial, arm) for arm in pt.PT_ARMS}
    zero, restore = (models[arm].state_dict() for arm in pt.PT_ARMS)
    if not same_values(zero, restore):
        raise ValueError('the two arms have different starting tensors')
    weights = {arm: model.weights() for arm, model in models.items()}
    control, candidate = (weights[arm] for arm in pt.PT_ARMS)
    differences = {key: (control[key], candidate[key]) for key in control if control[key] != candidate[key]}
    if differences != {'restore_length': (0., .05), 'restore_angle': (0., .05)}:
        raise ValueError('the arms differ beyond the two restoration loss weights')

    trace = labels = sums = counts = None
    results = {}
    for arm, model in models.items():
        prepared = mp.get_context('spawn').Value('q', 0)
        dataset = pt.dataset(arm, prepared, OUT)
        try:
            packet = dataset[0]
        finally:
            if dataset.env is not None:
                dataset.env.close()
        batch = pt_batch(packet.data, packet.labels)
        if prepared.value != 168 or packet.trace['micro_index'] != 0:
            raise ValueError('wrong registered PT microbatch')
        if trace is not None and (packet.trace != trace or not same_values(packet.labels, labels)):
            raise ValueError('the paired arms received different microbatch targets')
        trace, labels = packet.trace, packet.labels
        ids, pairs = labels['distance_ids'], labels['angle_pairs']
        bonds = batch.two_d.bond_batch
        if not (ids.numel() and pairs.numel()
                and ids.min() >= 0 and pairs.min() >= 0 and ids.max() < len(bonds) and pairs.max() < len(bonds)
                and torch.equal(bonds[pairs[:, 0]], bonds[pairs[:, 1]])):
            raise ValueError('restoration targets do not map to registered physical bonds')
        expected_counts = model.target_counts(batch, labels)
        result = model.pretrain_result(batch, labels)
        if not same_values(expected_counts, result['counts']):
            raise ValueError('restoration target denominator mismatch')
        if sums is not None and (not same_values(sums, result['sums']) or not same_values(counts, result['counts'])):
            raise ValueError('the identical starting weights produced different unweighted losses')
        sums = {key: tensor.detach() for key, tensor in result['sums'].items()}
        counts = result['counts']
        loss = window_objective(result, weights[arm], counts)
        gradients = torch.autograd.grad(loss, (model.restore_length[0].weight, model.restore_angle[0].weight))
        norms = [float(torch.linalg.vector_norm(grad)) for grad in gradients]
        if not torch.isfinite(loss) or not all(torch.isfinite(grad).all() for grad in gradients):
            raise FloatingPointError('nonfinite restoration probe')
        if (arm == 'RESTORE' and min(norms) <= 0) or (arm == 'ZERO' and max(norms) != 0):
            raise ValueError('restoration gradient inconsistent with arm treatment')
        results[arm] = dict(loss=float(loss.detach()), auxiliary_gradient_norm=norms,
                            targets={'length': len(ids), 'angle': len(pairs)})

    write(OUT/'pt_interface.json', dict(passed=True, stage='before PT', time=time.time(),
          initial_tensor_count=len(zero), optimizer_updates=0, cpu_presentations=336,
          initial_sha256=digest(pt.INITIAL), weights=weights, probe=results))


def validate_endpoint(arm, folder, job):
    state = read(folder/'consumption.json')
    config = read(folder/'config.json')
    devices = list(PHYSICAL_GPUS)
    uuids = [UUIDS[str(card)] for card in devices]
    expected = ('COMPLETE', devices, uuids, 10000, 10000, 10080000, 10080000, 60000)
    fields = ('status','physical_gpus','gpu_uuids','attempted_updates','completed_updates',
              'presentations','prepared_presentations','microbatches')
    if (tuple(state[field] for field in fields) != expected or job['exit'] != 0
            or job['physical_gpus'] != devices or job['gpu_uuids'] != uuids
            or config['plan'] != PLAN or config['arm'] != arm
            or Path(config['source_step0']) != pt.INITIAL or config['seed'] != 42
            or config['pt_execution'] != pt.RESTORE_EXECUTION or config['logical_replicas'] != 4
            or config['restoration_weight'] != pt.RESTORATION_WEIGHTS[arm]):
        raise ValueError(f'incomplete or mismatched PT arm: {arm}')
    checkpoint = folder/'step10000.pt'
    return dict(checkpoint=str(checkpoint), sha256=digest(checkpoint),
                source_order_sha256=state['source_order_sha256'],
                restoration_weight=config['restoration_weight'], start=job['start'],
                end=job['end'], exit=job['exit'], receipt=job['receipt'],
                execution=config['pt_execution'], physical_gpus=devices, gpu_uuids=uuids)


def seal_pair(folders, arms):
    zero, restore = (torch.load(folders[arm]/'step0.pt', map_location='cpu', weights_only=False, mmap=True)
                     for arm in pt.PT_ARMS)
    if (not same_values(zero['state_dict'], restore['state_dict'])
            or not same_values(zero['ft_fusion_state'], restore['ft_fusion_state'])
            or len({record['source_order_sha256'] for record in arms.values()}) != 1):
        raise ValueError('production step-zero state or ordered structure stream mismatched')

    keys = tuple(f'restore_{target}_{level}_n' for target in ('length','angle') for level in ('small','large'))
    with (folders['ZERO']/'history.jsonl').open() as control, (folders['RESTORE']/'history.jsonl').open() as candidate:
        steps=0
        for steps, (a,b) in enumerate(zip(control,candidate,strict=True), start=1):
            x,y = json.loads(a), json.loads(b)
            if (x['step'] != steps or y['step'] != steps or x['lr'] != y['lr'] or x['stream'] != y['stream']
                    or any(x['diagnostics'][key] != y['diagnostics'][key] for key in keys)):
                raise ValueError(f'production paired schedule or restoration coverage differed at step {steps}')
        if steps != 10000:
            raise ValueError('incomplete production PT history')

    write(OUT/'pt_frozen.json', dict(plan=PLAN, time=time.time(), attempted_updates=20000,
          completed_updates=20000, presentations=20160000, shared_step_zero=True,
          shared_order_and_target_coverage=True, arms=arms))


def main():
    require_tmux()
    devices = (0,1,2,3) if pt.ADD256_RESTORE_FOUR else (2,)
    if PHYSICAL_GPUS != devices:
        raise ValueError('ADD256 restoration PT placement differs from registration')
    uuids = [UUIDS[str(card)] for card in devices]
    reserve = (16 if pt.ADD256_RESTORE_FOUR else 12)*2**30
    pt_options = [] if pt.ADD256_RESTORE_FOUR else ['--serial-replicas']

    LOG.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'workflow.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'registration.md').exists():
            raise FileExistsError(OUT/'registration.md')
        original = read(ORIGINAL/'pretrain/ADD256/attempt1/config.json')
        if Path(original['source_step0']) != pt.INITIAL or not pt.ready():
            raise ValueError('registered step-zero or PT cache identity')
        files = [pt.INITIAL, CACHE/'metadata.json', CACHE/'rows.json']
        files.extend(pt.CACHE/name for name in ('metadata.json','keys.npy','source_rows.npy'))
        files.extend(SPLITS/f'{task}.json' for task in TASKS)
        files.extend(SOURCE/'initialization/R42_A/heads'/task/f'fold{fold}.pt' for task in TASKS for fold in range(5))
        files.extend(SOURCE/'finetune/R42_A'/task/f'fold{fold}'/'scaler.json' for task in TASKS for fold in range(5))
        write(OUT/'interface.json', dict(passed=True, time=time.time(), physical_gpus=devices,
              gpu_uuids=uuids, pt_execution=pt.RESTORE_EXECUTION, gpu_reserve_bytes=reserve,
              source_sha256={str(path):digest(path) for path in files}))
        shutil.copy2(ROOT/'CURRENT_PLAN.md',OUT/'registration.md')
        state = dict(status='RUNNING', phase='interface', physical_gpus=devices,
                     gpu_uuids=uuids, fit_done=0, test_done=0)
        write(OUT/'status.json', dict(state,time=time.time()))
        folders = {arm: OUT/'pretrain'/arm/'attempt1' for arm in pt.PT_ARMS}
        sealed = {}
        try:
            call('pt_interface','scripts.opt_add256_restore',['interface'],cuda=False)
            for arm,folder in folders.items():
                state.update(phase='pretrain',arm=arm,completed_pt=sorted(sealed))
                write(OUT/'status.json',dict(state,time=time.time()))
                sample = resource_sample(devices)
                while not admissible(sample, reserve, devices):
                    write(OUT/'status.json',dict(state,status='WAIT_RESOURCES',resources=sample,time=time.time()))
                    time.sleep(15)
                    sample = resource_sample(devices)
                write(OUT/'status.json',dict(state,resources=sample,time=time.time()))
                job = call(f'pretrain_{arm}', 'scripts.opt_pt_fit', [arm, str(folder), *pt_options],
                           cuda=True, pt_folder=folder, pt_resources=lambda: resource_sample(devices))
                sealed[arm] = validate_endpoint(arm,folder,job)
            seal_pair(folders,sealed)
        except SystemExit as exc:
            write(OUT/'status.json',dict(state,status='STOPPED_WORKER_FAILURE',exit=exc.code,time=time.time()))
            raise
        except Exception as exc:
            write(OUT/'status.json',dict(state,status='STOPPED_WORKFLOW_ERROR',reason=str(exc),time=time.time()))
            raise
        call('fold_controller','scripts.opt_controller',[],cuda=False)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',nargs='?',choices=('interface',))
    args=parser.parse_args()
    if not ADD256_RESTORE:
        raise RuntimeError('ADD256 restoration mode is required')
    if args.action == 'interface':
        check_interface()
    else:
        main()
