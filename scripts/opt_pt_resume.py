"""Restore item 17 MICRO168 from its registered midpoint after the host reboot."""

import ast
import hashlib
import json
import math
import random
import shutil

import numpy as np
import torch

from scripts.run_ua3d_base_ptmid_r1 import read
from src.modules.glt_dual import strict_module_state
from src.training.ua2d_p10k_nofp_align import pt_learning_rate


MIDPOINT = 5000
INHERITED = {
    'inherited_updates': MIDPOINT,
    'inherited_attempted_updates': MIDPOINT,
    'inherited_microbatches': MIDPOINT * 6,
    'inherited_presentations': MIDPOINT * 1008,
    'inherited_prepared_presentations': MIDPOINT * 1008,
}
CHECK_STEPS = 5
# Use the tolerance from opt_window_check.py's alignment gradient oracle.
ATOL, RTOL = 2e-6, 2e-5


def resolve_source(parent, folder, item, arm, output):
    registered = output / 'pretrain' / 'MICRO168'
    if ((item, arm) != ('17', 'MICRO168') or parent.resolve() != registered / 'attempt2'
            or folder.resolve() != registered / 'attempt3'):
        raise ValueError('only item 17 MICRO168 attempt2 -> attempt3 may resume')
    return registered / 'attempt2'


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def pt_io_contract(path):
    """Extract the PT throttling logic shared with the parent run."""
    constants = {'SAMPLE_SECONDS', 'HIGH_PRESSURE', 'LOW_PRESSURE', 'HIGH_SAMPLES', 'LOW_SAMPLES'}
    functions = {'io_full_avg10', 'PretrainingIO'}
    contract = {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in functions:
            contract[node.name] = ast.dump(node)
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in constants:
                contract[name] = ast.dump(node.value)
    if contract.keys() != constants | functions:
        raise ValueError(f'missing PT I/O throttling definitions: {path}')
    return contract


def read_history(path, stream_template):
    prefix = bytearray()
    reference = {}
    with path.open('rb') as source:
        for step in range(1, MIDPOINT + CHECK_STEPS + 1):
            line = source.readline()
            row = json.loads(line)
            expected_stream = dict(stream_template, counters=[6 * step] * 3)
            if (not line.endswith(b'\n') or row['step'] != step or row['stream'] != expected_stream
                    or row['lr'] != pt_learning_rate(step - 1) or row['counts'] != {}
                    or not all(math.isfinite(row[key]) for key in ('objective', 'grad_norm', 'seconds'))
                    or row['grad_norm'] < 0 or row['seconds'] < 0):
                raise ValueError(f'invalid parent history at step {step}')
            if step <= MIDPOINT:
                prefix.extend(line)
            else:
                reference[step] = row
    return prefix, reference


def validate_optimizer(optimizer, saved):
    expected = optimizer.state_dict()['param_groups'][0]
    expected['lr'] = pt_learning_rate(MIDPOINT - 1)
    if (set(saved) != {'param_groups', 'state'} or saved['param_groups'] != [expected]
            or set(saved['state']) != set(expected['params'])):
        raise ValueError('parent AdamW parameter groups or state coverage mismatch')
    for parameter, key in zip(optimizer.param_groups[0]['params'], expected['params'], strict=True):
        state = saved['state'][key]
        step = state['step']
        if (set(state) != {'step', 'exp_avg', 'exp_avg_sq'} or step.shape != torch.Size([])
                or step.dtype != torch.float32 or step.item() != MIDPOINT):
            raise ValueError(f'parent AdamW parameter {key} step/schema mismatch')
        for name in ('exp_avg', 'exp_avg_sq'):
            value = state[name]
            if (value.shape != parameter.shape or value.dtype != parameter.dtype
                    or not torch.isfinite(value).all()):
                raise ValueError(f'parent AdamW parameter {key} {name} shape/dtype/value mismatch')


def validate_rng(rng, loader_rng):
    if set(rng) != {'python', 'numpy', 'cpu', 'cuda'} or len(rng['cuda']) != 1:
        raise ValueError('parent RNG schema mismatch')
    random.Random().setstate(rng['python'])
    np.random.RandomState().set_state(rng['numpy'])
    torch.Generator().set_state(rng['cpu'])
    cuda_rng = rng['cuda'][0]
    if cuda_rng.dtype != torch.uint8 or cuda_rng.ndim != 1 or cuda_rng.numel() != 16:
        raise ValueError('parent CUDA RNG schema mismatch')
    # Map-style DataLoader draws one base seed for all workers when creating its iterator.
    generator = torch.Generator().manual_seed(42)
    torch.empty((), dtype=torch.int64).random_(generator=generator)
    if loader_rng.dtype != torch.uint8 or not torch.equal(loader_rng, generator.get_state()):
        raise ValueError('parent loader RNG does not match the registered worker base seed')


def restore_rng(rng, device_count):
    if device_count not in (1, 2, 4) or torch.cuda.device_count() != device_count:
        raise ValueError('resumed CUDA RNG device count mismatch')
    random.setstate(rng['python'])
    np.random.set_state(rng['numpy'])
    torch.set_rng_state(rng['cpu'])
    # Every migrated branch derives its dropout seed from its original counter.
    # Initialize each destination's ambient generator from the saved parent state.
    cuda_rng = [rng['cuda'][0].clone() for _ in range(device_count)]
    torch.cuda.set_rng_state_all(cuda_rng)
    if any(not torch.equal(got, want) for got, want in
           zip(torch.cuda.get_rng_state_all(), cuda_rng, strict=True)):
        raise ValueError('parent CUDA RNG could not be restored')


def load(parent, config, model, fusion, optimizer, source_dir):
    parent_config = read(parent / 'config.json')
    source_policy = parent_config.pop('policy')
    destination_policy = config['policy']
    source_numerical = dict(source_policy['numerical']['actual'])
    destination_numerical = dict(destination_policy['numerical']['actual'])
    source_numerical['env'] = dict(source_numerical['env'])
    destination_numerical['env'] = dict(destination_numerical['env'])
    source_numerical['env'].pop('CUDA_VISIBLE_DEVICES')
    destination_numerical['env'].pop('CUDA_VISIBLE_DEVICES')
    registered_config = json.loads(json.dumps({key: value for key, value in config.items() if key != 'policy'}))
    if (parent_config != registered_config
            or source_policy['numerical']['policy'] != 'DET'
            or destination_policy['numerical']['policy'] != 'DET'
            or source_numerical != destination_numerical):
        raise ValueError('parent PT config or numerical policy mismatch')
    for name in ('opt_pt_suite.py', 'opt_pt_objectives.py', 'opt_pt_data.py', 'opt_window_align.py'):
        if (parent / name).read_bytes() != (source_dir / name).read_bytes():
            raise ValueError(f'parent PT scientific or input implementation changed: {name}')
    if pt_io_contract(parent / 'opt_io_guard.py') != pt_io_contract(source_dir / 'opt_io_guard.py'):
        raise ValueError('parent PT I/O throttling implementation changed')

    def identity(pack, step):
        if ((pack['plan'], pack['schema'], pack['arm'], pack['step'], pack['seed'])
                != (config['plan'], config['schema'], config['arm'], step, 42)):
            raise ValueError(f'parent step {step} checkpoint identity mismatch')
        saved_fusion = pack['ft_fusion_state']
        if (saved_fusion.keys() != fusion.keys()
                or any(value.dtype != saved_fusion[key].dtype or not torch.equal(value, saved_fusion[key])
                       for key, value in fusion.items())):
            raise ValueError(f'parent step {step} FT fusion mismatch')

    zero_path = parent / 'step0.pt'
    zero = torch.load(zero_path, map_location='cpu', mmap=True, weights_only=False)
    identity(zero, 0)
    initial = model.state_dict()
    if (initial.keys() != zero['state_dict'].keys()
            or any(value.dtype != zero['state_dict'][key].dtype
                   or not torch.equal(value.cpu(), zero['state_dict'][key])
                   for key, value in initial.items())):
        raise ValueError('parent step0 differs from the registered initialization')
    del initial, zero

    midpoint_path = parent / 'step5000.pt'
    midpoint = torch.load(midpoint_path, map_location='cpu', mmap=True, weights_only=False)
    identity(midpoint, MIDPOINT)
    stream_template = model.stream_state()
    if midpoint['stream'] != dict(stream_template, counters=[MIDPOINT * 6] * 3):
        raise ValueError('parent midpoint modal counters mismatch')
    prefix, reference = read_history(parent / 'history.jsonl', stream_template)
    validate_optimizer(optimizer, midpoint['optimizer'])
    validate_rng(midpoint['rng'], midpoint['loader_rng'])
    strict_module_state(model, midpoint['state_dict'])
    optimizer.load_state_dict(midpoint['optimizer'])
    for param, state in optimizer.state.items():
        if any(state[key].device != param.device for key in ('exp_avg', 'exp_avg_sq')):
            raise ValueError('restored AdamW moment is on a different device than its parameter')
    model.restore_stream(midpoint['stream'])
    model.completed_updates = MIDPOINT

    destination_devices = destination_policy.get('physical_gpus', [destination_policy['physical_gpu']])
    lineage = dict(parent_folder=str(parent), parent_checkpoint=str(midpoint_path),
                   parent_checkpoint_sha256=sha256(midpoint_path), parent_step0=str(zero_path),
                   parent_step0_sha256=sha256(zero_path), parent_history=str(parent / 'history.jsonl'),
                   inherited_history_sha256=hashlib.sha256(prefix).hexdigest(),
                   parent_consumption_snapshot=read(parent / 'consumption.json'),
                   parent_policy=source_policy, resume_policy=destination_policy,
                   same_device_uuid=len(destination_devices) == 1 and source_policy['uuid'] == destination_policy['uuid'],
                   cuda_rng_restore=[dict(source_cuda_ordinal=0, destination_cuda_ordinal=index,
                                          destination_physical_gpu=physical)
                                     for index, physical in enumerate(destination_devices)],
                   resume_from_step=MIDPOINT, numerical_reference_steps=list(reference),
                   numerical_atol=ATOL, numerical_rtol=RTOL, **INHERITED)
    return midpoint['rng'], midpoint['loader_rng'], prefix, reference, lineage


def copy_start(folder, lineage):
    with open(lineage['parent_step0'], 'rb') as original, (folder / 'step0.pt').open('xb') as copy:
        shutil.copyfileobj(original, copy)
    if sha256(folder / 'step0.pt') != lineage['parent_step0_sha256']:
        raise ValueError('copied parent step0 differs from its recorded digest')


def verify_packet(trace, micro, order, rows):
    start = micro * 168
    slots = [order.index_at(i) for i in range(start, start + 168)]
    if trace['logical_slots'] != slots or trace['source_rows'] != rows[slots].tolist():
        raise ValueError(f'resumed PT source identities differ at microbatch {micro}')
    return [micro, trace['logical_slots'], trace['source_rows']]


def verify_update(report, row, reference, packets):
    fields = ('step', 'lr', 'counts', 'stream', 'diagnostics')
    discrete_differences = {key: dict(parent=reference[key], resumed=row[key]) for key in fields
                            if reference[key] != row[key]}
    numeric = {}
    for key in ('objective', 'grad_norm'):
        observed, expected = row[key], reference[key]
        finite = math.isfinite(observed)
        diff = observed - expected if finite else None
        tolerance = ATOL + RTOL * abs(expected)
        numeric[key] = dict(parent=expected, resumed=observed if finite else repr(observed), difference=diff,
                            exact=observed.hex() == expected.hex(), tolerance=tolerance,
                            passed=finite and abs(diff) <= tolerance)
    passed = not discrete_differences and all(entry['passed'] for entry in numeric.values())
    with report.open('a') as stream:
        stream.write(json.dumps(dict(step=row['step'], passed=passed, numeric=numeric,
                   discrete_differences=discrete_differences, stream=row['stream'], lr=row['lr'],
                   diagnostics=row['diagnostics'], micro_indices=[p[0] for p in packets],
                   source_packet_sha256=hashlib.sha256(json.dumps(packets).encode()).hexdigest()),
                   allow_nan=False) + '\n')
    if not passed:
        raise ValueError(f'resumed PT differs from parent reference at step {row["step"]}')
