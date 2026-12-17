"""Seeded item-26 ADD256 initialization and ordered PT input evidence."""

from contextlib import contextmanager
import hashlib
import json
import os

import lmdb
import torch

from scripts.opt_pt_objectives import Objective
from src.dataset import ua3d_base_scratch3_r1 as data
from src.modules import ua3d_base_scratch3_r1 as base
from src.modules.compact_attention import CompactFT, WidthEncoder
from src.modules.ua2d_p10k_nofp_align import (
    GEOMETRY_STREAM_SEED_SALT, MASK_STREAM_SEED_SALT, STREAM_MODULUS, branch_deterministic_rng,
)
from src.training import seed_policy


ROOTS = (42, 142, 242, 342)
ARM = 'ADD256'
SCHEMA = 'add-response-add256-pt-r1'
SEED_POLICY = 'item26-seeded-v1'
UPDATES = 10_000
MICRO = 168
ACCUMULATION = 6
MICROBATCHES = UPDATES * ACCUMULATION
PRESENTATIONS = MICRO * MICROBATCHES
POOL_SIZE = 910_756
TRACE_STEPS = 200
DENSE_FIRST, DENSE_LAST = 110, 140


def seed_fields(seed):
    if type(seed) is not int or seed not in ROOTS:
        raise ValueError(f'expected a registered ADD256 root in {ROOTS}')
    fields = base.seed_fields(seed)
    return dict(native_init=fields['native'], modal_init=fields['modal'], line_head_init=fields['line_head'],
                compact_init=120226 + seed - 42, ft_fusion_init=20261025,
                order=fields['sample_order'], sample_corruption_root=fields['mask_corruption'],
                mask_offset=MASK_STREAM_SEED_SALT, geometry_offset=GEOMETRY_STREAM_SEED_SALT,
                sample_position_stride=1_000_003, sample_modulus=STREAM_MODULUS,
                dropout_base=fields['B'], loader=27_333_071 + seed, runtime=27_336_029 + seed)


def dropout_seeds(base_seed, micro):
    if type(micro) is not int or not 0 <= micro < MICROBATCHES:
        raise ValueError('ADD256 Dropout microbatch outside the registered stream')
    return (base_seed + 2 * micro, base_seed + 2 * micro + 1, base_seed + 2 * MICROBATCHES + micro)


def tensor_digest(tensor, *, witness=False):
    raw = tensor.detach().to(device='cpu').contiguous().reshape(-1).view(torch.uint8)
    view = memoryview(raw.numpy())
    record = dict(shape=list(tensor.shape), dtype=str(tensor.dtype), sha256=hashlib.sha256(view).hexdigest())
    if witness:
        record['head_hex'] = view[:16].hex()
        record['tail_hex'] = view[-16:].hex()
    return record


def json_digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


def flat_digest(flat, names, template, *, dense=False):
    """Use one device-to-host copy for the full tensor and optional parameter evidence."""
    cpu = flat.detach().cpu()
    sizes = [value.numel() for value in template]
    if len(names) != len(template) or flat.numel() != sum(sizes):
        raise ValueError('ADD256 flattened parameter schema')
    result = dict(flat=tensor_digest(cpu), names_sha256=json_digest(names))
    if dense:
        result['tensors'] = {name: tensor_digest(value.view_as(target), witness=True)
                             for name, value, target in zip(names, cpu.split(sizes), template, strict=True)}
    return result


class SeededADD256(WidthEncoder, Objective):
    def __init__(self, seed, fresh_wide_state):
        self.seeds = seed_fields(seed)
        self.trace = None
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(self.seeds['native_init'])
            base.PTModel.__init__(self, seed)
            self.item, self.treatment = '26', ARM
            self.diag = {}
            self.restoration_weight = None
            torch.default_generator.manual_seed(self.seeds['compact_init'])
            # The width adapter's ordinary path consumes the caller's CPU RNG.
            # This scope ends before any concurrent module or loader is started.
            previous = os.environ.get(seed_policy.ENV)
            os.environ[seed_policy.ENV] = seed_policy.ORDINARY
            try:
                self.compact(ARM, fresh_wide_state)
            finally:
                if previous is None:
                    del os.environ[seed_policy.ENV]
                else:
                    os.environ[seed_policy.ENV] = previous

    @contextmanager
    def rng_context(self, branch, device):
        micro = self.counters[branch]
        seed = dropout_seeds(self.seeds['dropout_base'], micro)[branch]
        with branch_deterministic_rng(seed, device):
            if self.trace is None:
                yield
                return
            generator = (torch.cuda.default_generators[device.index] if device.type == 'cuda'
                         else torch.default_generator)
            record = dict(seed=seed, before=tensor_digest(generator.get_state()))
            yield
            record['after'] = tensor_digest(generator.get_state())
            self.trace[micro]['rng'][('2d', '3d', 'fp')[branch]] = record

    def encode_modalities(self, batch, labels=None):
        micro = self.counters[0]
        dense = DENSE_FIRST <= self.completed_updates + 1 <= DENSE_LAST
        if self.trace is not None:
            self.trace[micro] = dict(rng={}, branches={})
        outputs = super().encode_modalities(batch, labels)
        if self.trace is not None:
            (view2d, view3d, fp), atoms, bonds = outputs
            self.trace[micro]['branches'] = {
                name: tensor_digest(value, witness=dense)
                for name, value in zip(('atoms', 'bonds', '2d', '3d', 'fp'), (atoms, bonds, view2d, view3d, fp), strict=True)
            }
        return outputs

    def record_layer(self, name, module, args, output):
        if self.trace is not None and DENSE_FIRST <= self.completed_updates + 1 <= DENSE_LAST:
            micro = self.counters[0]
            self.trace[micro].setdefault('layers', {})[name] = tensor_digest(output, witness=True)


def fresh_model(seed):
    """Use the historical initialization distributions without reading any saved weights."""
    seed_fields(seed)
    fresh_wide_state, fusion, _ = base.fresh_factory(seed)
    return SeededADD256(seed, fresh_wide_state), fusion


def ft_state(pt):
    return {**{name: value for name, value in pt['state_dict'].items()
               if not name.startswith(('atom_head.', 'line_head.'))},
            **{'fusion.' + name: value for name, value in pt['ft_fusion_state'].items()}}


def validate_ft_state(pt):
    """Check the endpoint against the actual compact FT destination schema."""
    with torch.random.fork_rng(devices=[]):
        model = CompactFT(ARM)
    state = ft_state(pt)
    state.update({'head.' + name: value for name, value in model.head.state_dict().items()})
    base.native.strict_module_state(model, state)


class SeededADD256Stream(data.PTData):
    """Item-26 ordered cache, with worker-independent position-keyed random draws."""

    def __init__(self, root, prepared, seed):
        super().__init__(root, prepared)
        self.seeds = seed_fields(seed)
        self.opened = 0

    def __getitem__(self, index):
        if self.opened % 64 == 0:
            if self.env is not None:
                self.env.close()
            self.env = lmdb.open(str(self.root / 'templates.lmdb'), readonly=True, lock=False,
                                 readahead=False, max_readers=128)
        if self.opened == 0:
            self.stream = data.OrderedSampleStream(len(self.rows), self.seeds['order'])
            self.lru = data.TemplateLRU()
            self.config = data.arm_config('D_A020')
        self.opened += 1
        micro = int(index)
        if not 0 <= micro < MICROBATCHES:
            raise IndexError(micro)
        step = micro // ACCUMULATION + 1
        dense = DENSE_FIRST <= step <= DENSE_LAST
        items, fps, rows, slots, keys, examples = [], [], [], [], [], []
        for position in range(micro * MICRO, (micro + 1) * MICRO):
            with self.prepared.get_lock():
                self.prepared.value += 1
            slot = self.stream.index_at(position)
            key = self.keys[slot].tobytes()
            row = int(self.rows[slot])
            item = self.lru.get(key)
            if item is None:
                with self.env.begin() as txn:
                    payload = txn.get(key)
                if payload is None:
                    raise ValueError('ADD256 PT template absent')
                item = data.decode_template(payload)
                self.lru.put(key, item)
            if item['sample_key'] != key or item['source_row'] != row or not item['clean'].geometry_valid:
                raise ValueError('ADD256 PT template identity or geometry mismatch')
            graph, labels = data.prepare_arm_sample(item, config=self.config,
                                                    seed=self.seeds['sample_corruption_root'], position=position)
            items.append((graph, labels))
            fps.append(data.raw.unpack_fp(item['fp_bits']))
            slots.append(slot)
            rows.append(row)
            if step <= TRACE_STEPS:
                keys.append(key.hex())
            if dense:
                examples.append(dict(mips_x=tensor_digest(graph.mips_x),
                                     atom_selected=labels['atom_selected'].nonzero().flatten().tolist(),
                                     token_selected=labels['token_selected'].nonzero().flatten().tolist(),
                                     token_action=labels['token_action'].tolist(), token_donor=labels['token_donor'].tolist(),
                                     physical_pos=tensor_digest(labels['physical_pos'], witness=True)))
        graph, labels = data.collate_arm_samples(items)
        if 'fp_target' in labels:
            raise ValueError('ADD256 PT fingerprint target')
        graph.morgan_fp = torch.stack(fps)
        trace = dict(micro_index=micro, start_position=micro * MICRO, source_rows=rows, logical_slots=slots)
        if step <= TRACE_STEPS:
            trace['sample_keys'] = keys
            trace['input'] = {name: tensor_digest(value, witness=dense) for name, value in graph.to_dict().items()
                              if torch.is_tensor(value)}
            trace['labels'] = {name: tensor_digest(value, witness=dense) if torch.is_tensor(value) else json_digest(value)
                               for name, value in labels.items()}
        if dense:
            trace['dense_samples'] = examples
        return data.PinnedPT(graph, labels, trace)
