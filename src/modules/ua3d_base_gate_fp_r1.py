"""Registered BASE gate and fingerprint ablations."""
import torch
from torch import nn
from torch.nn import functional as F

from src.modules import ua3d_base_opt_r6 as base
from src.modules import ua3d_base_scratch3_r1 as source
from src.modules import ua3m_paperfuse as native

PLAN = 'UA3D-BASE-GATE-FP-20261118-01'
PT_SCHEMA = 'ua3d-base-gate-fp-pt-r1'
FT_SCHEMA = 'ua3d-base-gate-fp-best-r1'
FP_SOURCE = 'SCRATCH3 PI1M immutable template clean Morgan2048'
FP_SEED = 20261118
ARMS = ('A_GATE', 'P_FP')
TASKS = source.TASKS
FT = source.FT


class GroupedGate(native.Tmol3MGating):
    def forward(self, z, available):
        number = torch.zeros(len(z[0]), device=z[0].device, dtype=torch.long)
        task = self.task_number(number) + self.task_type(torch.ones_like(number))
        logits = self.gate(torch.cat((*z, task), dim=-1))
        biases = F.pad(self.group_bias, (1, 0))
        weights = (logits[:, None, :] + biases).masked_fill(~available[:, None, :], -torch.inf).softmax(-1)
        tokens = torch.stack(z, dim=1).reshape(len(number), 3, 8, 32)
        fused = (tokens * weights.transpose(1, 2).unsqueeze(-1)).sum(dim=1).flatten(1)
        return fused, weights.mean(dim=1)

    def __init__(self):
        super().__init__()
        self.group_bias = nn.Parameter(torch.zeros(8, 2))


def ft_model(arm, model=None):
    if arm not in ARMS:
        raise ValueError('FT arm identity mismatch')
    if model is None:
        model = base.BaseOptFuse(False, ft=FT)
    if arm == 'A_GATE':
        with torch.random.fork_rng(devices=[]):
            grouped = GroupedGate()
        reference = dict(model.fusion.state_dict(), group_bias=torch.zeros(8, 2))
        native.strict_module_state(grouped, reference)
        model.fusion = grouped
    return model


def initialize_ft(package, head, task, fold, arm):
    if arm == 'A_GATE' and package.get('run') == 'R42_A' and package.get('fp_prediction') is False:
        return ft_model(arm, source.initialize_ft(package, head, task, fold))
    if arm != 'P_FP' or (package.get('schema'), package.get('plan'), package.get('run'),
        package.get('step'), package.get('seed'), package.get('fp_prediction'), package.get('fp_source'),
        package.get('fp_head_seed'), package.get('config'), package.get('stream', {}).get('counters')) != (
        PT_SCHEMA, PLAN, arm, 10000, 42, True, FP_SOURCE, FP_SEED, source.source.CONFIG, [60000]*3):
        raise ValueError('FT PT checkpoint identity mismatch')
    state = package['state_dict']
    aux = {key: val for key, val in state.items() if key.startswith('fp_head.')}
    if set(aux) != {'fp_head.weight', 'fp_head.bias'} or any(
        aux[key].shape != shape or aux[key].dtype != torch.float32
        for key, shape in (('fp_head.weight', (2048, 256)), ('fp_head.bias', (2048,)))):
        raise ValueError('PT fingerprint checkpoint schema mismatch')
    # Explicit conversion removes the new head, then applies the historical strict shared-key conversion.
    converted = dict(package, plan=source.PLAN, schema=source.PT_SCHEMA,
                     state_dict={key: val for key, val in state.items() if key not in aux})
    return ft_model(arm, source.initialize_ft(converted, head, task, fold))


def balanced_fp_loss(logits, target):
    if (logits.shape != target.shape or logits.ndim != 2 or logits.shape[1] != 2048 or
        not ((target == 0) | (target == 1)).all()):
        raise ValueError('clean binary Morgan target schema mismatch')
    ones = target.sum(dim=1)
    zeros = target.shape[1] - ones
    if not ((ones > 0) & (zeros > 0)).all():
        raise ValueError('clean Morgan target must contain both bit classes')
    loss = F.binary_cross_entropy_with_logits(logits.float(), target.float(), reduction='none')
    return 0.5 * ((loss * target).sum(dim=1) / ones + (loss * (1 - target)).sum(dim=1) / zeros)


class FingerprintPT(source.PTModel):
    def __init__(self):
        super().__init__(42)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(FP_SEED)
            self.fp_head = nn.Linear(256, 2048)

    def target_counts(self, batch, labels):
        return dict(super().target_counts(batch, labels), fp_prediction=torch.tensor(float(len(batch.identity))))

    def weights(self):
        return dict(super().weights(), fp_prediction=0.10)

    def pretrain_result(self, batch, labels):
        z, atoms, bonds = self.encode_modalities(batch, labels)
        data = batch.two_d
        graphs = len(batch.availability)
        selected = labels['atom_selected']
        selected3 = labels['token_selected'] & (data.bond_length_weight > 0)
        atom_logits = self.atom_head(atoms[selected])
        bond_logits = self.line_head(bonds[selected3])
        with torch.autocast(atoms.device.type, enabled=False):
            atom_loss = F.cross_entropy(atom_logits.float(), labels['atom_label'][selected], reduction='none')
            bond_loss = F.cross_entropy(bond_logits.float(), labels['token_label'][selected3], reduction='none')
            sums, counts = {}, {}
            sums['mask_2d'], counts['mask_2d'] = native.task_sum(atom_loss, data.canonical_graph_index[selected], graphs)
            sums['mask_3d'], counts['mask_3d'] = native.task_sum(bond_loss, data.bond_batch[selected3], graphs, data.bond_length_weight[selected3])
            align, align_counts = base.alignment_terms(self.contrastive_features(z), batch.availability, batch.identity, self.pt['directions'])
            sums.update(align)
            counts.update(align_counts)
            values = balanced_fp_loss(self.fp_head(z[0].float()), batch.morgan_fp)
            sums['fp_prediction'] = values.sum()
            counts['fp_prediction'] = values.new_tensor(graphs)
        return dict(sums=sums, counts=counts)
