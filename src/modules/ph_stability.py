"""PH-STABILITY encoders and strictly training-only auxiliary heads."""

import torch
from torch import nn
from torch.nn import functional as F

from src.modules import ua3d_base_opt_r6 as r6
from src.modules.mips_local_graph import MIPSLocalAtomEmbedding
from src.modules.ua2d_galformer_pretrain import (
    PretrainConfig,
    UA2DGalformerPretrainer,
    task_sum,
)
from src.modules.ua2d_p10k_nofp_align import branch_deterministic_rng


WIDTH = 256
LAYERS = 4
GROUPS = ("geometry", "ph1", "ph2")
AUXILIARY = {"B": (), "C": GROUPS[:1], "D": GROUPS[:2], "E": GROUPS}
BASE_PT = r6.pt_config("P_CURRENT_SHARED", native_p=.1, fp_p=0.)


def _reset_linear_modules(modules, seed):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        for module in modules:
            for layer in module.modules():
                if isinstance(layer, (nn.Linear, nn.Embedding)):
                    layer.reset_parameters()


class BasePretrain(r6.BaseOptFuse):
    def __init__(self, seed):
        super().__init__(True, pt=BASE_PT)
        self.seed_offset = seed - 42

    def rng_context(self, branch, device):
        seed = r6.native.modal_seed(branch, self.counters[branch])
        return branch_deterministic_rng(seed + self.seed_offset, device)


def base_pretrain(seed):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        source = UA2DGalformerPretrainer(PretrainConfig(strategy="mask_align"))
        model = BasePretrain(seed)
        if seed != 42:
            offset = seed - 42
            _reset_linear_modules((source.line_head,), 20261019 + offset)
            _reset_linear_modules(
                (model.A2, model.A3, model.fp_encoder, model.Q2, model.Q3),
                r6.native.SEED + offset,
            )
        for name in (*r6.native.NATIVE, *r6.native.MASK_HEADS):
            r6.strict_module_state(getattr(model, name), getattr(source, name).state_dict())
    return model


def property_head(dropout, task, fold, root):
    seed = 20261025 + 100 * r6.TASKS.index(task) + fold + (root - 42)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        return r6.native.property_head(dropout)


def base_regressor(dropout, task, fold, root):
    model = r6.BaseOptFuse(False, ft=dict(r6.DEFAULT_FT, phead=dropout))
    if root != 42:
        _reset_linear_modules((model.fusion,), r6.native.SEED + (root - 42))
    model.head = property_head(dropout, task, fold, root)
    return model


def _sum_by_index(values, index, count):
    values = values.float()
    return values.new_zeros((count, values.shape[1])).index_add(0, index, values)


class AtomBondLayer(nn.Module):
    """Update directed lifted bonds, then replace atom states by their new states."""

    def __init__(self, dropout):
        super().__init__()
        self.bonds = nn.Sequential(
            nn.Linear(3 * WIDTH, WIDTH), nn.GELU(), nn.Dropout(dropout), nn.LayerNorm(WIDTH),
        )
        self.atoms = nn.Sequential(
            nn.Linear(2 * WIDTH, WIDTH), nn.GELU(), nn.Dropout(dropout), nn.LayerNorm(WIDTH),
        )

    def forward(self, atoms, bonds, source, target, incoming):
        bonds = self.bonds(torch.cat((atoms[source], bonds, atoms[target]), dim=-1))
        messages = _sum_by_index(bonds, target, len(atoms)) / incoming
        atoms = self.atoms(torch.cat((atoms, messages.to(atoms.dtype)), dim=-1))
        return atoms, bonds


class PeriodicEncoder(nn.Module):
    def __init__(self, dropout):
        super().__init__()
        self.atom_embedding = MIPSLocalAtomEmbedding(WIDTH)
        self.bond_embedding = nn.Linear(14, WIDTH)
        self.layers = nn.ModuleList(AtomBondLayer(dropout) for _ in range(LAYERS))

    def forward(self, graph):
        atoms = self.atom_embedding(graph)
        bonds = self.bond_embedding(graph.bond_features)
        source, target = graph.edge_index
        for layer in self.layers:
            atoms, bonds = layer(atoms, bonds, source, target, graph.incoming)
        pooled = _sum_by_index(atoms, graph.atom_batch, len(graph.atom_counts)) / graph.atom_counts
        return atoms, pooled


class PeriodicPretrain(nn.Module):
    def __init__(self, arm, target_widths):
        super().__init__()
        if set(target_widths) != set(GROUPS) or any(target_widths[k] <= 0 for k in GROUPS):
            raise ValueError("invalid PH auxiliary target widths")
        self.arm = arm
        self.completed_updates = 0
        self.encoder = PeriodicEncoder(.1)
        self.atom_head = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, 101))
        self.auxiliary = nn.ModuleDict({
            key: nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, target_widths[key]))
            for key in GROUPS
        })
        for key in set(GROUPS) - set(AUXILIARY[arm]):
            self.auxiliary[key].requires_grad_(False)

    def weights(self):
        active = AUXILIARY[self.arm]
        return {"mask_2d": 1., **{key: .1 / len(active) for key in active}}

    def target_counts(self, batch, labels):
        selected = labels["atom_selected"]
        atom_count = torch.bincount(batch.atom_batch[selected], minlength=len(batch.atom_counts)).gt(0).sum()
        return {"mask_2d": atom_count.float(), **{
            key: labels["target_masks"][key].sum().float() for key in AUXILIARY[self.arm]
        }}

    def pretrain_result(self, batch, labels):
        atoms, pooled = self.encoder(batch)
        selected = labels["atom_selected"]
        atom_logits = self.atom_head(atoms[selected]).float()
        atom_loss = F.cross_entropy(atom_logits, labels["atom_label"][selected], reduction="none")
        atom_sum, atom_count = task_sum(atom_loss, batch.atom_batch[selected], len(pooled))
        sums, counts = {"mask_2d": atom_sum}, {"mask_2d": atom_count}
        for key in AUXILIARY[self.arm]:
            mask = labels["target_masks"][key]
            prediction = self.auxiliary[key](pooled).float()
            error = prediction[mask] - labels["target_values"][key][mask]
            sums[key], counts[key] = error.square().sum(), mask.sum().float()
        return dict(sums=sums, counts=counts)


class PeriodicRegressor(nn.Module):
    def __init__(self, dropout, task, fold, root):
        super().__init__()
        self.encoder = PeriodicEncoder(0.)
        self.head = property_head(dropout, task, fold, root)

    def forward(self, batch):
        _, pooled = self.encoder(batch)
        return self.head(pooled).view(-1)

    def training_loss(self, batch):
        loss = F.mse_loss(self(batch), batch.y.view(-1))
        return loss, {"mse": loss.detach()}


def optimizer_for_ft(model, stage):
    if isinstance(model, r6.BaseOptFuse):
        return r6.optimizer_ft(model, stage)
    model.encoder.requires_grad_(stage == "joint")
    groups = [dict(name="head", params=list(model.head.parameters()),
                   lr=3e-4 if stage == "head" else 1e-3)]
    if stage == "joint":
        groups.insert(0, dict(name="encoder", params=list(model.encoder.parameters()), lr=1e-4))
    optimizer = torch.optim.AdamW(groups, weight_decay=.02)
    return optimizer, [dict(name=group["name"], lr=group["lr"],
                            parameters=sum(p.numel() for p in group["params"])) for group in groups]
