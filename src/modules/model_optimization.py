"""Independent neural ablations from sections 6 and 7 of MODEL_OPTIMIZATION_PLAN.

No experiment registration or changes to historical model construction on import.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.utils import softmax

from src.modules.ua3m_paperfuse import NATIVE, entropy
from src.modules.ua3d_base_opt_r6 import alignment_terms
from src.modules.ua2d_galformer_pretrain import task_sum


def electronic_columns(arrays, train, arm):
    """Tensor rows in original order. Both flags are retained even in N00."""
    if arm not in ('N00', 'N01', 'N10', 'N11'):
        raise ValueError('electronic arm')
    flags = torch.stack((arrays['ground'], arrays['valid']), 1)
    if flags.dtype != torch.bool or (flags[:, 1] & ~flags[:, 0]).any():
        raise ValueError('field eligibility')
    blocks, stats = [], []
    for i, names in enumerate([('homo','lumo','gap','frontier','charge'), ('response','tensor')]):
        x = torch.cat([arrays[k] for k in names], 1).double()
        active = flags[:, i]
        sample = x[train][active[train]]
        if len(sample) < 2 or x.size(1) != (41, 11)[i] or not torch.isfinite(x).all():
            raise ValueError('electronic statistics')
        mean, sd = sample.mean(0), sample.std(0, unbiased=False)
        scale = torch.where(sd > 1e-10, sd, 1.)
        stats.append((mean, scale))
        values = ((x-mean)/scale).clamp(-5, 5).masked_fill(~active[:, None], 0.)
        blocks.append(values if arm[i+1] == '1' else torch.zeros_like(values))
    return torch.cat([*blocks, flags], dim=1).float(), stats


class SingleHead(nn.Module):
    """Wrap a loaded F00 model. Electronic inputs are keyed by batch identity."""
    def __init__(self, backbone, electronics=None, identities=None, loss_arm='L11'):
        super().__init__()
        if loss_arm not in ('L00','L01','L10','L11') or (electronics is not None and loss_arm != 'L11'):
            raise ValueError('independent loss arm')
        self.backbone = backbone
        self.loss_arm = loss_arm
        if electronics is not None:
            if electronics.shape != (len(identities), 54) or len(set(identities)) != len(identities):
                raise ValueError('descriptor binding')
            self.register_buffer('electronics', electronics, persistent=False)
            self.rows = {k:i for i,k in enumerate(identities)}
            old = backbone.head[0]
            if old.weight.shape != (256, 256):
                raise ValueError('F00 input width')
            # Allocate on CPU in an isolated random stream. No change to dropout RNG.
            with torch.random.fork_rng(devices=[]), torch.no_grad():
                wide = nn.Linear(310, 256, device='cpu').to(old.weight)
                wide.weight.zero_()
                wide.weight[:, :256].copy_(old.weight)
                wide.bias.copy_(old.bias)
                backbone.head[0] = wide

    def predict(self, batch):
        model = self.backbone
        z, _, _ = model.encode_modalities(batch)
        fused, w = model.fuse(z, batch.availability)
        if hasattr(self, 'rows'):
            extra = self.electronics[[self.rows[k] for k in batch.identity]]
            fused = torch.cat([fused, extra.to(fused)], 1)
        pred = model.head(fused).view(-1)
        if not torch.isfinite(pred).all():
            raise FloatingPointError('nonfinite property')
        return pred, w, z

    def forward(self, batch):
        return self.predict(batch)[0]

    def training_loss(self, batch):
        pred, weights, z = self.predict(batch)
        mse = F.mse_loss(pred, batch.y.view(-1))
        sums, counts = alignment_terms(self.backbone.contrastive_features(z), batch.availability, batch.identity)
        align = sum(x/counts[k].clamp_min(1) for k,x in sums.items())
        h = entropy(weights)
        loss = mse + (.08 if self.loss_arm[1]=='1' else 0.)*align - (.08 if self.loss_arm[2]=='1' else 0.)*h
        return loss, dict(mse=mse.detach(), align=align.detach(), entropy=h.detach())


def ft_stage(model, arm, stage):
    """Construct once per stage, step the scheduler at END of each epoch."""
    if arm not in ('F00','F01','F10','F11') or stage not in ('head','joint'):
        raise ValueError('unregistered FT setting')
    if arm != 'F00' and (model.loss_arm != 'L11' or hasattr(model,'electronics')):
        raise ValueError('combined intervention')
    b = model.backbone
    b.stage = stage
    groups = {'N':[], 'M':[], 'H':[]}
    for name, param in b.named_parameters():
        role = name.split('.')[0]
        if role in NATIVE:
            group = 'N'
        elif role in ('A2','A3','fp_encoder','Q2','Q3'):
            group = 'M'
        elif role in ('fusion','head'):
            group = 'H'
        else:
            raise ValueError('unexpected parameter '+name)
        update = stage == 'joint' or group == 'H' or (group == 'M' and arm[1] == '0')
        if name == 'encoder3d.mask_token' or (role in ('Q2','Q3') and model.loss_arm[1] == '0'):
            update = False
        param.grad = None
        param.requires_grad_(update)
        if update:
            groups[group].append(param)
    joint = stage == 'joint'
    specs, factors = [], []
    for key, params in groups.items():
        if params:
            start = (1.e-4 if key == 'N' else 1.e-3) if joint else 3.e-4
            ratio = .1 if joint and key == 'M' and arm[2] == '1' else 1.
            specs.append(dict(name=key, params=params, lr=start*ratio))
            factors.append(1.e-6/start)
    opt = torch.optim.AdamW(specs, weight_decay=.02)
    if joint:
        curves = [lambda epoch, floor=v: floor + (1-floor)*.5*(1+math.cos(math.pi*(epoch%10)/10))
                  for v in factors]
        sched = torch.optim.lr_scheduler.LambdaLR(opt, curves)
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 10, eta_min=3e-5)
    return opt, sched


class BondObjective(nn.Module):
    """Marginal CE from the SAME joint logits. Mapping buffers never enter FT."""
    def __init__(self, arm, permutation_seed=20261216):
        super().__init__()
        from scripts.opt_pt_objectives import class_components
        if arm not in ('PT-J','PT-C','PT-P'):
            raise ValueError('bond arm')
        self.arm = arm
        table = class_components()
        if arm == 'PT-P':
            table = table[torch.randperm(len(table), generator=torch.Generator().manual_seed(permutation_seed))]
        # Only gather classes belonging to the target's groups. Maximum group size 5151.
        denominator = torch.zeros(len(table), dtype=torch.float64)
        for axis, count in enumerate((101,101,5)):
            ids = table[:,axis]
            sizes = ids.bincount(minlength=count)
            denominator += (len(table)/sizes[ids].double()).log()
            offsets = sizes.cumsum(0)-sizes
            col = torch.arange(int(sizes.max())).expand(count, -1)
            mask = col >= sizes[:,None]
            indices = ids.argsort(stable=True)[(offsets[:,None]+col).masked_fill(mask,0)]
            self.register_buffer(f'index{axis}', indices.masked_fill(mask,-1), persistent=False)
        self.register_buffer('table', table, persistent=False)
        self.register_buffer('coefficient', (math.log(len(table))/denominator).float(), persistent=False)

    def forward(self, logits, target):
        x = logits.float()
        joint = F.cross_entropy(x, target, reduction='none')
        if self.arm == 'PT-J':
            return joint
        components = self.table[target]
        marginal = 3*x.logsumexp(dim=1)
        for axis in range(3):
            ids = getattr(self,f'index{axis}')[components[:,axis]]
            values = x.gather(1, ids.clamp_min(0)).masked_fill(ids < 0, -torch.inf)
            marginal = marginal - values.logsumexp(dim=1)
        return .5*(joint + self.coefficient[target]*marginal)

    def pretrain_result(self, model, batch, labels):
        z, atoms, bonds = model.encode_modalities(batch, labels)
        data, n = batch.two_d, len(batch.identity)
        sel = labels['atom_selected']
        keep = labels['token_selected'] & (data.bond_length_weight > 0)
        line, y = model.line_head_inputs(bonds[keep], labels['token_label'][keep])
        losses = self(model.line_head(line), y).to(atoms.device)
        atom_loss = F.cross_entropy(model.atom_head(atoms[sel]).float(), labels['atom_label'][sel], reduction='none')
        sums, counts = alignment_terms(model.contrastive_features(z), batch.availability, batch.identity,
                                       model.pt['directions'])
        sums['mask_2d'], counts['mask_2d'] = task_sum(atom_loss,data.canonical_graph_index[sel],n)
        sums['mask_3d'], counts['mask_3d'] = task_sum(losses,data.bond_batch[keep],n,data.bond_length_weight[keep])
        return dict(sums=sums, counts=counts)


class WideAdditive(nn.Module):
    def __init__(self, old):
        super().__init__()
        self.qkv, self.dropout = old.qkv, old.dropout

    def forward(self, states, source, target, bias):
        q,k,v = self.qkv(states).reshape(-1,3,8,64).unbind(1)
        score = torch.tanh(q[source].float()+k[target].float()).sum(-1) * 512**-.5
        att = softmax(score+bias.float(), target, num_nodes=len(states)).to(v)
        return torch.zeros_like(v).index_add(0,target,self.dropout(att)[:,:,None]*v[source]).reshape(-1,512)


def set_operator(model, arm):
    """Apply at both PT construction and FT reconstruction, without new tensors."""
    layers = (*model.o8.layers, *model.encoder3d.layers)
    width = layers[0].attention.qkv.in_features
    if arm not in ('ADD256','DOT256','ADD512','DOT512') or len(layers) != 12 or int(arm[3:]) != width:
        raise ValueError('architecture mismatch')
    for layer in layers:
        if layer.attention.qkv.in_features != width:
            raise ValueError('mixed widths')
        if width == 256:
            layer.attention.add = arm.startswith('ADD')
        elif arm == 'ADD512':
            layer.attention = WideAdditive(layer.attention)
        elif isinstance(layer.attention, WideAdditive):
            raise ValueError('construct DOT512 from the native model')
    return model
