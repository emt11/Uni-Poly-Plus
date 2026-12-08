"""Atom-level periodic descriptors adapt the frozen MID50 modalities immediately before fusion."""

import numpy as np
import torch
from torch import nn

ARMS = {
    'BASE': (None, None),
    'DIST': ('DIST4', None),
    'PATH': ('PATH4', None),
    'REPEAT': (None, 'REPEAT'),
    'MEAN': (None, 'MEAN'),
    'SPREAD': (None, 'DIST3'),
    'JOINT': ('PATH4', 'DIST3'),
}
WIDTHS = (256, 128)
HIDDEN = 32


class AtomAdapter(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.local = nn.Linear(width, HIDDEN)
        self.output = nn.Linear(HIDDEN, 256)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, atoms, mask, active):
        hidden = self.local(atoms).relu()
        count = mask.sum(1, keepdim=True).clamp_min(1)
        pooled = (hidden * mask.unsqueeze(-1)).sum(1) / count
        return self.output(pooled) * active[:, None]


class PeriodicRegressor(nn.Module):
    def __init__(self, backbone, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError('unknown periodic optimization arm')
        self.arm = arm
        self.backbone = backbone.requires_grad_(False)
        self.backbone.head.requires_grad_(True)
        self.adapters = nn.ModuleList(AtomAdapter(width) for width in WIDTHS)
        self.eval()

    def train(self, mode=True):
        super().train(False)
        self.training = mode
        self.adapters.train(mode)
        self.backbone.head.train(mode)
        return self

    def forward(self, z, availability, atoms, atom_mask, geometry_available):
        use2, use3 = ARMS[self.arm]
        residuals = []
        for i, (name, adapter, x) in enumerate(zip((use2, use3), self.adapters, atoms)):
            active = availability[:, i] & (name is not None)
            if i == 1:
                active = active & geometry_available
            # Inactive arms still carry the same trainable layers and optimizer state.
            local_mask = atom_mask if name is not None else torch.zeros_like(x[:, :, 0], dtype=torch.bool)
            residuals.append(adapter(x, local_mask, active))
        adjusted = [z[:, 0] + residuals[0], z[:, 1] + residuals[1], z[:, 2]]
        fused, _ = self.backbone.fuse(adjusted, availability)
        return self.backbone.head(fused).reshape(-1)


class FoldInputs:
    """Ragged local-atom descriptors kept exactly once per split, padded only within a batch."""

    def __init__(self, native, store, arm, device):
        self.native = native
        self.z = torch.from_numpy(native['z']).to(device)
        self.availability = torch.from_numpy(native['availability']).to(device)
        self.features = []
        names = ARMS[arm]
        local = [[], []]
        sizes, available, counts = [], [], []
        for smi in native['smiles']:
            record = store.get(str(smi))
            good = record['geometry_available']
            count = record['valid_conformers']
            if not isinstance(good, (bool, np.bool_)) or not 0 <= int(count) <= 3 or bool(good) != (count >= 2):
                raise ValueError('invalid periodic conformer coverage')
            available.append(good)
            counts.append(count)
            n = len(record['DIST4'])
            if n < 1:
                raise ValueError('empty normalized repeat unit')
            sizes.append(n)
            for channel, (name, width) in enumerate(zip(names, WIDTHS)):
                if name is None:
                    continue
                value = np.asarray(record[name])
                if value.shape != (n, width) or value.dtype != np.float32 or not np.isfinite(value).all():
                    raise ValueError(f'invalid local descriptors for {name}')
                local[channel].append(value)
        self.sizes = np.asarray(sizes, dtype=np.int64)
        self.offsets = self.sizes.cumsum() - self.sizes
        self.periodic_available = np.asarray(available, dtype=bool)
        self.valid_conformers = np.asarray(counts, dtype=np.int64)
        self.geometry = torch.from_numpy(self.periodic_available).to(device)
        for values in local:
            self.features.append(torch.from_numpy(np.concatenate(values)).to(device) if values else None)

    def __len__(self):
        return len(self.sizes)

    def batch(self, ids):
        ids = np.asarray(ids, dtype=np.int64)
        sizes = self.sizes[ids]
        slots = np.arange(sizes.max())
        mask = slots < sizes[:, None]
        gather = torch.from_numpy(np.where(mask, self.offsets[ids, None] + slots, 0)).to(self.z.device)
        mask = torch.from_numpy(mask).to(self.z.device)
        indices = torch.from_numpy(ids).to(self.z.device)
        atoms = [values[gather] if values is not None else self.z.new_zeros((len(ids), 1, width))
                 for values, width in zip(self.features, WIDTHS)]
        return self.z[indices], self.availability[indices], atoms, mask, self.geometry[indices]

    def predictions(self, pred):
        native = self.native
        return dict(indices=native['indices'], keys=native['keys'], smiles=native['smiles'],
                    y_true=native['raw_y'], y_pred=pred, availability=native['availability'],
                    periodic_available=self.periodic_available, valid_conformers=self.valid_conformers,
                    extra_geometry=self.periodic_available & native['availability'][:, 1])
