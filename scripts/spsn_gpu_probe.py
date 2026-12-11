"""Report deterministic forward and update fingerprints on each assigned GPU."""
import sys
from pathlib import Path
import numpy as np
import torch

from src.dataset.spsn import collate, write
from src.modules.spsn import Regressor
from src.training.spsn import deterministic, device


if __name__ == '__main__':
    store, output, uuid = sys.argv[1:]
    target_device = device(dict(gpu_uuid=uuid))
    torch.set_num_threads(1)
    deterministic(42)
    keys = sorted(Path(store).glob('*.npz'))[:3]
    with np.load(keys[0], allow_pickle=False) as sample:
        if 'z' not in sample:
            raise ValueError('first smoke row missing 3D')
    records = []
    for key in keys:
        with np.load(key, allow_pickle=False) as sample:
            records.append(dict(sample))
    batch = {name: value.to(target_device) if torch.is_tensor(value) else value
             for name, value in collate(records).items()}
    model = Regressor('A5').to(target_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    predictions = model(batch)
    predictions.square().mean().backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
    optimizer.step()
    with torch.no_grad():
        after = model.eval()(batch)
    write(output, dict(gpu_uuid=uuid, before=predictions.detach().cpu().tolist(),
                       after=after.cpu().tolist(), norm=float(norm)))
