"""Train one O endpoint under the RESPONSE pretraining protocol."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.chain_common import read_json, require, sha256, write
from scripts.ph_stability import write_json
from scripts.response_common import checked
from scripts.response_gp import encoder


def pretrain(out, seed):
    input_dir = out / 'input'
    source = read_json(input_dir / 'manifest.json')
    path = checked(input_dir / 'pt.npz', source['sha256'])
    with np.load(path, allow_pickle=False) as arrays:
        x = torch.as_tensor(np.concatenate((arrays['x'], arrays['O']), axis=1), device='cuda') * 32
        y, valid = (torch.as_tensor(arrays[name], device='cuda') for name in ('y', 'valid'))
    require(x.shape == (32768, 3072) and y.shape == valid.shape == (32768, 112)
            and x.dtype == y.dtype == torch.float32 and valid.dtype == torch.bool, 'O PT inputs')
    dest = out / 'pt' / 'O' / str(seed)
    dest.mkdir(parents=True)
    torch.manual_seed(seed)
    net = encoder().cuda()
    rec = nn.Linear(256, 3072).cuda()
    geo = nn.Linear(256, 112).cuda()
    modules = nn.ModuleList([net, rec, geo])
    optimizer = torch.optim.AdamW(modules.parameters(), lr=.001, weight_decay=.01, foreach=False)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=3071, eta_min=1.e-5)
    rng = torch.Generator(device='cuda').manual_seed(seed)
    info = dict(arm='O', seed=seed, attempted=0, completed=0, rows=0, epochs=0, input=source['sha256'])
    for epoch in range(24):
        losses = []
        order = torch.randperm(len(x), device='cuda', generator=rng)
        for batch in order.split(256):
            info['attempted'] += 1
            info['rows'] += len(batch)
            write_json(dest / 'consumption.json', info)
            optimizer.zero_grad(set_to_none=True)
            original = x[batch]
            z = net(original * (torch.rand(original.shape, device='cuda', generator=rng) >= .15))
            mask = valid[batch]
            loss = F.mse_loss(rec(z), original) + .25 * ((geo(z) - y[batch]).square() * mask).sum() / mask.sum()
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite O pretraining loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(modules.parameters(), float('inf'), error_if_nonfinite=True)
            optimizer.step()
            info['completed'] += 1
            if info['completed'] < 3072:
                schedule.step()
            losses.append(loss.detach())
        info.update(epochs=epoch + 1, loss=torch.stack(losses).mean().item())
        write_json(dest / 'consumption.json', info)
        print(info, flush=True)
    require(all(torch.isfinite(parameter).all() for parameter in modules.parameters()), 'invalid O network')
    endpoint = dest / 'deploy.pt'
    torch.save(dict(state=net.cpu().state_dict(), info=info), endpoint)
    write(dest / 'done.json', dict(sha256=sha256(endpoint), **info))


def load_endpoint(out, seed, record, device):
    path = out / 'pt' / 'O' / str(seed) / 'deploy.pt'
    pack = torch.load(checked(path, record['sha256']), map_location='cpu', weights_only=True)
    info = pack['info']
    require((info['arm'], info['seed'], info['attempted'], info['completed'], info['epochs'], info['rows'], info['input'])
            == ('O', seed, 3072, 3072, 24, 786432, record['input']), 'O endpoint work accounting or source mismatch')
    with torch.random.fork_rng(devices=[]):
        model = encoder()
    model.load_state_dict(pack['state'], strict=True)
    return model.eval().requires_grad_(False).to(device)
