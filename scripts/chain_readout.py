"""Periodic chain readout shared by the retained controls.

The original run and source digests are frozen in the r1 registry. Loading a
retained control never runs pretraining, fitting or evaluation.
"""
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.chain_common import OUT, ROOT, read_json, sha256, require
from scripts.periodic_readout import RIDGE


def encoder():
    return nn.Sequential(nn.Linear(2048, 512), nn.SiLU(), nn.LayerNorm(512),
                         nn.Linear(512, 256), nn.LayerNorm(256))


def checked(file, digest):
    require(sha256(file) == digest, f'checksum mismatch {file}')
    return file


def load_arrays(folder, name, registry):
    path = OUT/folder/f'{name}.npz'
    return np.load(checked(path, registry['inputs'][str(path.relative_to(ROOT))]))


def embedding_kernel(x, train):
    center = train.mean(dim=0)
    cos = F.normalize(x-center) @ F.normalize(train-center).T
    return .5 * (cos + cos.square())


def gram_matrix(arm, structural, z, geom, train, query):
    periodic = .6 * structural[query][:, train] + .4 * embedding_kernel(z[query], z[train])
    if arm == 'P':
        return periodic
    v = geom[arm if arm in ('S', 'M') else 'M' if arm == 'FM' else 'D']
    return .75 * periodic + .25 * (v[query] @ v[train].T)


def solve(gram, rhs):
    require(gram.dtype == torch.float64 and torch.allclose(gram, gram.T, rtol=0, atol=1e-12),
            'asymmetric system')
    gram.diagonal().add_(RIDGE)
    chol = torch.linalg.cholesky(gram)
    dual, offset = torch.cholesky_solve(torch.stack((rhs, torch.ones_like(rhs)), 1), chol).T
    bias = dual.sum() / offset.sum()
    alpha = dual - bias * offset
    require(alpha.sum().abs() < 1e-8 and torch.isfinite(alpha).all() and
            torch.allclose(gram@alpha + bias, rhs, atol=1e-9, rtol=1e-9), 'ridge solve')
    return alpha.cpu(), float(bias)


def build_parent(name, task, fold, record, device):
    from src.modules.compact_attention import CompactFT
    from src.modules.ph_stability import base_regressor
    from src.modules.ua3d_base_opt_r6 import strict_module_state
    path = checked(ROOT/record['path'], record['sha256'])
    pack = torch.load(path, weights_only=False, map_location='cpu', mmap=True)
    if name in ('F', 'R'):
        cfg = pack['config']
        require((cfg['arm'], cfg['task'], cfg['fold']) == ('ADD256', task, fold), 'ADD identity')
        model = CompactFT('ADD256')
    else:
        require(pack['identity'] == dict(arm='A', pt_seed=int(name[1:]), task=task, fold=fold,
                                          ft_root=42, dropout=.5), 'BASE identity')
        model = base_regressor(.5, task, fold, 42)
    strict_module_state(model, pack['state_dict'])
    return model.eval().requires_grad_(False).to(device)


def pt_arm(arm):
    return 'MASK' if arm in ('P','S','M','D') else 'GEO'


@dataclass
class ChainFold:
    """Load one frozen fold. Kernels must follow its registered training order."""
    encoder: nn.Module
    parent: nn.Module | None
    arm: str
    train_rows: list[int]
    alpha: torch.Tensor
    bias: float
    mean: float
    scale: float

    @classmethod
    def load(cls, arm, seed, task, fold, device='cpu'):
        key = f'{arm}/{seed}/{task}/{fold}'
        digest = read_json(OUT/'retained.json')['best'][key]
        registration = OUT/'registration.json'
        require(sha256(registration) == read_json(OUT/'frozen.json')['registration'], 'registration')
        registry = read_json(registration)
        path = OUT/'parents.json'
        parents = read_json(checked(path, registry['inputs'][str(path.relative_to(ROOT))]))
        train = parents['folds'][f'{task}/{fold}']['train']
        state = torch.load(checked(OUT/'ft'/key/'best.pt', digest), weights_only=True, map_location='cpu')
        source = f'{pt_arm(arm)}/{seed}'
        endpoint = read_json(OUT/'endpoints.json')[source]
        info = parents['parents'][f'F/{task}/{fold}'] if arm in ('FM','FD') else None
        require(state['meta'] == dict(key=key, train=train, pt_sha=endpoint,
                registration=sha256(registration), parent_sha=info['sha256'] if info else None),
                'retained model identity')
        pack = torch.load(checked(OUT/'pt'/source/'deploy.pt', endpoint), weights_only=True, map_location='cpu')
        with torch.random.fork_rng(devices=[]):
            model = encoder()
            model.load_state_dict(pack['state'], strict=True)
            parent = build_parent('F', task, fold, info, device) if info else None
        return cls(model.eval().requires_grad_(False).to(device), parent, arm, train,
                   state['alpha'].to(device), state['bias'], state['mean'], state['scale'])

    @torch.inference_mode()
    def predict_block(self, periodic, x_train, x_query, geometry=None, parent_prediction=None):
        """Input Tanimoto block, unscaled 2048-vectors, optional cosine block
        and standardized output of this fold's parent, all on the model device.
        No labels, target scaling or data-dependent choices are taken from query.
        """
        shape = (len(x_query), len(self.train_rows))
        require(periodic.shape == shape and len(x_train)==shape[1], 'training order or kernel dimensions')
        require((geometry is None)==(self.arm=='P') and
                (parent_prediction is None)==(self.parent is None), 'unexpected or missing representation')
        z = self.encoder(32*x_train.float()).double()
        q = self.encoder(32*x_query.float()).double()
        k = .6*periodic.double() + .4*embedding_kernel(q,z)
        if geometry is not None:
            require(geometry.shape==shape,'geometry kernel')
            k = .75*k + .25*geometry.double()
        prediction = k@self.alpha + self.bias
        if self.parent is not None:
            require(parent_prediction.shape==prediction.shape,'parent predictions')
            prediction += .8*parent_prediction.double()
        require(torch.isfinite(prediction).all(), 'readout')
        return self.mean + self.scale*prediction
