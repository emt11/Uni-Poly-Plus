"""RNG policy selected at process startup for new experiments."""
from contextlib import contextmanager
import os

ENV = 'UNI_POLY_SEED_POLICY'
ORDINARY = 'global42-v1'
SEED = 42
HISTORICAL_HASH_SEED = '20261028'


def ordinary():
    return os.environ.get(ENV) == ORDINARY


def hash_seed():
    return str(SEED) if ordinary() else HISTORICAL_HASH_SEED


@contextmanager
def initialization_rng(historical_seed):
    """New modules consume the model RNG. Registered runs used isolated CPU seeds."""
    if ordinary():
        yield
    else:
        import torch
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(historical_seed)
            yield


def fold_config(cfg):
    if ordinary():
        cfg.pop('head', None)
        cfg.pop('head_seed', None)
        if 'registration' in cfg:
            cfg['source_registration'] = cfg.pop('registration')
        cfg.update(seed=SEED, seed_policy=ORDINARY, head_initialization='model_rng',
                   loader_seed=SEED)
    return cfg
