"""Load a frozen per-fold BEST and check its inference cohort in recorded order."""
import torch

from src.modules.glt_dual import strict_module_state


def load_frozen_weights(model, unit, schema, config):
    pack = torch.load(unit['best'], map_location='cpu', weights_only=False, mmap=True)
    identity = (pack['schema'], pack['config'], pack['scaler'], pack['epoch'], pack['estimator'])
    if identity != (schema, config, unit['scaler'], unit['epoch'], 'BEST'):
        raise ValueError('frozen checkpoint identity')
    strict_module_state(model, pack['state_dict'])


def check_frozen_rows(dataset, unit):
    if (dataset.indices, dataset.keys.tolist(), dataset.smiles) != (
            unit['indices'], unit['keys'], unit['smiles']):
        raise ValueError('frozen TEST row/key/chemistry')
