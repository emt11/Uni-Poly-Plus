"""Single BASE regressor initialized at either the standard PT endpoint or the fixed midpoint."""
import torch
from src.modules import ua3d_base_scratch3_r1 as source
from src.modules import ua3d_base_gate_fp_r1 as fingerprint
from src.modules.ua3d_base_scratch3_r1 import base, native, FT, TASKS

PLAN = 'UA3D-BASE-PTMID-20261119-01'
FT_SCHEMA = 'ua3d-base-ptmid-ft-r1'
MID_SCHEMA = 'ua3d-base-ptmid-initial-r1'


def ft_model(arm):
    if arm not in ('C0_GPU0', 'MID50'):
        raise ValueError('unknown PTMID arm')
    return base.BaseOptFuse(False, ft=FT)


def prepare_midpoint(path_a, path_b, head):
    a, b = (torch.load(p, map_location='cpu', weights_only=False, mmap=True) for p in (path_a, path_b))
    if (a['run'], a['fp_prediction'], b['revision'], b['fp_weight']) != ('R42_A', False, 'bounded_reader_r3', .1):
        raise ValueError('unexpected endpoint metadata')
    control = source.initialize_ft(a, head, 'eea', 0)
    fingerprint.initialize_ft(b, head, 'eea', 0, 'P_FP')
    if not source.exact_compare(a['ft_fusion_state'], b['ft_fusion_state'])['equal']:
        raise ValueError('gate initialization differs')
    state = {}
    for key in control.state_dict():
        if key.startswith(('fusion.', 'head.')):
            continue
        x, y = a['state_dict'][key], b['state_dict'][key]
        if x.shape != y.shape or x.dtype != torch.float32 or y.dtype != torch.float32:
            raise ValueError('endpoint tensor mismatch '+key)
        state[key] = .5*x + .5*y
        if not torch.isfinite(state[key]).all():
            raise FloatingPointError('nonfinite midpoint '+key)
    if len(state) != 208:
        raise ValueError('unexpected transferable state')
    return dict(schema=MID_SCHEMA, plan=PLAN, alpha=.5, paths=[str(path_a),str(path_b)],
                state_dict=state, ft_fusion_state=a['ft_fusion_state'])


def initialize_ft(pt, head, task, fold, arm):
    if arm == 'C0_GPU0' and pt['run'] == 'R42_A':
        return source.initialize_ft(pt, head, task, fold)
    if arm != 'MID50' or (pt['schema'], pt['plan'], pt['alpha']) != (MID_SCHEMA, PLAN, .5):
        raise ValueError('midpoint source identity')
    if (head['schema'], head['plan'], head['task'], head['fold'], head['seed']) != (
        source.HEAD_SCHEMA, source.PLAN, task, fold, 20261025 + 100*TASKS.index(task) + fold):
        raise ValueError('initial head identity')
    model = ft_model(arm)
    if not source.exact_compare(model.fusion.state_dict(), pt['ft_fusion_state'])['equal']:
        raise ValueError('gate initialization differs')
    state = dict(pt['state_dict'])
    state.update({'fusion.'+k:v for k,v in pt['ft_fusion_state'].items()})
    state.update({'head.'+k:v for k,v in head['state_dict'].items()})
    native.strict_module_state(model, state)
    return model
