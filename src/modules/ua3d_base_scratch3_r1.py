"""Fresh BASE tensors and strict PT to FT conversion for three seed 42 chains."""
import torch
from src.modules import ua3d_base_ptstable_r1 as source
from src.modules import ua3d_base_opt_r6 as base
from src.modules import ua3m_paperfuse as native

PLAN = 'UA3D-BASE-SCRATCH3-20261116-01'
RUNS = ('R42_A', 'R42_B', 'R42_C')
TASKS = native.TASKS
PT_SCHEMA = 'ua3d-base-scratch3-pt-r1'
HEAD_SCHEMA = 'ua3d-base-scratch3-head-r1'
FT_SCHEMA = 'ua3d-base-scratch3-best-r1'
PTModel = source.PTModel
fresh_factory = source.fresh_factory
clone_tree = source.clone_tree
rng_state = source.rng_state
exact_compare = source.exact_compare
seed_fields = source.seed_fields
PT = source.PT
FT = source.FT


def new_head(task, fold):
    seed = 20261025 + 100 * TASKS.index(task) + fold
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        head = native.property_head(.1)
    return dict(schema=HEAD_SCHEMA, plan=PLAN, task=task, fold=fold,
                seed=seed, state_dict=clone_tree(head.state_dict()))


def initialize_ft(pt, head, task, fold):
    if pt.get('plan') != PLAN or pt.get('schema') != PT_SCHEMA or pt.get('step') != 10000 or pt.get('seed') != 42:
        raise ValueError('fresh PT source identity')
    if head.get('plan') != PLAN or head.get('schema') != HEAD_SCHEMA or (head.get('task'), head.get('fold')) != (task, fold):
        raise ValueError('fresh HEAD identity')
    if head.get('seed') != 20261025 + 100 * TASKS.index(task) + fold:
        raise ValueError('HEAD seed')
    model = base.BaseOptFuse(False, ft=FT)
    wanted = {k: v for k, v in pt['state_dict'].items() if not k.startswith(('atom_head.', 'line_head.'))}
    expected = {k for k in model.state_dict() if not k.startswith(('fusion.', 'head.'))}
    if set(wanted) != expected:
        raise ValueError('PT to FT parameter keys')
    for name in (*source.NATIVE, *source.MODAL):
        prefix = name + '.'
        native.strict_module_state(getattr(model, name), {k[len(prefix):]: v for k, v in wanted.items() if k.startswith(prefix)})
    native.strict_module_state(model.head, head['state_dict'])
    if not exact_compare(model.fusion.state_dict(), pt['ft_fusion_state'])['equal']:
        raise ValueError('gate initialization')
    return model
