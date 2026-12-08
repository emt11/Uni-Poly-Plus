"""r4 source/schema adapters; all PT random/scientific functions remain r1."""
import torch
from src.modules import ua3d_base_ptstable_r1 as source
from src.modules.ua3d_base_ptstable_r1 import (base,native,configure,check_det,numerical_state,rng_state,clone_tree,exact_compare,versions,seed_fields,modal_seed,PTModel,NativeAnchor,optimizer,optimizer_coverage,objective,gradient_coverage,strict_module_state,TASKS,NATIVE,MODAL,MASK,GROUPS,CANONICAL,SEEDS,ARMS,FT_SEEDS,PT,FT,CONFIG)
PLAN=source.PLAN;REVISION='r5';SCIENCE_REVISION='ptstable-r1';RUNNER_REVISION='memfd-abi-r5'
PT_SCHEMA='ua3d-base-ptstable-pretrain-r5';FT_SCHEMA='ua3d-base-ptstable-best-r5';INITIAL_SCHEMA=source.INITIAL_SCHEMA

def validate_initial(pack,seed,path):
    from pathlib import Path
    expected=Path(__file__).resolve().parents[2]/'results/ua3d_base_ptstable_20261107/r1/initialization'/f'step0_{seed}.pt'
    if Path(path)!=expected:raise ValueError('r1 initialization source whitelist')
    source.validate_pt(pack,0,seed)
    if pack.get('revision')!='r1':raise ValueError('source initial remains r1')

def validate_pt(p,step,seed=None):
    seed=p.get('seed') if seed is None else seed
    if step!=10000 and step!=5000:raise ValueError('r4 PT step identity')
    if p.get('plan')!=PLAN or p.get('revision')!=REVISION or p.get('science_revision')!=SCIENCE_REVISION or p.get('runner_revision')!=RUNNER_REVISION or p.get('schema')!=PT_SCHEMA or p.get('step')!=step or p.get('seed')!=seed or p.get('seed_fields')!=seed_fields(seed) or p.get('config')!=CONFIG or p.get('fp_prediction') is not False:raise ValueError('r4 PT identity/schema/science/source')
    from pathlib import Path
    expected=Path(__file__).resolve().parents[2]/'results/ua3d_base_ptstable_20261107/r1/initialization'/f'step0_{seed}.pt'
    if p.get('initial')!=str(expected) or p.get('source_initial_revision')!='r1' or p.get('source_initial_schema')!=INITIAL_SCHEMA:raise ValueError('r4 PT original step0 provenance')
    import json
    project=Path(__file__).resolve().parents[2]
    origin=project/'results/ua3d_base_ptstable_20261107/r1/repairs/memfd_abi_r5/cache/manifest.json'
    current=project/'results/ua3d_base_ptstable_20261107/r1/repairs/gpu2_recovery_r8/cache/manifest.json'
    selected=Path(p.get('cache_manifest_source',''))
    if selected not in (origin,current) or (selected==origin and seed!=142):
        # Same-object transfers retain the original manifest for every seed.
        if selected!=origin or not current.exists() or json.loads(current.read_text())['generation']!=json.loads(origin.read_text())['generation']:raise ValueError('registered PT cache source whitelist')
    manifest=json.loads(selected.read_text())
    if p.get('cache_generation')!=manifest['generation']:raise ValueError('actual PT cache generation')
    if p['stream']!=dict(policy='disjoint_modal_v1',B=seed_fields(seed)['B'],counters=[step*6]*3,forward_domain=[0,60000],terminal_counter=60000):raise ValueError('r4 stream endpoint')
    for k,v in p['state_dict'].items():
        if not k.startswith(tuple(n+'.' for n in (*NATIVE,*MODAL,*MASK))) or v.dtype!=torch.float32 or not torch.isfinite(v).all():raise ValueError('r4 PT key/dtype/finite '+k)

def initialize(p,h,task,fold):
    validate_pt(p,10000)
    if h.get('plan')!='UA3D-BASE-STABILIZE-20261105-01' or h.get('schema')!='ua3d-base-stabilize-head-r1' or h.get('task')!=task or h.get('fold')!=fold or h.get('seed')!=20261025+100*TASKS.index(task)+fold:raise ValueError('read-only original head identity')
    model=base.BaseOptFuse(False,ft=FT);wanted={k:v for k,v in p['state_dict'].items() if not k.startswith(('atom_head.','line_head.'))}
    if set(wanted)!={k for k in model.state_dict() if not k.startswith(('head.','fusion.'))}:raise ValueError('PT conversion keys')
    for name in (*NATIVE,*MODAL):
        pre=name+'.';strict_module_state(getattr(model,name),{k[len(pre):]:v for k,v in wanted.items() if k.startswith(pre)})
    strict_module_state(model.head,h['state_dict'])
    if not exact_compare(model.fusion.state_dict(),p['ft_fusion_state'])['equal']:raise ValueError('gate initialization')
    return model
