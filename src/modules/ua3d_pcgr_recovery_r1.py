"""New-source identity adapters; BASE and PCGR mathematics are unchanged."""
import torch
from src.modules import ua3d_base_ptstable_r1 as source
from src.modules.ua3d_pcgr_r1 import (Model,PCGR,Gaussian,boundary_field,geometric_loss,balanced,
    ARMS,G_ARMS,S_ARMS,optimizer,optimizer_coverage,gradient_coverage)

PLAN='UA3D-PCGR-RECOVER-20261111-01'
PT_SCHEMA='ua3d-pcgr-recovery-pt-r1';FT_SCHEMA='ua3d-pcgr-recovery-best-r1';SCHEMA=FT_SCHEMA

def validate_pt(package):
    if (package.get('plan'),package.get('schema'),package.get('source_id'),package.get('seed'),package.get('step'))!=(PLAN,PT_SCHEMA,'P142_REC1',142,10000):raise ValueError('new PT identity/schema')
    if package.get('config')!=source.CONFIG or package.get('seed_fields')!=source.seed_fields(142) or package.get('fp_prediction') is not False:raise ValueError('PT recipe/seed/FP role')
    expected=dict(policy='disjoint_modal_v1',B=source.seed_fields(142)['B'],counters=[60000]*3,forward_domain=[0,60000],terminal_counter=60000)
    if package.get('stream')!=expected:raise ValueError('PT exact successful stream endpoint')
    for k,v in package['state_dict'].items():
        if not k.startswith(tuple(n+'.' for n in (*source.NATIVE,*source.MODAL,*source.MASK))) or v.dtype!=torch.float32 or not torch.isfinite(v).all():raise ValueError('PT keys/dtype/finite '+k)

def initialize(pt,head,task,fold,arm):
    validate_pt(pt)
    if (head.get('plan'),head.get('schema'),head.get('task'),head.get('fold'),head.get('seed'))!=(PLAN,'ua3d-pcgr-recovery-head-r1',task,fold,20261025+100*source.TASKS.index(task)+fold):raise ValueError('new HEAD identity/schema')
    base=source.base.BaseOptFuse(False,ft=source.FT)
    wanted={k:v for k,v in pt['state_dict'].items() if not k.startswith(('atom_head.','line_head.'))}
    if set(wanted)!={k for k in base.state_dict() if not k.startswith(('head.','fusion.'))}:raise ValueError('explicit new PT to FT parameter set')
    for name in (*source.NATIVE,*source.MODAL):
        prefix=name+'.';source.strict_module_state(getattr(base,name),{k[len(prefix):]:v for k,v in wanted.items() if k.startswith(prefix)})
    source.strict_module_state(base.head,head['state_dict'])
    if not source.exact_compare(base.fusion.state_dict(),pt['ft_fusion_state'])['equal']:raise ValueError('common gate initial state mismatch')
    return Model(base,arm)
