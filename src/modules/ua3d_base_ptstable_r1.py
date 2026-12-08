"""Explicit independent PT random sources; original BASE science is read only."""
import copy
from contextlib import nullcontext
import torch
from torch import nn
from src.modules import ua3d_base_opt_r6 as base
from src.modules import ua3m_paperfuse as native
from src.modules.ua2d_galformer_pretrain import BondPathO8,MaskedGalformer3D,AlignmentProjection
from src.modules.ua3d_stability import configure,check_det,numerical_state,rng_state,clone_tree,exact_compare,versions
from src.modules.ua2d_p10k_nofp_align import branch_deterministic_rng
from src.modules.ua3d_e3_anchor_r1 import NativeAnchor,optimizer,optimizer_coverage,objective,gradient_coverage
PLAN='UA3D-BASE-PTSTABLE-20261107-01';REVISION='r1'
PT_SCHEMA='ua3d-base-ptstable-pretrain-r1';INITIAL_SCHEMA='ua3d-base-ptstable-initial-r1';FT_SCHEMA='ua3d-base-ptstable-best-r1'
TASKS=native.TASKS;NATIVE=native.NATIVE;MODAL=('A2','A3','fp_encoder','Q2','Q3');MASK=('atom_head','line_head')
GROUPS=('P142_A','P142_B','P242','P342');CANONICAL=('P142_A','P242','P342');SEEDS=dict(P142_A=142,P142_B=142,P242=242,P342=342)
ARMS=('C42','A42','A142','A242');FT_SEEDS=dict(C42=42,A42=42,A142=142,A242=242)
PT=base.pt_config('P_CURRENT_SHARED',.1,0.);FT=copy.deepcopy(base.DEFAULT_FT)
CONFIG=dict(architecture=base.CONFIG,pt=PT,ft=FT,random_mapping='explicit-ptstable-r1',head_seed='20261025+100*task_index+fold')
strict_module_state=native.strict_module_state

def seed_fields(seed):
    if type(seed) is not int or seed not in (42,142,242,342):raise ValueError('PT seed registry')
    return dict(native=seed,main=seed,sample_order=seed,mask_corruption=seed,loader=seed,modal=20261025+seed-42,line_head=20261019+seed-42,B=86400010+1000000*((seed-42)//100))
def modal_seed(seed,branch,k):
    if branch not in (0,1,2) or type(k) is not int or not 0<=k<60000:raise ValueError('finite modal random domain')
    return seed_fields(seed)['B']+(2*k+branch if branch<2 else 120000+k)
def modal_modules(seed):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed_fields(seed)['modal'])
        return nn.ModuleDict(dict(A2=nn.Linear(512,256),A3=nn.Linear(512,256),fp_encoder=nn.Sequential(nn.Linear(2048,512),nn.ReLU(),nn.Dropout(.2),nn.Linear(512,256),nn.ReLU(),nn.Dropout(.2),nn.Linear(256,256)),Q2=nn.Sequential(nn.Linear(256,256),nn.ReLU(),nn.Linear(256,256)),Q3=nn.Sequential(nn.Linear(256,256),nn.ReLU(),nn.Linear(256,256))))

class PTModel(base.BaseOptFuse):
    def __init__(self,seed):
        # An unloaded shell uses the same module shapes; factory is the sole source.
        super().__init__(True,pt=PT);self.pt_seed=seed
    def rng_context(self,branch,device):
        return branch_deterministic_rng(modal_seed(self.pt_seed,branch,self.counters[branch]),device) if self.pretraining else nullcontext()
    def stream_state(self):
        if any(type(k) is not int or not 0<=k<=60000 for k in self.counters):raise ValueError('modal counters')
        return dict(policy='disjoint_modal_v1',B=seed_fields(self.pt_seed)['B'],counters=list(self.counters),forward_domain=[0,60000],terminal_counter=60000)

def fresh_factory(seed):
    fields=seed_fields(seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        # Exactly UA2DGalformerPretrainer order, including discarded projections.
        model=PTModel.__new__(PTModel);nn.Module.__init__(model)
        model.arm='TMOL3M';model.pretraining=True;model.stage='head';model.completed_updates=0;model.counters=[0,0,0];model.pt=copy.deepcopy(PT);model.ft=copy.deepcopy(FT);model.last_diagnostics={};model.pt_seed=seed
        model.o8=BondPathO8(.1,attention_scale_denominator=512)
        model.encoder3d=MaskedGalformer3D(.1,attention_scale_denominator=512)
        model.norm2=nn.LayerNorm(512);model.norm3=nn.LayerNorm(512)
        proj2,proj3=AlignmentProjection(),AlignmentProjection()
        model.atom_head=nn.Sequential(nn.Linear(512,256),nn.GELU(),nn.Linear(256,101))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(fields['line_head']);model.line_head=nn.Sequential(nn.Linear(512,256),nn.GELU(),nn.Linear(256,25755))
        for name,mod in modal_modules(seed).items():setattr(model,name,mod)
        base.set_dropout(model.o8,.1);base.set_dropout(model.encoder3d,.1);base.set_dropout(model.fp_encoder,0.)
        state=clone_tree(model.state_dict());factory_rng=torch.get_rng_state().clone()
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(20261025);fusion=native.Tmol3MGating()
    return state,clone_tree(fusion.state_dict()),factory_rng

def validate_pt(p,step,seed=None):
    seed=p.get('seed') if seed is None else seed
    if p.get('plan')!=PLAN or p.get('revision')!=REVISION or p.get('schema')!=(INITIAL_SCHEMA if step==0 else PT_SCHEMA) or p.get('step')!=step or p.get('seed')!=seed or p.get('seed_fields')!=seed_fields(seed) or p.get('config')!=CONFIG or p.get('fp_prediction') is not False:raise ValueError('PT schema/source/seed')
    if p['stream']!=dict(policy='disjoint_modal_v1',B=seed_fields(seed)['B'],counters=[step*6]*3,forward_domain=[0,60000],terminal_counter=60000):raise ValueError('stream endpoint')
    for k,v in p['state_dict'].items():
        if not k.startswith(tuple(n+'.' for n in (*NATIVE,*MODAL,*MASK))) or v.dtype!=torch.float32 or not torch.isfinite(v).all():raise ValueError('PT key/dtype/finite '+k)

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
