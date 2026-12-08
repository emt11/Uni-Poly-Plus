"""Complete-3D FT42: B_BASE and one half-joint-lr policy, SP=0."""
import copy
from src.modules import ua3d_base_ptstable_r8 as source
from src.modules.ua3d_base_ptstable_r8 import (
 torch,base,native,configure,check_det,numerical_state,rng_state,clone_tree,
 exact_compare,versions,seed_fields,optimizer_coverage,objective,gradient_coverage,
 strict_module_state,TASKS,NATIVE,MODAL,MASK,GROUPS,CANONICAL,SEEDS,PT,validate_pt)
PLAN='UA3D-BASE-FT42-20261109-01'
REVISION='r1'
SCIENCE_REVISION='complete3d-ft42-r1'
RUNNER_REVISION='gpu2-ft42-io-binding-r2'
PT_SCHEMA=source.PT_SCHEMA
FT_SCHEMA='ua3d-base-ft42-best-r1'
ARMS=('B_BASE','H_HALF')
FORMAL_ARMS=ARMS
FT_SEEDS={a:42 for a in ARMS}
FT=copy.deepcopy(source.FT)
CONFIG=copy.deepcopy(source.CONFIG)

def policy_ft(arm):
 if arm not in ARMS:raise ValueError('unregistered policy')
 ft=copy.deepcopy(FT);ft['joint_lr']*=.5 if arm=='H_HALF' else 1.
 return ft

def initialize(pack,head,task,fold,arm):
 model=source.initialize(pack,head,task,fold);model.ft=policy_ft(arm)
 return model

def optimizer(model,stage,arm):
 if model.ft!=policy_ft(arm):raise ValueError('policy recipe mismatch')
 opt,groups=source.optimizer(model,stage,False)
 if stage=='joint':
  if [g['name'] for g in opt.param_groups]!=['native','modal_fusion_head']:raise ValueError('joint groups')
  factor=.5 if arm=='H_HALF' else 1.
  for actual,record,lr in zip(opt.param_groups,groups,[1e-4,1e-3]):
   actual['lr']=lr*factor;record['lr']=actual['lr']
 optimizer_coverage(model,opt,stage,False)
 return opt,groups
