"""Pretraining and native FT contracts for the registered objective comparisons."""
from src.training import seed_policy
import os
import torch
from src.modules import ua3d_base_ptmid_r1 as mid
from scripts.path_degree_fold import ROOT
from scripts.opt_path_pretrain import CACHE,INITIAL
from scripts.opt_pt_data import StudyStream
from scripts.opt_pt_objectives import STUDIES,Objective
from scripts.run_ua3d_base_ptmid_r1 import read

ITEM=os.environ['UNI_OPT_ITEM']
ORDINARY_PT_PLAN='ADD256-GLOBAL42'
PT_ARMS=STUDIES[ITEM]
ARMS=('STANDARD','MIDPOINT','FP_AUX') if ITEM=='18' else PT_ARMS
PLAN=f'UA3D-OPT-{ITEM}-20261124'
OUT=ROOT/'results/ua3d_optimization_20261124'/ITEM/'r1'
SCHEMA=f'ua3d-opt-{ITEM}-native-pt-r1'


def ready():
    meta=CACHE/'metadata.json'
    if not meta.is_file() or read(meta)['status']!='COMPLETE':
        return False
    if ITEM=='19':
        inv=OUT/'sampling/inventory.json'
        return inv.is_file() and read(inv).get('status')=='COMPLETE'
    if ITEM=='13':
        progress=OUT/'views_progress.json'
        return progress.is_file() and read(progress).get('status')=='COMPLETE'
    return True


def initial_model(initial,arm):
    if ITEM=='26' and arm!='WIDE512':
        from scripts.opt_compact import CompactPT
        return CompactPT(initial,arm)
    return Objective(ITEM,arm,initial)


def dataset(arm,prepared,telemetry):
    return StudyStream(ITEM,arm,prepared,telemetry)


def ft_model(arm):
    if ITEM=='26' and arm!='WIDE512':
        from scripts.opt_compact import CompactFT
        return CompactFT(arm)
    return mid.ft_model('MID50')


def initialize_ft(pt,head,task,fold,arm):
    expected_plan = PLAN
    if seed_policy.ordinary() and pt.get('seed_policy') == seed_policy.ORDINARY:
        expected_plan = ORDINARY_PT_PLAN
    if (pt['plan'],pt['schema'],pt['arm'],pt['step'],pt['seed'])!=(expected_plan,SCHEMA,arm,10000,42):
        raise ValueError('native PT endpoint identity')
    if not seed_policy.ordinary() and (head['plan'],head['task'],head['fold'],head['seed'])!=(
            mid.source.PLAN,task,fold,20261025+100*mid.TASKS.index(task)+fold):
        raise ValueError('initial property head identity')
    model=ft_model(arm)
    omit=('atom_head.','line_head.')
    if ITEM=='16':
        omit+=('restore_length.','restore_angle.')
    if ITEM=='18':
        if arm=='MIDPOINT':
            if pt.get('alpha')!=.5 or set(pt.get('parents',{}))!=set(PT_ARMS):
                raise ValueError('midpoint provenance')
        else:
            for key,shape in [('weight',(2048,256)),('bias',(2048,))]:
                tensor=pt['state_dict']['fp_head.'+key]
                if tuple(tensor.shape)!=shape or tensor.dtype!=torch.float32:
                    raise ValueError('temporary fingerprint head schema')
            omit+=('fp_head.',)
    state={k:v for k,v in pt['state_dict'].items() if not k.startswith(omit)}
    state.update({'fusion.'+k:v for k,v in pt['ft_fusion_state'].items()})
    head_state = model.head.state_dict() if seed_policy.ordinary() else head['state_dict']
    state.update({'head.'+k:v for k,v in head_state.items()})
    mid.native.strict_module_state(model,state)
    return model
