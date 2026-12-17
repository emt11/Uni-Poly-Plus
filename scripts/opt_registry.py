"""Registered studies using the common seven-task fine-tuning and formal-TEST engine."""
from src.training import seed_policy
import os
from importlib import import_module
from pathlib import Path
from scripts.path_degree_fold import ROOT, MID, SOURCE, CACHE, DOWN, SPLITS, TASKS, dataset
from scripts.periodic_opt_device import PHYSICAL, PHYSICAL_GPUS, monitored_gpus
from scripts.run_path_degree import accounting as count_folds
from scripts.run_ua3d_base_ptmid_r1 import read
from src.dataset.ua3d_base_scratch3_r1 import loader as native_loader
from src.modules import ua3d_base_ptmid_r1 as mid

ITEM=os.environ['UNI_OPT_ITEM']
# Explicit registry keeps unrelated experiment modules out of fold workers.
MODELS={
    '02':('opt_compose','model'), '03':('opt_fragment','FragmentFuse'),
    '04':('opt_statistics','StatisticsFuse'), '05':('opt_periodic_fp','PeriodicFP'),
    '07':('opt_group_gate','GateFuse'), '08':('opt_bond','BondFuse'),
    '09':('opt_conformers','ConformerFuse'), '10':('opt_vector','VectorFuse'), '11':('opt_factorial','model'),
    '12':('opt_path_pretrain','ft_model'),
    **{i:('opt_pt_suite','ft_model') for i in ('13','14','15','16','17','18','19','26')}, '20':('opt_depth','model'),'21':('opt_rank','model'),
    '22':('opt_ft_loss','model'), '23':('opt_ft_loss','model'), '24':('opt_ema','model'), '25':('opt_missing','model'),
    '27':('opt_residual','model'), '28':('opt_residual','model'),
}
module_name,factory_name=MODELS[ITEM]
study=import_module('scripts.'+module_name)
SCRATCH_ADD256=os.environ.get('UNI_OPT_ADD256_SCRATCH') == '1'
ADD256_RESTORE=getattr(study,'ADD256_RESTORE',False)
if SCRATCH_ADD256 or ADD256_RESTORE:
    devices = (0,1,2,3) if ADD256_RESTORE and study.ADD256_RESTORE_FOUR else (2,)
    if (ITEM != '26' or PHYSICAL_GPUS not in (devices, (PHYSICAL,)) or monitored_gpus() != devices
            or seed_policy.ordinary() or SCRATCH_ADD256 and ADD256_RESTORE):
        raise ValueError('ADD256 fresh PT studies require one active study, historical seeds and registered GPUs')
ARMS=('ADD256',) if SCRATCH_ADD256 else study.ARMS
PRIMARY,CONTROL=ARMS[-1],ARMS[0]
PLAN='UA3D-ADD256-SCRATCH-20261208' if SCRATCH_ADD256 else f'UA3D-OPT-{ITEM}-20261124'
SCHEMA=f'ua3d-opt-{ITEM}-ft-r1'
DIRECTORY=(Path('ua3d_add256_scratch_20261208/r1-gpu2') if SCRATCH_ADD256 else
           Path('ua3d_optimization_20261124')/ITEM/'r1')
if ADD256_RESTORE:
    PLAN = study.PLAN
    DIRECTORY = study.OUT.relative_to(ROOT/'results')
    SCHEMA = 'ua3d-add256-restore-ft-r1'
OUT,LOG=ROOT/'results'/DIRECTORY,ROOT/'logs'/DIRECTORY
PAIRS=[(arm,CONTROL) for arm in ARMS[1:]]+[(PRIMARY,arm) for arm in ARMS[1:-1]]
if ITEM=='27':
    PAIRS.append(('STAT','LATENT'))


def config(arm,task,fold,*,physical_gpu=PHYSICAL,pt_directory=None):
    if arm not in ARMS:
        raise ValueError(arm)
    cfg=dict(plan=PLAN,arm=arm,task=task,fold=fold,ft=mid.FT,seed=42,
             head=str(SOURCE/'initialization/R42_A/heads'/task/f'fold{fold}.pt'),
             head_seed=20261025+100*TASKS.index(task)+fold, batch=24,workers=0,epochs=70,head_epochs=10,
             physical_gpu=physical_gpu,precision='FP32',source_inputs=str(CACHE),source_split=str(SPLITS),
             registration=str(OUT/'registration.md'),selection='earliest strict minimum validation RMSE',schema=SCHEMA)
    seed_policy.fold_config(cfg)
    if ITEM in ('13','14','15','16','17','18','19','26'):
        if pt_directory is None:
            endpoint=read(OUT/'pt_frozen.json')['arms'][arm]['checkpoint']
        else:
            if ITEM != '26' or arm != 'ADD256' or not seed_policy.ordinary():
                raise ValueError('new PT source requires ordinary ADD256 fine-tuning')
            pt_config = read(pt_directory/'config.json')
            receipt = read(pt_directory/'consumption.json')
            if (pt_config['plan'], pt_config['seed_policy'], pt_config['arm'], receipt['status'],
                receipt['completed_updates']) != (study.ORDINARY_PT_PLAN, seed_policy.ORDINARY, arm, 'COMPLETE', 10000):
                raise ValueError('incomplete or mismatched ordinary ADD256 PT')
            endpoint = str(pt_directory/'step10000.pt')
            cfg['pt_seed_policy'] = seed_policy.ORDINARY
        return dict(cfg,pt=endpoint,topology='native two-hop',pretraining_treatment=arm,pt_updates=10000)
    if ITEM in ('27','28'):
        if seed_policy.ordinary():
            cfg.update(residual_projection='model_rng', head_initialization='zeros')
        else:
            cfg['initialization_seed'] = 120200 + int(ITEM)
        parent=study.parent_unit(task,fold)
        return dict(cfg,ft='frozen A plus standardized property residual',pt=str(MID),parent_best=parent['best'],
                    parent_epoch=parent['epoch'],epochs=0 if arm=='A' else 70,
                    head_epochs=0,optimizer='none' if arm=='A' else 'AdamW lr=.001 wd=.02 cosine70 eta_min=1e-6',
                    selection='frozen parent A' if arm=='A' else cfg['selection'])
    if ITEM=='25':
        return dict(cfg,pt=str(MID),topology='native two-hop',mask_probability=.25,training_arm=arm)
    if ITEM=='24':
        return dict(cfg,pt=str(MID),topology='native two-hop',estimator_arm=arm,shared_trajectory='RAW',joint_decay=.99)
    if ITEM in ('22','23'):
        return dict(cfg,pt=str(MID),topology='native two-hop',ft_objective=arm)
    if ITEM=='21':
        return dict(cfg,pt=str(MID),topology='native two-hop',native_update=arm,rank=8,alpha=8)
    if ITEM=='12':
        source=read(OUT/'pt_frozen.json')['arms'][arm]['checkpoint']
        return dict(cfg,pt=source,topology='C',pt_hops=2 if arm=='2H_PT' else 4,pt_updates=10000)
    if ITEM=='11':
        return dict(cfg,pt=str(MID),topology='C' if arm in ('C','CR') else 'native two-hop',g2_shape=arm in ('R','CR'))
    if ITEM in ('03','05','07','08','09','10'):
        return dict(cfg,pt=str(MID),topology='native two-hop',treatment=arm)
    if ITEM=='04':
        return dict(cfg,pt=str(MID),topology='native two-hop',readout=arm,readout_projection=[1024,64,512])
    if ITEM=='02':
        return dict(cfg,pt=str(MID),topology='C',long_bias=arm,extra_offset=-2.,local_token_width=32)
    return dict(cfg,pt=str(MID),topology='native two-hop',joint_native_rule=arm,adjacent_layer_ratio=study.DECAY)


def build_model(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return getattr(study,factory_name)(arm)


def initialize(pt,head,task,fold,arm):
    factory=study.initialize_ft if hasattr(study,'initialize_ft') else study.initialize
    return factory(pt,head,task,fold,arm)


def loader(ds,positions,shuffle=False,seed=42):
    stream=native_loader(ds,positions,shuffle,seed)
    if hasattr(study,'collate'):
        stream.collate_fn=study.collate
    return stream


def optimizer(model,stage,arm):
    if ITEM in ('20','21'):
        return study.optimizer(model,stage,arm)
    return mid.base.optimizer_ft(model,stage)


def layer_diagnostics(model,opt,stage):
    if ITEM=='20' and stage=='joint':
        return study.LayerDiagnostics(model,opt)


def accounting(jobs):
    value=count_folds(jobs, track_stress=ITEM=='25')
    if ITEM in ('12','13','14','15','16','17','18','19','26'):
        state=read(OUT/'pt_frozen.json')
        value['pt_updates']=state['completed_updates']
        value['pt']=state
    return value
