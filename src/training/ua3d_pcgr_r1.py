"""PCGR full-cohort FT, normal-epoch validation and saved-prediction reporting."""
import gc
import json
import math
import os
from pathlib import Path
import random
import time
import traceback
import numpy as np
import torch
from scripts.bootstrap_ua3d_pcgr_r1 import ROOT,OUT,LOG,CONFIG,read,write,clock,Stop,identity,now,budget,update_plan
from src.dataset import ua3d_pcgr_r1 as d
from src.modules import ua3d_pcgr_r1 as m
from src.modules import ua3d_base_ptstable_r8 as source
from src.training.ua3m_paperfuse import metrics,transform,scaler_validate,save_predictions

def seed_all():
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)

def folder(arm,task,fold):
    mapping=read(OUT/'attempt_map.json')['repaired'] if (OUT/'attempt_map.json').exists() else {}
    return Path(mapping.get(f'{arm}/{task}/{fold}',str(OUT/'finetune'/arm/task/f'fold{fold}')))

def worker_receipt(arm,task,fold):
    dest=folder(arm,task,fold)
    root=OUT if dest.is_relative_to(OUT/'finetune') else dest.parents[3]
    return root/'exits'/f'{arm}-{task}-{fold}.json'

def checkpoint(path,value):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    torch.save(value,tmp);os.replace(tmp,path)

def check_stop():
    if (OUT/'STOP.json').exists():raise Stop('STOPPED_REQUEST',str(read(OUT/'STOP.json')))
    if time.time()>=clock()['training_deadline_unix']:raise Stop('STOPPED_CLOCK','training84h')

def validate_runtime(model):
    source.check_det()
    if model.training and model.base.stage=='head' and any(getattr(model.base,n).training for n in source.NATIVE):raise ValueError('head native eval required')
    if any(p.dtype!=torch.float32 for p in model.parameters()):raise ValueError('FP32 model parameters')
    for name,value in ((model.base.o8,0.),(model.base.encoder3d,0.),(model.base.fp_encoder,.2),(model.base.head,.5)):
        if any(isinstance(mod,torch.nn.Dropout) and mod.p!=value for mod in name.modules()):raise ValueError('registered dropout')

def query_cost(batch,arm):
    n=sum(x is not None for x in batch.geometry)
    return 0 if arm=='B0_MATCH' else n*(256 if arm=='C00' else 512)

def sample_geometry(output,geometry,arm):
    if output is None or arm in ('B0_MATCH','C00'):return []
    items=[]
    for j,index in enumerate(output['rows']):
        g=geometry[index];truth=g['dstar'][256:].detach().cpu().numpy().astype(np.float64)
        near=np.abs(truth)<=.5;sign=np.abs(truth)>=.05;inside=truth<0
        value=dict(structure_id=g['structure_id'],queries=len(truth),near_points=int(near.sum()),sign_points=int(sign.sum()))
        if arm in m.G_ARMS:
            log_density=output['log_density'][j].detach().cpu().numpy().astype(np.float64)
            teacher=g['teacher'][256:].detach().cpu().numpy().astype(np.float64)
            value['density_log_mae']=float(np.abs(log_density-teacher).mean())
        if arm in m.S_ARMS:
            sdf=output['sdf'][j].detach().cpu().numpy().astype(np.float64)
            value['sdf_mae']=float(np.abs(sdf-truth).mean())
            value['near_sdf_mae']=float(np.abs(sdf[near]-truth[near]).mean()) if near.any() else None
        for prefix,prob in [('g',torch.sigmoid(output['logit'][j]).detach().cpu().numpy() if arm in m.G_ARMS else None),
                            ('s',torch.sigmoid(-output['sdf'][j]/.2).detach().cpu().numpy() if arm in m.S_ARMS else None)]:
            if prob is None:continue
            value[prefix+'_sign_accuracy']=float(((prob[sign]>=.5)==inside[sign]).mean()) if sign.any() else None
            bins=np.minimum((prob*10).astype(int),9);ece=0.
            for b in range(10):
                selected=bins==b
                if selected.any():ece+=selected.mean()*abs(float(prob[selected].mean())-float(inside[selected].mean()))
            value[prefix+'_occupancy_ece']=float(ece)
        items.append(value)
    return items

def geometry_summary(items):
    if not items:return dict(applicable=False,samples=0,unique_structures=0)
    byid={}
    for x in items:byid.setdefault(x['structure_id'],[]).append(x)
    values={}
    for sid,entries in byid.items():
        keys=set().union(*(e.keys() for e in entries))-{'structure_id'}
        values[sid]={k:float(np.mean([e[k] for e in entries if e.get(k) is not None])) for k in keys if any(e.get(k) is not None for e in entries)}
        values[sid]['occurrences']=len(entries)
    keys=set().union(*(e.keys() for e in values.values()))-{'occurrences'}
    return dict(applicable=True,samples=len(items),unique_structures=len(values),repeated_occurrences=len(items)-len(values),
                per_structure=values,mean={k:float(np.mean([v[k] for v in values.values() if k in v])) for k in keys})

def worker(arm,task,fold):
    if not os.environ.get('TMUX') or os.environ.get('CUDA_VISIBLE_DEVICES')!='2' or os.environ.get('WORLD_SIZE')!='1':raise ValueError('tmux/GPU2/world1 required')
    source.configure('DET')
    if torch.cuda.device_count()!=1:raise ValueError('one visible physical GPU2')
    cfg=read(CONFIG);dest=folder(arm,task,fold);dest.mkdir(parents=True,exist_ok=False)
    state=dict(ft_starts=1,ft_complete=0,epochs_started=0,completed_epochs=0,attempted_updates=0,completed_updates=0,
        train_presentations=0,validation_presentations=0,sample_queries=0,tower_queries=0,status='RUNNING',identity=identity(),started_unix=time.time(),
        arm=arm,task=task,fold=fold,epoch_open=False)
    write(dest/'consumption.json',state)
    unitcfg=dict(**cfg,arm=arm,task=task,fold=fold,pt_source=cfg['pt'],head_source=str(Path(cfg['heads'])/task/f'fold{fold}.pt'),
        geometry_supervision='current fold train only',BEST='first strict minimum original-unit validation RMSE')
    unitcfg['execution_revision']=os.environ.get('PCGR_EXECUTION_REVISION','r1')
    write(dest/'config.json',unitcfg);ds=None;model=None
    try:
        check_stop();pt=torch.load(ROOT/cfg['pt'],map_location='cpu',weights_only=False)
        head=torch.load(ROOT/cfg['heads']/task/f'fold{fold}.pt',map_location='cpu',weights_only=False)
        source.validate_pt(pt,10000,142)
        mapping=read(OUT/'geometry/mapping.json')
        ds=d.make_data(task,fold,ROOT/cfg['structure'],ROOT/cfg['split'],ROOT/cfg['input_cache'],OUT/'geometry/structures',mapping,arm)
        scaler=read(OUT/f'inputs/scalers/{task}/fold{fold}.json');scaler_validate(ds.raw_targets,ds.train,scaler)
        ds.targets=transform(ds.raw_targets,scaler);write(dest/'scaler.json',scaler)
        seed_all();model=m.initialize(pt,head,task,fold,arm);model.to('cuda:0')
        write(dest/'initialization.json',dict(strict_source_conversion=True,pt_schema=pt['schema'],head_schema=head['schema'],head_seed=head['seed'],
            seed=42,loader_seed=42,pcgr_seed=20261111,pcgr_rng_isolated=True,versions=source.versions(),numerical=source.check_det(),
            total_parameters=sum(p.numel() for p in model.parameters()),base_parameters=sum(p.numel() for p in model.base.parameters()),
            new_parameters=sum(p.numel() for p in model.pcgr.parameters()) if hasattr(model,'pcgr') else 0))
        del pt,head;gc.collect();train=d.loader(ds,ds.train,True);validation=d.loader(ds,ds.validation)
        seed_all();best=None;best_rmse=math.inf;epoch=0;all_grad_names=set()
        with (dest/'history.jsonl').open('x') as history:
            for stage,epochs in [('head',10),('joint',60)]:
                opt,groups,coverage=m.optimizer(model,stage)
                scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=10,eta_min=3e-5) if stage=='head' else torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt,T_0=10,T_mult=1,eta_min=1e-6)
                for se in range(epochs):
                    check_stop();epoch+=1;torch.cuda.synchronize();tick=time.monotonic()
                    state.update(epochs_started=state['epochs_started']+1,epoch=epoch,stage=stage,epoch_open=True)
                    write(dest/'consumption.json',state)
                    ds.epoch=epoch;ds.training_queries=True;model.train();validate_runtime(model)
                    m.optimizer_coverage(model,opt,stage);rates=[g['lr'] for g in opt.param_groups];losses=[];parts_all=[];clips=[];order=[];grad_summary=None
                    max_atoms=0
                    for batch in train:
                        check_stop();batch=batch.to('cuda:0');opt.zero_grad(set_to_none=True)
                        count=len(batch.y);queries=query_cost(batch,arm)
                        order.extend(batch.original_rows)
                        state['attempted_updates']+=1;state['train_presentations']+=count
                        state['sample_queries']+=queries;state['tower_queries']+=2*queries
                        write(dest/'consumption.json',state)
                        loss,parts=model.training_loss(batch)
                        if not torch.isfinite(loss):raise Stop('STOPPED_NONFINITE','training loss')
                        loss.backward();grad_summary=m.gradient_coverage(model,stage,batch.three_d is not None)
                        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
                        opt.step();state['completed_updates']+=1;write(dest/'consumption.json',state)
                        losses.append(float(loss.detach()));parts_all.append({k:float(v.detach()) for k,v in parts.items()});clips.append(float(norm))
                        all_grad_names.update(n for n,p in model.named_parameters() if p.requires_grad and p.grad is not None)
                        if batch.geometry:max_atoms=max(max_atoms,max((len(g['pos']) for g in batch.geometry if g is not None),default=0))
                    scheduler.step();torch.cuda.synchronize();train_seconds=time.monotonic()-tick
                    ds.training_queries=False;model.eval();validate_runtime(model);truth=[];prediction=[];geom=[]
                    with torch.no_grad():
                        for batch in validation:
                            check_stop();batch=batch.to('cuda:0');n=len(batch.y);queries=query_cost(batch,arm)
                            state['validation_presentations']+=n;state['sample_queries']+=queries;state['tower_queries']+=2*queries
                            write(dest/'consumption.json',state)
                            pred,_,_=model.predict(batch)
                            if not torch.isfinite(pred).all():raise Stop('STOPPED_NONFINITE','validation prediction')
                            truth.append(batch.y.view(-1).cpu().numpy());prediction.append(pred.cpu().numpy())
                            geom.extend(sample_geometry(model.last_geometry,batch.geometry,arm))
                    y=transform(np.concatenate(truth),scaler,True);pred=transform(np.concatenate(prediction),scaler,True);met=metrics(y,pred)
                    if not all(np.isfinite(v) for v in met.values()):raise Stop('STOPPED_NONFINITE','validation metric')
                    gs=geometry_summary(geom)
                    if met['rmse']<best_rmse:
                        best_rmse=met['rmse'];best=dict(best_epoch=epoch,best_stage=stage,**met)
                        checkpoint(dest/'best.pt',dict(schema=m.SCHEMA,plan=cfg['plan'],revision='r1',config=unitcfg,scaler=scaler,BEST=best,state_dict=source.clone_tree(model.state_dict())))
                        save_predictions(dest/'validation_predictions.npz',ds,y,pred,best_epoch=epoch,role=np.array('validation'),formal_TEST=np.array(0))
                        write(dest/'geometry_metrics.json',dict(BEST=best,**gs))
                    state['completed_epochs']+=1;state['epoch_open']=False
                    state.update(gpu_peak_allocated=torch.cuda.max_memory_allocated(),gpu_peak_reserved=torch.cuda.max_memory_reserved(),
                                 elapsed_seconds=time.time()-state['started_unix'],max_atoms_observed=max(state.get('max_atoms_observed',0),max_atoms))
                    rec=dict(epoch=epoch,stage=stage,stage_epoch=se+1,learning_rates=rates,optimizer_groups=groups,optimizer_coverage=coverage,
                        training_original_rows=order,
                        loss=float(np.mean(losses)),components={k:float(np.mean([p[k] for p in parts_all])) for k in parts_all[0]},
                        clip_norm_max=max(clips),gradient_coverage=grad_summary,validation=met,geometry={k:v for k,v in gs.items() if k!='per_structure'},
                        training_seconds=train_seconds,seconds=time.monotonic()-tick,gpu_peak_allocated=state['gpu_peak_allocated'],gpu_peak_reserved=state['gpu_peak_reserved'],
                        max_atoms_observed=state['max_atoms_observed'],completed_updates=state['completed_updates'],sample_queries=state['sample_queries'])
                    # Retain the current exact resume while a canonical fit is active.
                    checkpoint(dest/'resume.pt',dict(schema='ua3d-pcgr-resume-r1',config=unitcfg,scaler=scaler,state_dict=source.clone_tree(model.state_dict()),
                        optimizer=source.clone_tree(opt.state_dict()),scheduler=source.clone_tree(scheduler.state_dict()),rng=source.rng_state(),
                        loader_generator=train.generator.get_state().clone(),epoch=epoch,stage=stage,stage_epoch=se+1,next_epoch=epoch+1,
                        best=best,best_rmse=best_rmse,consumption=state.copy(),epoch_boundary=True,sampler_position='end_of_epoch'))
                    history.write(json.dumps(rec,allow_nan=False)+'\n');history.flush();write(dest/'consumption.json',state);write(dest/'progress.json',rec)
                    print(json.dumps(dict(arm=arm,task=task,fold=fold,epoch=epoch,seconds=rec['seconds'],validation=met)),flush=True)
        if state['completed_updates']!=70*len(train) or state['completed_epochs']!=70:raise Stop('STOPPED_INCOMPLETE','canonical FT counts')
        write(dest/'gradient_coverage.json',dict(parameter_names_ever_with_gradient=sorted(all_grad_names),elements_ever_with_gradient=sum(p.numel() for n,p in model.named_parameters() if n in all_grad_names),
            all_updates_finite=True,losses_and_gradients_checked_every_update=True))
        write(dest/'metrics.json',dict(status='COMPLETE',config=unitcfg,scaler=scaler,BEST=best,validation='shared development',formal_TEST=0))
        state.update(status='COMPLETE',ft_complete=1,ended_unix=time.time(),elapsed_seconds=time.time()-state['started_unix'])
        write(dest/'consumption.json',state)
    except BaseException as exc:
        state.update(status='FAILED',error=str(exc),failure_status=getattr(exc,'status','STOPPED_ENGINEERING'),traceback=traceback.format_exc(),ended_unix=time.time())
        write(dest/'consumption.json',state);raise
    finally:
        if ds:ds.close()

def recompute_saved():
    cfg=read(CONFIG);scores={};geom={};units={}
    for arm in m.ARMS:
        scores[arm]={};geom[arm]={}
        for task in cfg['tasks']:
            folds=[];gfolds=[]
            for fold in range(5):
                p=folder(arm,task,fold)
                with np.load(p/'validation_predictions.npz',allow_pickle=False) as f:met=metrics(f['y_true'],f['y_pred'])
                value=read(p/'metrics.json')
                if value['status']!='COMPLETE':raise ValueError('incomplete canonical metric')
                folds.append(met['r2']);units[f'{arm}/{task}/{fold}']=dict(path=str(p),**met,BEST=value['BEST'])
                g=read(p/'geometry_metrics.json')
                if g['applicable']:gfolds.append(g)
            scores[arm][task]=dict(folds=folds,mean=float(np.mean(folds)),std=float(np.std(folds,ddof=1)))
            if gfolds:
                keys=set().union(*(g['mean'].keys() for g in gfolds))
                geom[arm][task]=dict(mean={k:float(np.mean([g['mean'][k] for g in gfolds if k in g['mean']])) for k in keys},
                    samples=sum(g['samples'] for g in gfolds),unique_structures_per_fold=sum(g['unique_structures'] for g in gfolds),
                    repeated_occurrences=sum(g['repeated_occurrences'] for g in gfolds))
        scores[arm]['macro']=float(np.mean([scores[arm][t]['mean'] for t in cfg['tasks']]))
        if geom[arm]:
            keys=set().union(*(g['mean'].keys() for g in geom[arm].values()))
            geom[arm]['macro']={k:float(np.mean([g['mean'][k] for g in geom[arm].values() if k in g['mean']])) for k in keys}
    return scores,geom,units

def gates(scores,geom):
    tasks=read(CONFIG)['tasks'];macro={a:scores[a]['macro'] for a in m.ARMS};g=geom['GSC11']['macro']
    checks=dict(gsc_vs_b0=macro['GSC11']-macro['B0_MATCH']>=.005,gsc_vs_c00=macro['GSC11']-macro['C00']>=.003,
        gsc_vs_gs=macro['GSC11']-macro['GS11']>=.001,gs_vs_g=macro['GS11']-macro['G10']>=.001,gs_vs_s=macro['GS11']-macro['S01']>=.001,
        per_task_floor=all(scores['GSC11'][t]['mean']-scores['B0_MATCH'][t]['mean']>=-.020 for t in tasks),
        near_sdf_mae=g['near_sdf_mae']<=.20,g_sign_accuracy=g['g_sign_accuracy']>=.90,s_sign_accuracy=g['s_sign_accuracy']>=.90)
    return checks

def summarize():
    scores,geom,units=recompute_saved();checks=gates(scores,geom);b=budget()
    if b['ft_complete']!=210 or b['completed_updates']!=336000 or b['completed_epochs']!=14700:raise Stop('STOPPED_INCOMPLETE','matrix accounting')
    comparisons=dict(macro_deltas={f'{a}-{b}':scores[a]['macro']-scores[b]['macro'] for a,b in [('GSC11','B0_MATCH'),('GSC11','C00'),('GSC11','GS11'),('GS11','G10'),('GS11','S01')]},
        four_cell=scores['GS11']['macro']-scores['G10']['macro']-scores['S01']['macro']+scores['C00']['macro'],
        consistency_per_fold={t:[a-b for a,b in zip(scores['GSC11'][t]['folds'],scores['GS11'][t]['folds'])] for t in read(CONFIG)['tasks']},
        historical_BASE_reference=.804675462276949,historical_BASE_validation_differences_are_not_matched_formal_performance=True)
    write(OUT/'paired_deltas.json',comparisons);write(OUT/'geometry_metrics.json',geom)
    value=dict(scores=scores,geometry=geom,units=units,checks=checks,research_numeric_gates=all(checks.values()),validation_matrix_complete=True,
        dual_field_followup_supported=None,execution_complete=False,final_cpu='PENDING',validation='shared development',budget=b,
        formal_TEST=0,freeze=0,FINAL=None,performance_pass=None,matched_performance_pass=None,cross_pt_stability_pass=None,target_met=None,
        formal_status='未完成/不可比较',independent_review='PENDING')
    write(OUT/'summary.json',value);return value

def deliver(cpu_pass):
    s=read(OUT/'summary.json');supported=bool(cpu_pass and s['research_numeric_gates'])
    status='VALIDATION_COMPLETE_FOLLOWUP_SUPPORTED' if supported else 'STOPPED_VALIDATION_GATE'
    update_plan(status,'delivery','210 fits完整；最终CPU核验通过；共享validation研究门禁'+('通过' if supported else '失败'))
    s.update(dual_field_followup_supported=supported,execution_complete=True,final_cpu='PASSED' if cpu_pass else 'FAILED',budget=budget(),status=status)
    write(OUT/'summary.json',s)
    v=read(OUT/'status.json');v.update(execution_complete=True,validation_matrix_complete=True,dual_field_followup_supported=supported,implementation_complete=True)
    write(OUT/'status.json',v);write(OUT/'delivery.json',s)
    lines=['# UA3D-PCGR-20261111-01 / proposal-r1 / execution-r1',
        '',f'状态：{status}；实现与首轮矩阵完成，independent_review=PENDING。',
        '正式性能：未完成/不可比较；FINAL=null、freeze=0、formal_TEST=0。',
        '', '| arm | validation macro R² |','|---|---:|']
    lines.extend(f'| {a} | {s["scores"][a]["macro"]:.3f} |' for a in m.ARMS)
    lines.extend(['','全精度、逐任务/折、几何统计和门禁见 summary.json、paired_deltas.json、geometry_metrics.json。',
        '累计消费见 budget.json；真实子进程退出见 exits/；外层 shell 收据在启动器返回后落盘。',
        '仅使用P142_A单PT来源；全队列含15条缺失3D；共享开发validation不替代正式TEST或跨PT稳定性。',
        '当前完整resume在fit成功且OS exit=0后退役，仅保留BEST与退役收据，以满足96GiB训练产物上限。R2—R5未执行。'])
    (OUT/'delivery_summary.md').write_text('\n'.join(lines)+'\n')
    history=ROOT/'PROJECT_HISTORY.md'
    with history.open('a') as f:f.write(f'\n## {now()} — UA3D-PCGR-20261111-01 / execution-r1\n\n'
        f'首轮六臂210 fits validation完成，状态{status}；研究准入={supported}，independent_review=PENDING。'
        '保留5875记录/15缺失3D，复用P142_A与登记HEAD；受控比较为连续Gaussian/SDF及一致性注入。'
        f'无冻结/正式TEST；正式性能未完成/不可比较；指定BASE身份不变。证据：results/ua3d_pcgr_20261111/r1/delivery_summary.md、summary.json、budget.json、exits/。\n')
