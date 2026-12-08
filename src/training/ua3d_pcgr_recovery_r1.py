"""Full matched recovery FT and validation-only saved-prediction reporting."""
import gc,json,math,os,random,time,traceback
from pathlib import Path
import numpy as np
import torch
from scripts.bootstrap_ua3d_pcgr_recovery_r1 import ROOT,OUT,LOG,ASSET,CONFIG,PLAN,read,write,clock,Stop,identity,now,budget,update_plan
from src.dataset import ua3d_pcgr_recovery_r1 as d
from src.modules import ua3d_pcgr_recovery_r1 as m
from src.modules import ua3d_base_ptstable_r1 as source
from src.training.ua3m_paperfuse import metrics,transform,scaler_validate,save_predictions

def folder(arm,task,fold):
    mapping=read(OUT/'canonical_attempts.json')['units']
    return Path(mapping[f'{arm}/{task}/{fold}']['path'])

def worker_receipt(arm,task,fold):return folder(arm,task,fold)/'exit.json'

def check_stop():
    if (OUT/'STOP.json').exists():raise Stop('STOPPED_REQUEST',str(read(OUT/'STOP.json')))
    if time.time()>=clock()['training_deadline_unix']:raise Stop('STOPPED_CLOCK','FT84h')


def seed_all():
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)

def checkpoint(path,value):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    with tmp.open('wb',buffering=8*1024**2) as stream:torch.save(value,stream)
    os.replace(tmp,path)

def validate_runtime(model):
    source.check_det()
    if model.base.ft!=read(CONFIG)['ft']:raise ValueError('actual BASE FT recipe mismatch')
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
        for name in ('log_density','logit','sdf'):
            if name in output and not torch.isfinite(output[name][j]).all():raise Stop('STOPPED_NONFINITE','validation geometry '+name)
        g=geometry[index];truth=g['dstar'][256:].detach().cpu().numpy().astype(np.float64)
        near=np.abs(truth)<=.5;sign=np.abs(truth)>=.05;inside=truth<0
        value=dict(structure_id=g['structure_id'],queries=len(truth),near_points=int(near.sum()),sign_points=int(sign.sum()))
        if arm in m.G_ARMS:
            log_density=output['log_density'][j].detach().cpu().numpy().astype(np.float64)
            teacher=g['teacher'][256:].detach().cpu().numpy().astype(np.float64)
            value['density_log_mae']=stratified_mean(np.abs(log_density-teacher).mean(-1))
        if arm in m.S_ARMS:
            sdf=output['sdf'][j].detach().cpu().numpy().astype(np.float64)
            value['sdf_mae']=stratified_mean(np.abs(sdf-truth))
            value['near_sdf_mae']=stratified_mean(np.abs(sdf-truth),near)
        for prefix,prob in [('g',torch.sigmoid(output['logit'][j]).detach().cpu().numpy() if arm in m.G_ARMS else None),
                            ('s',torch.sigmoid(-output['sdf'][j]/.2).detach().cpu().numpy() if arm in m.S_ARMS else None)]:
            if prob is None:continue
            value[prefix+'_sign_accuracy']=stratified_mean((prob>=.5)==inside,sign)
            eces=[]
            for block in (slice(0,128),slice(128,192),slice(192,256)):
                p=prob[block];target=inside[block];bins=np.minimum((p*10).astype(int),9);ece=0.
                for b in range(10):
                    selected=bins==b
                    if selected.any():ece+=selected.mean()*abs(float(p[selected].mean())-float(target[selected].mean()))
                eces.append(ece)
            value[prefix+'_occupancy_ece']=float(np.mean(eces))
        items.append(value)
    return items

def stratified_mean(values,mask=None):
    mask=np.ones(len(values),bool) if mask is None else np.asarray(mask,bool)
    means=[float(np.asarray(values)[block][mask[block]].mean()) for block in (slice(0,128),slice(128,192),slice(192,256)) if mask[block].any()]
    return float(np.mean(means)) if means else None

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
    unitcfg['execution_revision']=os.environ.get('PCGR_EXECUTION_REVISION','r1')+'+io_buffer_r7'
    unitcfg['checkpoint_io']=dict(revision='io_buffer_r7',buffer_bytes=8*1024**2,complete_resume_every_epoch=True,atomic_replace=True,source_snapshot=str(OUT/'repairs/io_buffer_r7/source_after.py'))
    write(dest/'config.json',unitcfg);ds=None;model=None
    try:
        check_stop();pt=torch.load(ROOT/cfg['pt'],map_location='cpu',weights_only=False)
        head=torch.load(ROOT/cfg['heads']/task/f'fold{fold}.pt',map_location='cpu',weights_only=False)
        m.validate_pt(pt)
        mapping=read(ASSET/'geometry/mapping.json')
        ds=d.make_data(task,fold,ROOT/cfg['structure'],ROOT/cfg['split'],ROOT/cfg['input_cache'],ASSET/'geometry/structures',mapping,arm)
        scaler=read(ASSET/f'inputs/scalers/{task}/fold{fold}.json');scaler_validate(ds.raw_targets,ds.train,scaler)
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
                    rec['seconds']=time.monotonic()-tick
                    history.write(json.dumps(rec,allow_nan=False)+'\n');history.flush();write(dest/'consumption.json',state);write(dest/'progress.json',rec)
                    print(json.dumps(dict(arm=arm,task=task,fold=fold,epoch=epoch,seconds=rec['seconds'],validation=met)),flush=True)
        if state['completed_updates']!=70*len(train) or state['completed_epochs']!=70:raise Stop('STOPPED_INCOMPLETE','canonical FT counts')
        write(dest/'gradient_coverage.json',dict(parameter_names_ever_with_gradient=sorted(all_grad_names),elements_ever_with_gradient=sum(p.numel() for n,p in model.named_parameters() if n in all_grad_names),
            all_updates_finite=True,losses_and_gradients_checked_every_update=True))
        write(dest/'metrics.json',dict(status='COMPLETE',config=unitcfg,scaler=scaler,BEST=best,validation='shared development',formal_TEST=0))
        state.update(status='COMPLETE',ft_complete=1,ended_unix=time.time(),elapsed_seconds=time.time()-state['started_unix'])
        write(dest/'consumption.json',state)
    except BaseException as exc:
        failure_status=getattr(exc,'status','STOPPED_NONFINITE' if isinstance(exc,FloatingPointError) else 'STOPPED_ENGINEERING')
        if isinstance(exc,ValueError) and any(s in str(exc).lower() for s in ('identity','schema','provenance','nonfinite','mismatch','finite')):failure_status='STOPPED_SOURCE'
        if any(s in str(exc).lower() for s in ('non-finite','nonfinite')):failure_status='STOPPED_NONFINITE'
        state.update(status='FAILED',error=str(exc),failure_status=failure_status,traceback=traceback.format_exc(),ended_unix=time.time())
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
    exception=read(OUT/'authorization/resource_scope_r9.json')
    if exception.get('accepted') is not True:raise Stop('STOPPED_RESOURCE_CONTRACT','historical R0 resource exception not accepted')
    scores,geom,units=recompute_saved();checks=gates(scores,geom);b=budget()
    if b['ft_complete']!=210:raise Stop('STOPPED_INCOMPLETE','210 canonical fits')
    canonical=[read(folder(a,t,f)/'consumption.json') for a in m.ARMS for t in read(CONFIG)['tasks'] for f in range(5)]
    if sum(x['completed_updates'] for x in canonical)!=336000 or sum(x['completed_epochs'] for x in canonical)!=14700:raise Stop('STOPPED_INCOMPLETE','canonical epoch/update coverage')
    comparisons=dict(macro_deltas={f'{a}-{b}':scores[a]['macro']-scores[b]['macro'] for a,b in [('GSC11','B0_MATCH'),('GSC11','C00'),('GSC11','GS11'),('GS11','G10'),('GS11','S01')]},
        four_cell=scores['GS11']['macro']-scores['G10']['macro']-scores['S01']['macro']+scores['C00']['macro'],
        consistency_per_fold={t:[a-b for a,b in zip(scores['GSC11'][t]['folds'],scores['GS11'][t]['folds'])] for t in read(CONFIG)['tasks']},
        historical_BASE_reference=.804675462276949,historical_BASE_validation_difference_is_not_formal_performance=True)
    costs={}
    for a in m.ARMS:
        states=[read(folder(a,t,f)/'consumption.json') for t in read(CONFIG)['tasks'] for f in range(5)]
        initial=[read(folder(a,t,f)/'initialization.json') for t in read(CONFIG)['tasks'] for f in range(5)]
        costs[a]=dict(worker_seconds=sum(x['elapsed_seconds'] for x in states),max_gpu_reserved=max(x['gpu_peak_reserved'] for x in states),
            sample_queries=sum(x['sample_queries'] for x in states),tower_queries=sum(x['tower_queries'] for x in states),
            parameters=initial[0]['total_parameters'],gradient_elements=[read(folder(a,t,f)/'gradient_coverage.json')['elements_ever_with_gradient'] for t in read(CONFIG)['tasks'] for f in range(5)])
    write(OUT/'paired_deltas.json',comparisons);write(OUT/'geometry_metrics.json',geom);write(OUT/'costs.json',costs)
    value=dict(plan=PLAN,source_id='P142_REC1',scores=scores,geometry=geom,units=units,checks=checks,costs=costs,
        research_numeric_gates=all(checks.values()),validation_matrix_complete=True,dual_field_followup_supported=None,execution_complete=False,final_cpu='PENDING',
        validation='shared development',budget=b,formal_TEST=0,freeze=0,FINAL=None,performance_pass=None,matched_performance_pass=None,cross_pt_stability_pass=None,target_met=None,
        formal_status='未完成/不可比较',independent_review='PENDING',R0_resource_contract_pass=False,resource_exception='ACCEPTED_LIMITED',resource_exception_authorization=str(OUT/'authorization/resource_scope_r9.json'))
    write(OUT/'summary.json',value);return value

def deliver():
    receipts=[read(p) for p in (OUT/'exits').glob('final_cpu-*.json')]
    if not any(r['exit']==0 for r in receipts) and not (OUT/'final_cpu/rechecks_complete.json').exists():raise Stop('STOPPED_FINAL_CPU','actual final suite/rechecks have not passed')
    s=read(OUT/'summary.json');supported=bool(s['research_numeric_gates']);status='VALIDATION_COMPLETE_FOLLOWUP_SUPPORTED' if supported else 'STOPPED_VALIDATION_GATE'
    update_plan(status,'DELIVERY','210 fits及最终相关CPU核验完整；共享validation研究准入'+('通过' if supported else '失败'))
    s.update(status=status,dual_field_followup_supported=supported,execution_complete=True,final_cpu='PASSED',budget=budget())
    write(OUT/'summary.json',s);write(OUT/'delivery.json',s)
    v=read(OUT/'status.json');v.update(execution_complete=True,validation_matrix_complete=True,implementation_complete=True,dual_field_followup_supported=supported)
    write(OUT/'status.json',v)
    from scripts.bootstrap_ua3d_pcgr_recovery_r1 import FILES
    lines=[f'# {PLAN} / proposal-r1','','状态：'+status+'；independent_review=PENDING。',
        'R0重建无标签来源，唯一BASE PT P142_REC1完成10K，35HEAD及六臂210 canonical FT完整。',
        '正式性能：未完成/不可比较；FINAL=null、freeze=0、formal_TEST=0。','','| arm | validation macro R² |','|---|---:|']
    lines.extend(f'| {a} | {s["scores"][a]["macro"]:.3f} |' for a in m.ARMS)
    lines.extend(['','全部精度、逐任务/折、几何及门禁：summary.json、paired_deltas.json、geometry_metrics.json。',
        '旧消费/证据缺失标记和原时钟未重置；预算、实际退出及资源见budget.json、exits/、resources.jsonl。',
        '新PT/网格不视为已核对原删除产物的逐位恢复；旧partial fits未复用；单PT来源不构成跨PT稳定性或独立盲测证据。',
        '未执行正式TEST或原后续R2—R5。','','修改文件：',*['- '+p for p in FILES]])
    lines.extend(['','R0历史资源偏差：观测11进程超过原总数8；用户明确接受限定偏差后继续。原偏差保留，不改写为历史合规。',
        '授权：authorization/resource_scope_r9.json；未来资产入口5 worker＋3管理＝8，未重建资产。',
        'costs.json的worker_seconds为canonical fits之和；累计失败、恢复、等待与原消费以budget.json及原t0计算。'])
    overlap=read(ASSET/'source_registry.json')['pt_downstream_overlap']
    if overlap.get('normalized_smiles_report_delayed_after_R0'):
        lines.extend(['','登记时点偏差：规范化SMILES重叠报告在R0完成及PT启动后补齐；逐行key/SMILES准入已在R0通过。',
            f'有效PT池910756与下游规范化SMILES重叠={overlap["normalized_smiles_overlap"]}；未改变PT池、轨迹或缓存。证据：{overlap["normalized_smiles_receipt"]}。'])
        plan=ROOT/'CURRENT_PLAN.md'
        with plan.open('a') as f:f.write('\n恢复登记时点偏差：规范化SMILES重叠报告晚于R0/早于FT补齐，重叠='+str(overlap['normalized_smiles_overlap'])+'；PT池/轨迹未改变。证据：'+overlap['normalized_smiles_receipt']+'。\n')
    (OUT/'delivery_summary.md').write_text('\n'.join(lines)+'\n')
    with (ROOT/'PROJECT_HISTORY.md').open('a') as f:f.write(f'\n## {now()} — {PLAN} / proposal-r1\n\n'
        f'状态{status}，研究准入={supported}；共同新来源P142_REC1 seed142成功PT10000，35HEAD、完整六臂210 validation fits；'
        '保留5875条记录/15缺失3D，旧partial未拼接；继承原消费和t0、旧删除证据缺失标记。无冻结/正式TEST，正式性能未完成/不可比较，independent_review=PENDING。'
        '证据：results/ua3d_pcgr_recovery_20261111/r1/delivery_summary.md、summary.json、budget.json、exits/；来源：artifacts/ua3d_pcgr_sources_20261111/r1/。\n')
