#!/usr/bin/env python3
"""One BASE seed142 trajectory, with cumulative engineering resume accounting."""
import json
import datetime
import multiprocessing as mp
import os
from pathlib import Path
import random
import sys
import time
import traceback
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.bootstrap_ua3d_pcgr_recovery_r1 import OUT,ASSET,CONFIG,PLAN,read,write,clock,check_clock,Stop,identity,budget

def main():
    import importlib.metadata
    import numpy as np
    import torch
    from src.modules import ua3d_pcgr_recovery_r1 as m
    from src.dataset import ua3d_pcgr_recovery_r1 as d
    from src.dataset.ua3m_paperfuse import pt_batch
    from src.training.ua2d_p10k_nofp_align import pt_learning_rate
    from src.training.ua3m_paperfuse import window_objective
    source=m.source;source.configure('DET')
    if not os.environ.get('TMUX') or os.environ.get('CUDA_VISIBLE_DEVICES')!='2' or torch.cuda.device_count()!=1:raise ValueError('PT tmux/GPU2/world1')
    root=OUT/'pretrain';root.mkdir(exist_ok=True);attempt=len(list(root.glob('attempt*')))+1
    if attempt>2:raise Stop('STOPPED_BUDGET','PT start cap2')
    dest=root/f'attempt{attempt}';dest.mkdir(exist_ok=False)
    state=dict(pt_starts=1,pt_attempted_updates=0,pt_completed_updates=0,pt_consumed_presentations=0,pt_prepared_presentations=0,
        status='RUNNING',identity=identity(),started_unix=time.time(),source_id='P142_REC1')
    context=mp.get_context('spawn');prepared=context.Value('q',0);iterator=None;ds=None;model=None;loader=None;start_step=0;success=False
    def record(status=None):
        if status:state['status']=status
        with prepared.get_lock():state['pt_prepared_presentations']=int(prepared.value)
        state.update(elapsed_seconds=time.time()-state['started_unix'],stream=model.stream_state() if model is not None else None)
        write(dest/'consumption.json',state)
    record()
    try:
        dispatched=datetime.datetime.fromisoformat(read(OUT/'commands/pretrain-1.json')['time']).timestamp()
        single_deadline=min(clock()['pt_deadline_unix'],dispatched+24*3600)
        write(ASSET/'pretrain/P142_REC1/clock.json',dict(first_dispatch_unix=dispatched,deadline_unix=single_deadline,resume_clock_reset=False))
        write(ASSET/'environment_full.json',dict(packages=sorted([dict(name=x.metadata.get('Name'),version=x.version) for x in importlib.metadata.distributions()],key=lambda x:(x['name'] or '').lower()),
            locked_selected=read(ASSET/'environment.json')['versions'],installed_dependencies_frozen=True))
        ptkeys={x.tobytes().hex() for x in np.load(ASSET/'pt_templates/keys.npy',allow_pickle=False)}
        raw_rows=read(ASSET/'inputs/rows.json');all_down={e['key']:e for rows in raw_rows.values() for e in rows}
        registry=read(ASSET/'source_registry.json')
        registry['pt_downstream_overlap'].update(all_downstream_unique_identities=len(all_down),all_unique_overlap=sum(k in ptkeys for k in all_down),
            missing_3d_unique_overlap=sum(k in ptkeys for k,e in all_down.items() if not e['available']),task_row_occurrences=sum(e['key'] in ptkeys for rows in raw_rows.values() for e in rows))
        write(ASSET/'source_registry.json',registry);del ptkeys,all_down,raw_rows
        check_clock('R1');random.seed(142);np.random.seed(142);torch.manual_seed(142);torch.cuda.manual_seed_all(142)
        initial=torch.load(ASSET/'initialization/step0_142.pt',map_location='cpu',weights_only=False)
        if (initial['plan'],initial['schema'],initial['step'],initial['seed'],initial['config'])!=(PLAN,'ua3d-pcgr-recovery-initial-r1',0,142,source.CONFIG):raise ValueError('new initial provenance')
        model=source.PTModel(142);source.strict_module_state(model,initial['state_dict']);fusion=initial['ft_fusion_state'];del initial
        model.to('cuda:0');opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=0.,betas=(.9,.999),eps=1e-8)
        resume_path=ASSET/'pretrain/P142_REC1/resume.pt';resume_path.parent.mkdir(parents=True,exist_ok=True)
        if resume_path.exists():
            saved=torch.load(resume_path,map_location='cpu',weights_only=False)
            if saved['plan']!=PLAN or saved['source_id']!='P142_REC1' or not saved.get('complete_update_boundary'):raise ValueError('PT resume provenance/boundary')
            if saved['seed']!=142 or saved['config']!=source.CONFIG or not 0<=saved['step']<=10000 or saved['stream']!=dict(policy='disjoint_modal_v1',B=source.seed_fields(142)['B'],counters=[saved['step']*6]*3,forward_domain=[0,60000],terminal_counter=60000):raise ValueError('PT resume stream/config')
            source.strict_module_state(model,saved['state_dict']);opt.load_state_dict(saved['optimizer']);start_step=int(saved['step'])
            model.counters=list(saved['stream']['counters']);model.completed_updates=start_step
            random.setstate(saved['rng']['python']);np.random.set_state(saved['rng']['numpy']);torch.set_rng_state(saved['rng']['cpu']);torch.cuda.set_rng_state_all(saved['rng']['cuda'])
            loader_rng=saved['loader_rng'];del saved
        else:
            random.seed(142);np.random.seed(142);torch.manual_seed(142);torch.cuda.manual_seed_all(142);loader_rng=torch.Generator().manual_seed(142).get_state()
        ds=d.PTData(ASSET/'pt_templates',prepared,start_step*6)
        generator=torch.Generator();generator.set_state(loader_rng)
        loader=torch.utils.data.DataLoader(ds,batch_size=None,num_workers=4,prefetch_factor=1,multiprocessing_context=context,worker_init_fn=d.pt_initializer,
            collate_fn=d.pt_collate,pin_memory=True,generator=generator)
        iterator=iter(loader);model.train();durations=[]
        write(dest/'config.json',dict(plan=PLAN,config=source.CONFIG,source_id='P142_REC1',seed=142,start_step=start_step,microbatch=168,accumulation=6,effective_batch=1008,
            precision='BF16 forward; FP32 loss/master',optimizer='AdamW lr=registered two5K, wd0, betas(.9,.999),eps1e-8,clip1',numerical=source.check_det(),versions=source.versions()))
        def pack(step,lr):
            return dict(plan=PLAN,schema=m.PT_SCHEMA,source_id='P142_REC1',seed=142,step=step,config=source.CONFIG,seed_fields=source.seed_fields(142),fp_prediction=False,
                state_dict=source.clone_tree(model.state_dict()),ft_fusion_state=fusion,stream=model.stream_state(),optimizer=source.clone_tree(opt.state_dict()),
                scheduler=dict(kind='registered_two5K',last_lr=lr,completed_updates=step,optimizer_rebuilt_at5000=False,ALIGN_global_warmup=1000),
                rng=source.rng_state(),loader_rng=loader.generator.get_state().clone(),complete_update_boundary=True,source_initial=str(ASSET/'initialization/step0_142.pt'),
                pool_metadata=str(ASSET/'pt_templates/metadata.json'),consumption=state.copy())
        with (dest/'history.jsonl').open('x') as history,(dest/'sampling.jsonl').open('x') as sampling:
            for update in range(start_step,10000):
                check_clock('R1')
                if time.time()>=single_deadline:raise Stop('STOPPED_CLOCK','PT24h including previous failures/waiting')
                tick=time.monotonic();state['pt_attempted_updates']+=1;record();b=budget()
                model.completed_updates=update;weights=model.weights();totals={k:torch.zeros(()) for k in weights};batches=[]
                for micro in range(6):
                    item=next(iterator);data,labels,trace=item.data,item.labels,item.trace
                    if trace['micro_index']!=update*6+micro or trace['start_position']!=(update*6+micro)*168:raise ValueError('PT ordered micro boundary')
                    state['pt_consumed_presentations']+=168
                    sampling.write(json.dumps(dict(step=update+1,**trace))+'\n')
                    counts=model.target_counts(pt_batch(data,labels),labels)
                    for k in totals:totals[k]+=counts[k]
                    batches.append((data,labels))
                sampling.flush();record();lr=pt_learning_rate(update)
                for group in opt.param_groups:group['lr']=lr
                opt.zero_grad(set_to_none=True);totals={k:v.to('cuda:0') for k,v in totals.items()};parts=[]
                for data,labels in batches:
                    data=data.to('cuda:0',non_blocking=True);labels={k:v.to('cuda:0',non_blocking=True) if torch.is_tensor(v) else v for k,v in labels.items()}
                    with torch.autocast('cuda',dtype=torch.bfloat16):result=model.pretrain_result(pt_batch(data,labels),labels)
                    with torch.autocast('cuda',enabled=False):loss=window_objective(result,weights,totals)
                    if not torch.isfinite(loss):raise Stop('STOPPED_NONFINITE','PT loss')
                    loss.backward();parts.append(float(loss.detach()))
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
                state['pt_completed_updates']+=1;model.completed_updates=update+1;record()
                rec=dict(step=update+1,lr=lr,loss=sum(parts),grad_norm=float(norm),weights=weights,stream=model.stream_state(),seconds=time.monotonic()-tick,
                    branch_seeds=[[source.modal_seed(142,branch,update*6+micro) for branch in range(3)] for micro in range(6)],gpu_peak_reserved=torch.cuda.max_memory_reserved())
                durations.append(rec['seconds']);history.write(json.dumps(rec)+'\n');history.flush();write(dest/'progress.json',rec)
                if (update+1)%100==0:print('PT',update+1,'/10000',rec['seconds'],'seconds/update',flush=True)
                if (update+1)%500==0:
                    tmp=resume_path.with_suffix('.tmp');torch.save(pack(update+1,lr),tmp);os.replace(tmp,resume_path)
                if update+1==100 or (update+1)%500==0:
                    wall=time.time()-state['started_unix'];per=max(float(np.mean(durations[-100:])),wall/(update+1-start_step));remaining=(10000-update-1)*per*1.5
                    write(dest/'eta.json',dict(remaining_pt_seconds=remaining,seconds_per_update=per,time_unix=time.time(),ft_estimate='await normal GSC11 production',conservative_ft_reserve_seconds=12*3600))
                    if time.time()+remaining+12*3600>=clock()['training_deadline_unix']:raise Stop('STOPPED_ETA_GATE','PT production ETA plus FT reserve exceeds84h')
            final=pack(10000,lr);m.validate_pt(final)
            tmp=ASSET/'pretrain/P142_REC1/deploy.tmp';torch.save(final,tmp);os.replace(tmp,ASSET/'pretrain/P142_REC1/deploy.pt')
            write(ASSET/'pretrain/P142_REC1/complete.json',dict(plan=PLAN,status='COMPLETE',source_id='P142_REC1',step=10000,attempt=attempt,stream=model.stream_state()))
            record('COMPLETE');success=True
    except BaseException as exc:
        kind=getattr(exc,'status','STOPPED_ENGINEERING')
        if isinstance(exc,FloatingPointError) or any(x in str(exc).lower() for x in ('non-finite','nonfinite')):kind='STOPPED_NONFINITE'
        state.update(error=str(exc),failure_status=kind,traceback=traceback.format_exc());record('FAILED');raise
    finally:
        readers=[]
        if iterator is not None:
            readers=list(iterator._workers);iterator._shutdown_workers()
        record()
        write(dest/'reader_exits.json',dict(processes=[dict(pid=p.pid,exit=p.exitcode) for p in readers],receipt='DataLoader shutdown and Process.exitcode',success=success))

if __name__=='__main__':main()
