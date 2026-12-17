"""Train one preregistered 10K pretraining trajectory on its assigned GPUs."""
from src.training import seed_policy
import argparse
from collections import Counter
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import struct
import time
import traceback

import torch
ITEM=os.environ['UNI_OPT_ITEM']
if ITEM=='12':
    from scripts.opt_path_pretrain import ARMS, CACHE, INITIAL, OUT, PLAN, SCHEMA, PathStream, initial_model
else:
    from scripts import opt_pt_suite as study
    from scripts.opt_pt_suite import PT_ARMS as ARMS, CACHE, INITIAL, OUT, PLAN, SCHEMA, initial_model
from scripts.periodic_opt_device import DATA_PARALLEL, initialize as check_device
from scripts.opt_io_guard import PretrainingIO, SharedPretrainingIO
from scripts.pretrain_ua3d_base_scratch3_r1 import seed_all, checkpoint
from scripts.run_ua3d_base_ptmid_r1 import read, write
from src.dataset import ua3d_base_scratch3_r1 as data
from src.modules import ua3d_base_scratch3_r1 as base
from src.modules import ua2d_p10k_nofp_align as modal_rng
from src.training.ua2d_p10k_nofp_align import pt_learning_rate
from src.training.ua3m_paperfuse import window_objective

ADD256_RESTORE = ITEM == '26' and study.ADD256_RESTORE


def run(arm, folder, resume_from=None, *, serial_replicas=False):
    compact_serial_arm = ITEM == '26' and (arm == 'ADD256' or ADD256_RESTORE and arm in ARMS)
    if serial_replicas and (not compact_serial_arm or DATA_PARALLEL
                            or seed_policy.ordinary() or resume_from is not None):
        raise ValueError('serial replicas require the historical ADD256 recipe initialized at step zero')
    if ADD256_RESTORE and (DATA_PARALLEL != study.ADD256_RESTORE_FOUR
                           or serial_replicas == study.ADD256_RESTORE_FOUR or resume_from is not None):
        raise ValueError('the ADD256 restoration pair requires the registered four-replica protocol from step zero')
    if seed_policy.ordinary() and (ITEM != '26' or arm != 'ADD256' or resume_from is not None):
        raise ValueError('ordinary numbered PT requires a new ADD256 trajectory')
    start_update=0
    if resume_from is not None:
        from scripts import opt_pt_resume as resume
        resume_from=resume.resolve_source(resume_from,folder,ITEM,arm,OUT)
        start_update=resume.MIDPOINT
    if not os.environ.get('TMUX') or not read(OUT/'pt_interface.json')['passed']:
        raise RuntimeError('registered PT preflight and tmux required')
    if (read(CACHE/'metadata.json')['records']!=910756 or
            (ITEM=='12' and read(OUT/'path_progress.json')['status']!='COMPLETE') or
            (ITEM!='12' and not study.ready())):
        raise ValueError('PT input registries unavailable')
    folder.mkdir(parents=True,exist_ok=False)
    telemetry=folder/'workers'
    telemetry.mkdir()
    files=('opt_pt_fit.py','opt_path_pretrain.py','opt_pt_paths.py') if ITEM=='12' else (
            'opt_pt_fit.py','opt_pt_suite.py','opt_pt_objectives.py','opt_pt_data.py')
    if ITEM=='17':
        files+=('opt_window_align.py',)
    if resume_from is not None:
        files+=('opt_pt_resume.py',)
    if ITEM=='26':
        files+=('opt_compact.py',)
        from src.modules import compact_attention
        shutil.copy2(compact_attention.__file__, folder)
    policy=check_device()
    physical_gpus=policy.get('physical_gpus',[policy['physical_gpu']])
    parallel=len(physical_gpus)>1
    if serial_replicas and physical_gpus != [2]:
        raise ValueError('serial ADD256 replicas are registered only on physical GPU 2')
    if parallel:
        files+=('periodic_opt_device.py','opt_pt_parallel.py')
        if DATA_PARALLEL:
            files+=('opt_pt_replicas.py',)
        for module in (base.native,base.base,modal_rng):
            shutil.copy2(Path(module.__file__),folder)
    if serial_replicas:
        files+=('opt_pt_replicas.py','periodic_opt_device.py')
    for name in (*files, 'opt_io_guard.py'):
        shutil.copy2(Path(__file__).with_name(name),folder)
    seed_all()
    start=time.time()
    state=dict(status='RUNNING',arm=arm,pid=os.getpid(),attempted_updates=start_update,
               completed_updates=start_update,presentations=start_update*1008,microbatches=start_update*6,
               started=start,physical_gpus=physical_gpus,gpu_uuids=policy['gpu_uuids'],
               module_devices=policy['module_devices'])
    if resume_from is not None:
        state.update(resume.INHERITED,resumed_from=str(resume_from/'step5000.pt'))
        state['prepared_presentations']=start_update*1008
    prepared=mp.get_context('spawn').Value('q',start_update*1008)
    iterator=None
    replicas=None
    write(folder/'consumption.json',state)
    try:
        initial=torch.load(INITIAL,map_location='cpu',weights_only=False,mmap=True)
        model=initial_model(initial,arm)
        fusion=base.clone_tree(initial['ft_fusion_state'])
        config=dict(plan=PLAN,schema=SCHEMA,arm=arm,seed=42,source_step0=str(INITIAL),
                    pt_item=ITEM,policy=policy,pt=base.PT,total_updates=10000,batch=1008,micro=168,
                    accumulation=6,loader_workers=4,loader_prefetch=1,ordered_stream_seed=42)
        provenance = {}
        if serial_replicas:
            provenance = dict(pt_execution='serial_replicas', logical_replicas=4)
        if ADD256_RESTORE:
            provenance.update(pt_execution=study.RESTORE_EXECUTION, logical_replicas=4,
                              restoration_weight=model.restoration_weight)
        config.update(provenance)
        if seed_policy.ordinary():
            provenance = dict(seed_policy=seed_policy.ORDINARY, plan=study.ORDINARY_PT_PLAN)
            config.update(provenance, width_initialization='model_rng', augmentation_rng='sample_position')
            shutil.copy2(seed_policy.__file__, folder)
        write(folder/'config.json',config)
        if resume_from is None:
            step0 = dict(plan=PLAN,schema=SCHEMA,arm=arm,step=0,seed=42,
                         state_dict=model.state_dict(),ft_fusion_state=fusion)
            step0.update(provenance)
            checkpoint(folder/'step0.pt', step0)
        del initial
        if DATA_PARALLEL or serial_replicas:
            from scripts.opt_pt_replicas import ReplicatedPT
            replicas=ReplicatedPT(model,serial=serial_replicas)
        elif parallel:
            from scripts.periodic_opt_device import place_model
            from scripts.opt_pt_parallel import clip_grad_norm
            place_model(model)
        else:
            model.to('cuda:0')
        if not seed_policy.ordinary():
            seed_all()
        opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=0.,betas=(.9,.999),eps=1e-8)
        history_path=folder/'history.jsonl'
        history_mode='x'
        reference={}
        if resume_from is not None:
            main_rng,loader_rng,prefix,reference,lineage=resume.load(
                resume_from,config,model,fusion,opt,Path(__file__).resolve().parent)
            write(folder/'resume.json',lineage)
            resume.copy_start(folder,lineage)
            with history_path.open('xb') as inherited:
                inherited.write(prefix)
            history_mode='a'
        if parallel:
            state['gpu_peak_bytes_by_device']={str(physical):torch.cuda.max_memory_allocated(index)
                                               for index,physical in enumerate(physical_gpus)}
            write(folder/'consumption.json',state)
        ds=PathStream(prepared,telemetry) if ITEM=='12' else study.dataset(arm,prepared,telemetry)
        source_order=data.OrderedSampleStream(len(ds.rows),42) if reference else None
        stream=torch.utils.data.DataLoader(ds,batch_size=None,num_workers=4,prefetch_factor=1,
               multiprocessing_context='spawn',worker_init_fn=data.pt_initializer,collate_fn=data.pt_collate,
               pin_memory=True,generator=torch.Generator().manual_seed(42),
               sampler=range(start_update*6,len(ds)) if resume_from is not None else None)
        io_guard=(SharedPretrainingIO(folder) if os.getenv('UNI_OPT_PT_SHARED_WORKER') == '1'
                  else PretrainingIO(folder))
        iterator=iter(stream)
        order_digest = hashlib.sha256() if ADD256_RESTORE else None
        pack_ids = struct.Struct('<168q').pack if order_digest is not None else None
        if resume_from is not None:
            if not torch.equal(stream.generator.get_state(),loader_rng):
                raise ValueError('resumed loader worker base seed differs from parent')
            resume.restore_rng(main_rng,len(physical_gpus))
        with history_path.open(history_mode,buffering=1) as history:
            for u in range(start_update,10000):
                tick=time.monotonic()
                state['attempted_updates']+=1
                write(folder/'consumption.json',state)
                model.completed_updates=u
                weights=model.weights()
                totals={name:torch.zeros(()) for name in weights}
                micros=[]
                paths=Counter()
                expected=reference.get(u+1)
                packet_sources=[]
                for j in range(6):
                    io_guard.wait_for_read(6*u+j, prepared)
                    packet=next(iterator)
                    if packet.trace['micro_index']!=6*u+j or len(packet.trace['logical_slots'])!=168:
                        raise ValueError('PT stream order')
                    if order_digest is not None:
                        order_digest.update(pack_ids(*packet.trace['logical_slots']))
                        order_digest.update(pack_ids(*packet.trace['source_rows']))
                    state['microbatches']+=1
                    state['presentations']+=168
                    if expected is not None:
                        packet_sources.append(resume.verify_packet(packet.trace,6*u+j,source_order,ds.rows))
                    paths.update(packet.trace['path_counts'] if ITEM=='12' else packet.trace['study_counts'])
                    batch=data.raw.pt_batch(packet.data,packet.labels)
                    for name,value in model.target_counts(batch,packet.labels).items():
                        totals[name]+=value
                    micros.append((packet.data,packet.labels))
                totals={k:v.to('cuda:0',non_blocking=True) for k,v in totals.items()}
                lr=pt_learning_rate(u)
                for group in opt.param_groups:
                    group['lr']=lr
                opt.zero_grad(set_to_none=True)
                losses=[]
                diagnostics=Counter()
                if ITEM=='17':
                    from scripts.opt_window_align import backward_window
                    value,diagnostics=backward_window(model,micros,weights,totals,torch.device('cuda:0'))
                    losses.append(value)
                if replicas is not None:
                    losses,diagnostics,_=replicas.backward(micros,u,weights,totals)
                    assignment_key='micro_indices_by_replica' if serial_replicas else 'micro_indices_by_gpu'
                    state[assignment_key]=[[6*u+j for j in indices] for indices in replicas.last_assignment]
                for tensors,labels in (micros if ITEM!='17' and replicas is None else ()):
                    tensors=tensors.to('cuda:0',non_blocking=True)
                    labels={k:(v.to('cuda:0',non_blocking=True) if torch.is_tensor(v) else v) for k,v in labels.items()}
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        result=model.pretrain_result(data.raw.pt_batch(tensors,labels),labels)
                    with torch.autocast('cuda',enabled=False):
                        loss=window_objective(result,weights,totals)
                    if not torch.isfinite(loss):
                        raise FloatingPointError('nonfinite PT loss')
                    diagnostics.update(getattr(model,'diag',{}))
                    loss.backward()
                    losses.append(float(loss.detach()))
                if parallel and replicas is None:
                    norm=clip_grad_norm(model.parameters())
                else:
                    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                if expected is not None:
                    if parallel:
                        state['gpu_peak_bytes_by_device']={str(physical):torch.cuda.max_memory_allocated(index)
                                                           for index,physical in enumerate(physical_gpus)}
                    resume.verify_update(folder/'resume_checks.jsonl',dict(step=u+1,lr=lr,
                        objective=sum(losses),grad_norm=float(norm),counts=dict(paths),
                        diagnostics=dict(diagnostics),stream=model.stream_state()),expected,packet_sources)
                opt.step()
                model.completed_updates=u+1
                state.update(completed_updates=u+1,prepared_presentations=prepared.value,
                             gpu_peak_bytes=torch.cuda.max_memory_allocated())
                if parallel and (u==0 or (u+1)%100==0):
                    state['gpu_peak_bytes_by_device']={str(physical):torch.cuda.max_memory_allocated(index)
                                                       for index,physical in enumerate(physical_gpus)}
                write(folder/'consumption.json',state)
                history.write(json.dumps(dict(step=u+1,lr=lr,objective=sum(losses),grad_norm=float(norm),
                    counts=dict(paths),diagnostics=dict(diagnostics),seconds=time.monotonic()-tick,stream=model.stream_state()),allow_nan=False)+'\n')
                if u+1 in (5000,10000):
                    pack=dict(plan=PLAN,schema=SCHEMA,step=u+1,arm=arm,seed=42,state_dict=base.clone_tree(model.state_dict()),
                              optimizer=base.clone_tree(opt.state_dict()),rng=base.rng_state(),ft_fusion_state=fusion,
                              stream=model.stream_state(),loader_rng=stream.generator.get_state().clone())
                    pack.update(provenance)
                    if resume_from is not None:
                        pack['resume']=lineage
                    checkpoint(folder/f'step{u+1}.pt',pack)
                    del pack
        if (state['attempted_updates'],state['microbatches'],state['presentations'],prepared.value,
                model.stream_state()['counters']) != (10000,60000,10080000,10080000,[60000]*3):
            raise ValueError('PT terminal budget/stream mismatch')
        if ITEM=='15':
            from scripts.run_ua3d_base_ptmid_r1 import write as persist
            import torch.nn as nn
            macs=sum(mod.in_features*mod.out_features for mod in model.line_head.modules() if isinstance(mod,nn.Linear))
            persist(folder/'head_diagnostics.json',dict(parameters=sum(p.numel() for p in model.line_head.parameters()),
                    linear_macs_per_teacher_forced_token=macs,macs_to_flops=2,
                    observed_class_frequency=model.past_classes.cpu().tolist()))
        if arm=='2H_PT' and torch.count_nonzero(model.o8.extra_bias.weight):
            raise ValueError('inactive PT bias should remain zero')
        if order_digest is not None:
            state['source_order_sha256'] = order_digest.hexdigest()
        state['status']='COMPLETE'
    except BaseException:
        state.update(status='FAILED',error=traceback.format_exc())
        raise
    finally:
        if replicas is not None:
            replicas.close()
        if resume_from is not None:
            del iterator  # Close prefetch workers before recording the final prepared count.
        state.update(ended=time.time(), prepared_presentations=prepared.value)
        write(folder/'consumption.json',state)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('arm',choices=ARMS)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--resume-from',type=Path)
    parser.add_argument('--serial-replicas',action='store_true')
    args=parser.parse_args()
    run(args.arm,args.folder,args.resume_from,serial_replicas=args.serial_replicas)
