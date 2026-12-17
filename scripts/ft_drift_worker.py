"""One exclusive FT or four sealed TEST predictions. Only the controller may dispatch."""
import os
from pathlib import Path
import re
import sys
import time

import torch

from scripts import chainmap_gp as gp, ft_drift_audit as audit
from scripts.chainmap_common import ROOT, iso, read_json, require, write, sha256
from scripts.ft_drift_common import (GPU, OUT, ARMS, PLAN, STOP, SCHEMA, safe, folder_for, registered,
    sealed, success, start_tick, fit_name)
from scripts.response_common import read_y
from src.modules.add_response import AddResponse
from src.modules.glt_dual import strict_module_state


def setup_device(job):
    uuid = GPU[job['gpu']]
    require(os.environ['CUDA_VISIBLE_DEVICES']==uuid==job['uuid'] and not torch.cuda.is_initialized()
            and os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8' and os.environ['PYTHONHASHSEED']=='20261028'
            and not os.environ.get('UNI_POLY_SEED_POLICY'), 'device policy')
    card, slot = [Path(os.readlink('/proc/self/fd/'+f)) for f in os.environ['FT_DRIFT_FDS'].split(',')]
    root = ROOT/'results/.gpu-slots'/uuid.lower()
    require(card==root/'card' and slot==root/job['slot'] and re.fullmatch('downstream-[0-3]',slot.name),
            'GPU lease')
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    require(torch.cuda.device_count()==1, 'one visible device required')
    props = torch.cuda.get_device_properties(0)
    require('GPU-'+str(props.uuid).removeprefix('GPU-')==uuid, 'physical GPU identity mismatch')
    torch.cuda.synchronize()
    write(OUT/'contexts'/(job['key']+'.json'),dict(utc=iso(),pid=os.getpid(),start_tick=start_tick(os.getpid()),
          uuid=uuid, gpu=job['gpu'], slot=slot.name, device=props.name, cuda=torch.version.cuda,
          torch=str(torch.__version__), deterministic=torch.are_deterministic_algorithms_enabled(),
          pid_namespace=os.readlink('/proc/self/ns/pid'), threads=torch.get_num_threads()))


@torch.inference_mode()
def formal(job, jobs, info, rows, reg, signature):
    uid = job['uid']
    frozen, seal = sealed(signature, jobs)
    sel = frozen['units'][uid]
    require(job['time']>success(jobs,'seal')['end_time'] and
            sum(j['mode']=='test' and j['uid']==uid for j in jobs.values())==1 and
            sel['test']==info['test'] and sel['keys']==info['test_keys'] and
            all(sel[k]==info[k] for k in ('test_identity','scaler','gpu')), 'TEST eligibility')
    folder = folder_for(job)
    folder.mkdir()
    claim = dict(utc=iso(), time=time.time(), key=job['key'], pid=os.getpid(), seal=seal['sha256'],
                 registration=signature, uid=uid, test_identity=info['test_identity'])
    write(OUT/'claims'/(uid+'.json'), claim)
    indices = info['test']
    mu, sd = info['scaler']['mean'][0], info['scaler']['scale'][0]
    results = {}
    for a in ARMS:
        entry = sel['arms'][a]
        src = success(jobs, fit_name(uid,a))
        require(entry['job']==src['key'], 'wrong frozen run')
        pack = gp.read_weights(folder_for(src)/'best.pt',entry['sha'])
        cfg = audit.configuration(info,a,reg,signature)
        require((pack['config'],pack['schema'],pack['epoch'],pack['estimator'],pack['scaler'])==
                (cfg,SCHEMA,entry['epoch'],'BEST',info['scaler']), 'BEST metadata')
        model = AddResponse(cfg)
        strict_module_state(model,pack['state_dict'])
        model.stage = 'joint'
        model.eval().requires_grad_(False).cuda()
        pred = mu + sd * gp.forward(model,rows,indices)
        require(torch.isfinite(pred).all(), 'nonfinite prediction')
        results[a] = pred.cpu().numpy()
        del model, pack
    done = time.time()
    truth = read_y(info['task'], info['fold'], indices, rows, 'test')
    stats = {}
    for a in ARMS:
        path = folder/(a+'.csv')
        gp.save_csv(path,a,info,rows,indices,truth,results[a])
        stats[a] = dict(rows=len(indices), model=sel['arms'][a]['sha'], sha=sha256(path))
    write(folder/'receipt.json', dict(claim=claim, arms=stats, all_predicted=done, time=time.time(),
          peak=torch.cuda.max_memory_allocated()))
    print('Formal',uid,len(indices),len(stats))


def main(mode,key):
    safe()
    require(os.environ['FT_DRIFT_JOB']==key and os.getppid()==int(os.environ['FT_DRIFT_PARENT'])
            and time.time()<STOP and not (OUT/'STOP').exists(), 'no active controller')
    jobs = read_json(OUT/'jobs.json')
    job = jobs[key]
    owner = read_json(OUT/'control'/job['revision']/'start.json')
    require(job['mode']==mode and job['plan']==PLAN and job['exit'] is None and
            job['pid']==os.getpid() and job['start_tick']==start_tick(os.getpid())
            and owner['pid']==os.getppid() and owner['start_tick']==start_tick(os.getppid()), 'worker identity')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if mode in ('fit','test'):
        reg, signature = registered()
        info = reg['units'][job['uid']]
        require(success(jobs,'register')['end_time'] < job['time'] and info['gpu']==job['gpu'] and
                (mode=='test' or info['steps']==job['steps']), 'wrong registration')
        setup_device(job)
        rows = audit.bind_inputs(reg,info,job['uid'])
        if mode=='fit':
            from scripts.ft_drift_train import run
            run(job,info,rows,reg,signature)
        else:
            formal(job,jobs,info,rows,reg,signature)
        return
    require(job['gpu'] is None and os.environ['CUDA_VISIBLE_DEVICES']=='', 'CPU mode')
    if mode=='register':
        audit.register(job)
    elif mode=='seal':
        (OUT/'claims').mkdir(exist_ok=True)
        audit.seal_all()
    elif mode=='report':
        from scripts.ft_drift_report import report
        report()
    else:
        raise ValueError(mode)


if __name__ == '__main__':
    main(*sys.argv[1:])
