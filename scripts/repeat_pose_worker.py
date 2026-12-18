"""One registered fit or one exclusively claimed inference process."""
import os
import sys
import time
from pathlib import Path

from scripts.repeat_pose_common import (CFG,ROOT,OUT,DATA,C,FT,SPLIT,DOWN,LOG,read,write,checked,
    sha256,require,digest,iso,code)
from scripts.repeat_pose_run import claim,complete


def registry():
    h=read(OUT/'registered.json')['sha']
    reg=read(checked(OUT/'registration.json',h))
    expected=dict(reg['code'])
    revision=OUT/'repairs/gp4/amendment.json'
    if revision.exists():
        change=read(revision)
        require(change['registration']==h and set(change['changed'])=={
            'scripts/repeat_pose_worker.py','scripts/repeat_pose_run.py'},'repair scope')
        expected.update(change['changed'])
    require(reg['config']==CFG and expected==code(),'source/config drift')
    return reg,h


def device():
    import torch
    uuid=os.environ['CUDA_VISIBLE_DEVICES']
    fds=[Path(os.readlink('/proc/self/fd/'+fd)) for fd in os.environ['POSE_FDS'].split(',')]
    d=ROOT/'results/.gpu-slots'/uuid.lower()
    require(uuid in CFG['gpu'].values() and fds[0]==d/'card' and fds[1].parent==d and
        fds[1].name.startswith('downstream-') and os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
        and not os.environ.get('UNI_POLY_SEED_POLICY'),'device contract')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    require(torch.cuda.device_count()==1 and 'GPU-'+str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')==uuid,'GPU UUID')
    return 'cuda'


def worker(stage,key):
    reg,h=registry()
    u=reg['units'][key]
    require(os.environ['POSE_JOB']==stage+'/'+key,'job')
    import torch
    import numpy as np
    from scripts import repeat_pose_fold as nn
    from scripts.response_common import read_y
    dev=device()
    rec=dict(unit=key,registration=h,stage=stage,pid=os.getpid(),uuid=os.environ['CUDA_VISIBLE_DEVICES'],start=time.time())
    dest=claim(OUT,key,stage,rec)
    t,f=u['task'],u['fold']
    inputs=u['inputs']
    rows=read(checked(C/'rows.json',inputs['rows']))[t]
    checked(SPLIT/f'{t}.json',inputs['split'])
    if u['arm']!='G0':
        checked(FT/'graphs.lmdb/data.mdb',inputs['graph'])
    ix=u['roles']['test']
    require(digest([rows[i] for i in ix])==u['test_identity'],'test row identity')
    if u['arm']=='G0':
        from scripts import repeat_pose_gp0 as gp
        net=nn.order_net(u['pt'],inputs['O'],dev)
    if stage=='fit':
        checked(DOWN/f'{t}.jsonl',inputs['labels'])
        y=read_y(t,f,u['roles']['train'],rows,'train')
        require((y.mean(),y.std())==(u['mu'],u['sd']),'target transform')
        if u['arm']=='G0':
            model=gp.execute(u,rows,net,dev,target=(y-u['mu'])/u['sd'])
            model['unit']=digest(u)
            path=dest/'best.pt'
            rec.update(sha=nn.save(path,model),steps=0,optimizer={k:v for k,v in model['solution'].items() if k!='alpha'})
            restored=nn.load(path,rec['sha'])
            require(restored.pop('unit')==model['unit'],'G0 restored identity')
            torch.testing.assert_close(restored,{k:v for k,v in model.items() if k!='unit'},rtol=0,atol=0)
        else:
            v=read_y(t,f,u['roles']['validation'],rows,'validation')
            rec.update(nn.fit(u,rows,y,v,dest,dev))
    else:
        frozen=read(OUT/'frozen.json')['units'][key]
        path=OUT/'bundles'/key/'best.pt'
        require(rec['start']>read(OUT/'seal.json')['time'],'seal timing')
        if u['arm']=='G0':
            model=nn.load(path,frozen['sha'])
            require(model['unit']==digest(u),'G0 identity')
            z=gp.execute(u,rows,net,dev,model=model)
        else:
            bundle=nn.load_bundle(path,frozen['sha'],dev)
            require(bundle[2]['unit']==digest(u),'BEST identity')
            z=nn.predict_features(bundle,nn.samples(u,rows,ix),standardized=True)
        require(z.shape==(len(ix),) and np.isfinite(z).all(),'prediction')
        pred=[dict(**rows[i],standardized=float(v),prediction=float(v*u['sd']+u['mu'])) for i,v in zip(ix,z)]
        write(dest/'raw.json',pred)
        rec.update(sha=sha256(dest/'raw.json'),model=frozen['sha'],n=len(ix),steps=0)
    rec.update(end=time.time(),peak=torch.cuda.max_memory_allocated())
    write(dest/'receipt.json',rec)
    print(iso(),stage,key,rec['sha'],flush=True)


def freeze():
    reg,h=registry()
    jobs=read(OUT/'jobs.json')['fit']
    complete(reg['units'],jobs,'fit')
    orders={}
    units={}
    for key,u in reg['units'].items():
        d=OUT/'bundles'/key
        rec=read(checked(d/'receipt.json',jobs[key]['receipt']))
        require(rec['registration']==h and rec['unit']==key and rec['steps']==u['expected_steps'],key)
        checked(d/'best.pt',rec['sha'])
        if u['arm']!='G0':
            checked(d/'history.jsonl',rec['history'])
            checked(DATA/u['context'],u['feature_sha'])
            group=key.split('/')[1]
            require(orders.setdefault(group,rec['order'])==rec['order'],'batch mismatch')
        units[key]=dict(sha=rec['sha'],inputs=u['inputs'],test=u['test_identity'],receipt=jobs[key]['receipt'])
    write(OUT/'frozen.json',dict(registration=h,units=units,time=time.time(),utc=iso()))


if __name__=='__main__':
    if sys.argv[1]=='seal':
        freeze()
    else:
        worker(*sys.argv[1:])
