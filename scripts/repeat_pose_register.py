"""Fit train-only transforms once, and preregister the exact units before dispatch."""
import math
import os
import numpy as np
import torch
from scripts.repeat_pose_common import (CFG,PLAN,C,R,B,DATA,OUT,LOG,ROOT,FT,SPLIT,DOWN,TASKS,read,
    digest,code,write,checked,iso,endpoint,sha256,require)
from scripts.repeat_pose_fold import load,save,order_net,recipe,RepeatPose,state_sha,samples
from scripts.repeat_pose_run import uid,sequence
from scripts.response_common import read_y
from src.dataset import repeat_pose as ds
from src.modules.add_response import AddResponse
from src.modules.ua3d_base_scratch3_r1 import new_head


def tensor(x):
    if isinstance(x,dict):
        return {k:tensor(v) for k,v in x.items()}
    return torch.from_numpy(x) if isinstance(x,np.ndarray) else x


def scales(t,f,s,rows):
    y=read_y(t,f,s['train'],rows,'train')
    require(y.std()>0,'target constant')
    return float(y.mean()),float(y.std())


def compare_g0(archive,p,t,f,s,mu,sd,inputs):
    pair=[archive[uid('J',p,ft,t,f).split('/')[1]] for ft in CFG['ft']]
    for item in pair:
        require(item['train']==s['train'] and item['test']==s['test'] and item['O']==inputs['O']
            and item['matrix']==inputs['matrix'],'G0 fold')
        scale=item['parent']['scaler']
        np.testing.assert_allclose([mu,sd],[scale['mean'][0],scale['scale'][0]],atol=1e-10,rtol=0)
    require(pair[0]['parent']['scaler']==pair[1]['parent']['scaler'],'G0 target scale')


def prepare_context():
    from scripts import repeat_pose_gp0 as gp
    from src.modules.add_response_pt import validate_ft_state
    from scripts.contactph_kernel import interventions
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    pre=read(OUT/'preflight.json')
    geo=read(OUT/'geometry_audit.json')
    checked(DATA/'pose_manifest.json',geo['manifest'])
    rows=read(C/'rows.json')
    hist=read(R/'registration.json')
    archive=read(B/'registration.json')['units'] if not pre['bad'] else None
    end=hist['endpoints']
    models={p:load(endpoint('P',p),end[f'P-{p}']) for p in CFG['paired_pt']}
    nets={p:order_net(p,end[f'O-{p}']) for p in models}
    for m in models.values():
        validate_ft_state(m)
    reg={}
    splits=read(R/'inputs.json')['splits']
    for t in TASKS:
        matrix=read(C/'features/manifest.json')['matrix'][t]
        with np.load(checked(C/'features'/f'{t}.npz',matrix)) as source:
            a={k:source[k] for k in ds.COLUMNS}
        for f in CFG['folds']:
            s=splits[f'{t}/{f}']
            tr,va=s['train'],s['validation']
            train,valid=ds.subset(a,tr),ds.subset(a,va)
            mu,sd=scales(t,f,s,rows[t])
            shared=ds.fit_common(train)
            for p,pt in models.items():
                inputs=dict(matrix=matrix,pose=geo['manifest'],P=end[f'P-{p}'],O=end[f'O-{p}'],
                    graph=read(FT/'metadata.json')['sha256'],rows=sha256(C/'rows.json'),
                    split=sha256(SPLIT/f'{t}.json'),labels=sha256(DOWN/f'{t}.jsonl'))
                if archive:
                    compare_g0(archive,p,t,f,s,mu,sd,inputs)
                    inputs['sorted']=read(B/'features.json')['matrix'][t]
                stem=f'{p}-{t}-{f}'
                xt,xv=ds.encode(nets[p],train),ds.encode(nets[p],valid)
                transform=dict(shared,O=ds.pca(xt))
                ctx=np.vstack([ds.transform(train,xt,transform),ds.transform(valid,xv,transform)])
                cfg=recipe('J',p,t,f)
                net=RepeatPose(cfg,pt).eval()
                ref=AddResponse(cfg,pt,new_head(t,f)).eval()
                info=dict(plan=PLAN,task=t,fold=f,pt=p,roles=s,raw_rows=tr+va+s['test'],
                    test_identity=digest([rows[t][i] for i in s['test']]),inputs=inputs,mu=mu,sd=sd,
                    init_sha=state_sha(net),parameters=sum(x.numel() for x in net.parameters()),
                    expected_steps=70*math.ceil(len(tr)/24),context=f'context/{stem}.pt')
                with torch.no_grad():
                    xs=samples(info,rows[t],tr[:8])
                    b=ds.pack([dict(x,ctx=v) for x,v in zip(xs,ctx)],'J')
                    orig=ref.predict(b)[0]
                    actual=net.predict(b)[0]
                    torch.testing.assert_close(orig,actual,atol=1.e-5,rtol=1.e-5)
                    info['init_max']=float(abs(orig-actual).max())
                if archive and f==0 and p==42:
                    arrays=gp.arrays(t,inputs,rows[t],'cpu')
                    ix=torch.tensor(tr[:24])
                    z=torch.zeros(len(rows[t]),256)
                    z[ix]=torch.from_numpy(xt[:24])
                    base,k,_=gp.bank(arrays,z,ix,ix)
                    n=len(z)
                    dummy={name:torch.zeros(n,3,2,1) for name in ('area','normal','charge')}
                    dummy.update({name:torch.zeros(n,2,1) for name in ('same','cross')})
                    mask=arrays['valid']
                    dummy.update(has_charge=mask,has_surface=mask,has_ph=mask,sorted=arrays['sorted'],valid=mask)
                    anchor,_=interventions(dummy,base,ix,ix)
                    torch.testing.assert_close(anchor['B'],k,atol=0,rtol=0)
                path=DATA/info['context']
                path.parent.mkdir(exist_ok=True)
                state=tensor(dict(indices=tr+va,ctx=ctx,transform=transform,mu=mu,sd=sd))
                if path.exists():
                    torch.testing.assert_close(torch.load(path,weights_only=True),state,atol=0,rtol=0)
                    info['feature_sha']=sha256(path)
                else:
                    info['feature_sha']=save(path,state)
                info['scaler_sha']=digest(dict(context=info['feature_sha'],mu=mu,sd=sd))
                reg[stem]=info
                print(stem,info['init_max'],flush=True)
    write(DATA/'contexts.json',reg)


def register():
    import zipfile
    pre=read(OUT/'preflight.json')
    audit=read(OUT/'geometry_audit.json')
    ctx=read(DATA/'contexts.json')
    require(len(ctx)==105 and (LOG/'contexts.exit').read_text().split()[0]=='0','contexts')
    sources=code()
    source_sha=digest(sources)
    units={}
    order=[]
    for t in TASKS:
        for k in CFG['folds']:
            for p in CFG['paired_pt']:
                base=ctx[f'{p}-{t}-{k}']
                checked(DATA/base['context'],base['feature_sha'])
                for ft in CFG['ft']:
                    for arm in sequence(p,ft,t,k,audit['passed']):
                        u=dict(base,arm=arm,ft=ft,code=source_sha,environment=pre['packages'])
                        u['inputs']={k:v for k,v in base['inputs'].items() if k!='sorted'}
                        name=uid(arm,p,ft,t,k)
                        units[name]=u
                        order.append(name)
                if not pre['bad']:
                    u=dict(base,arm='G0',ft=None,code=source_sha,environment=pre['packages'],
                        parameters={'amplitudes':16,'noise':1,'offset':1,'alpha':len(base['roles']['train'])},
                        expected_steps=0,init_sha=digest([.92/16]*16+[.08]))
                    u['inputs']={k:v for k,v in base['inputs'].items() if k not in ('P','pose','graph')}
                    u['feature_sha']=digest(u['inputs'])
                    u.pop('context')
                    name=uid('G0',p,None,t,k)
                    units[name]=u
                    order.append(name)
    counts=dict(ft=sum(u['arm']!='G0' for u in units.values()),gp=sum(u['arm']=='G0' for u in units.values()),
        test=len(units),rows=sum(len(u['roles']['test']) for u in units.values()),
        updates=sum(u['expected_steps'] for u in units.values()))
    rows=read(C/'rows.json')
    counts['missing']=sum(not rows[u['task']][i]['available'] for u in units.values() for i in u['roles']['test'])
    caps=CFG['caps' if audit['passed'] else 'restricted']
    require(all(n==caps[k] for k,n in counts.items()) if not pre['bad'] else all(n<=caps[k] for k,n in counts.items()),'matrix')
    with zipfile.ZipFile(OUT/'source.zip','x',compression=zipfile.ZIP_DEFLATED) as z:
        for f,h in sources.items():
            z.write(checked(ROOT/f,h),f)
        z.write(ROOT/'CURRENT_PLAN.md','CURRENT_PLAN.md')
    reg=dict(plan=PLAN,utc=iso(),config=CFG,code=sources,inputs=digest(ctx),counts=counts,
             archive=sha256(OUT/'preflight.json'),geometry=sha256(OUT/'geometry_audit.json'),
             order=order,units=units)
    write(OUT/'registration.json',reg)
    write(OUT/'registered.json',dict(sha=sha256(OUT/'registration.json'),utc=iso(),counts=counts))
    print(counts,flush=True)


if __name__=='__main__':
    from scripts.repeat_pose_run import exclusive
    with exclusive(OUT/'controller.lock'):
        require(os.environ.get('TMUX') and (LOG/'prepare-views2.exit').read_text().split()[0]=='0','geometry receipt')
        prepare_context()
