"""Read-only numerical audit from raw labels, row identities and sealed CSV files."""
import csv
import json
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import r2_score
from scripts.overlap_common import (OUT, DATA, C, B, CFG, ARMS, TASKS, DOWN, ROOT, read, write, checked,
    sha256, table, registered, require)

NAMES=ARMS+['B']
SEEDS=[(p,s) for p in CFG['pt_seeds'] for s in CFG['ft_seeds']]
PAIRS=['XD-AD','XD-XS','AD-AS','XD-XR','XD-XT','XD-XN','XD-XQ','XD-B','XS-AS']
PAPER=[.934,.923,.911,.839,.787,.856,.423]


def compare(values):
    d={k:values[NAMES.index(k[:2])]-values[NAMES.index(k[3:])] for k in PAIRS}
    d['interaction']=d['XD-AD']-d['XS-AS']
    return d


def load_predictions(reg):
    jobs=read(OUT/'jobs.json')
    seal=read(OUT/'seal.json')
    frozen=read(checked(OUT/'frozen.json',seal['sha256']))
    end=read(OUT/'freeze_exit.json')['end']
    require(max(j['end'] for j in jobs if j['stage']=='fit')<seal['time']<=end<
            min(j['start'] for j in jobs if j['stage']=='test'),'barrier timing')
    require(all(j['exit']==0 for j in jobs if j['stage']!='audit'),'worker exit')
    orig=read(C/'rows.json')
    raw={}
    for t in TASKS:
        p=DOWN/(t+'.jsonl')
        checked(p,reg['raw'][str(p.relative_to(ROOT))])
        raw[t]=[json.loads(line) for line in p.read_text().splitlines()]
    data={}
    weights=[]
    diagnostics=[]
    cka=[]
    n=missing=0
    for uid,u in reg['units'].items():
        t,f,pt,ft=[u[k] for k in ('task','fold','seed','ft')]
        pos=SEEDS.index((pt,ft))
        ix=u['test']
        truth=np.array([float(raw[t][i]['label']) for i in ix])
        y,p=data.setdefault((t,f),(truth,np.full((9,6,len(ix)),np.nan)))
        require(np.array_equal(y,truth),'truth')
        test=OUT/'test'/uid
        fit=OUT/'fit'/uid
        done=read(test/'done.json')
        fitinfo=read(checked(fit/'done.json',frozen['units'][uid]['done']))
        require(read(test/'claim.json')['time']>end and done['token']['seal']==seal['sha256'],'claim timing')
        for folder in [fit,test]:
            require([json.loads(v)['arm'] for v in (folder/'calls.jsonl').read_text().splitlines()]==ARMS,'call sequence')
        for k,v in fitinfo['diagnostics'].items():
            diagnostics.append(dict(uid=uid,kernel=k,**v))
        for k,v in fitinfo['cka'].items():
            cka.append(dict(uid=uid,pair=k,alignment=v))
        for a,arm in enumerate(NAMES):
            if arm=='B':
                prior=B/'test'/uid
                path=checked(prior/'B/predictions.csv',read(prior/'complete.json')['arms']['B']['sha'])
            else:
                path=checked(test/(arm+'.csv'),done['arms'][arm])
                rec=fitinfo['fits'][arm]
                for k,w in rec['weights'].items():
                    scale=fitinfo['diagnostics'][arm if k=='extra' else k]['scale']
                    weights.append(dict(uid=uid,arm=arm,kernel=k,weight=w,scale=scale,effective=w*scale,
                        noise=rec['noise'],status=rec['status'],iterations=rec['iterations']))
            with path.open() as stream:
                for col,(i,row) in enumerate(zip(ix,csv.DictReader(stream),strict=True)):
                    r=orig[t][i]
                    require((row['arm'],int(row['pt_seed']),int(row['ft_seed']),row['task'],int(row['fold']),
                        int(row['row']),row['sample_key'],row['normalized_smiles'],int(row['geometry_available']),
                        float(row['y_true']))==(arm,pt,ft,t,f,i,r['key'],r['smiles'],int(r['available']),truth[col])
                        and raw[t][i]['sample_key']==r['key'] and raw[t][i]['normalized_smiles']==r['smiles']
                        and raw[t][i]['original_row']==i and raw[t][i]['fold_membership'][f]['role']=='test','row identity')
                    p[a,pos,col]=float(row['y_pred'])
                    if arm!='B':
                        n+=1
                        missing+=int(not r['available'])
    require((n,missing,len(data))==(282000,720,35),'coverage')
    table('kernel_weights.csv',weights)
    table('kernel_alignment.csv',cka)
    table('kernel_diagnostics.csv',diagnostics)
    return raw,data


def neighbors(reg,t,f,y,p,fp,x,raw):
    split=reg['splits'][f'{t}/{f}']
    tr=np.array(split['train'])
    keys=x['keys']
    mask=x['mask']
    d=x['D']
    valid=d[tr[mask[tr]]]
    sd=valid.std(0)
    z=((d-valid.mean(0))/np.where(sd>1e-10,sd,1.)).clip(-5,5)[:,sd>1e-10]
    target=np.array([float(r['label']) for r in raw])
    sigma=target[tr].std()
    residual=p-y
    errors=(residual**2).mean(1)
    out=[]
    for col,i in enumerate(split['test']):
        cand=tr[keys[tr]!=keys[i]]
        ids=cand[np.lexsort((keys[cand],-fp[i,cand]))[:5]]
        j=ids[0]
        sim=fp[i,j]
        delta=abs(target[i]-target[j])/sigma
        rec=dict(task=t,fold=f,row=i,key=keys[i],nearest=int(j),top5=ids.tolist(),similarities=fp[i,ids].tolist(),
            similarity=sim,bin=int(np.searchsorted([.4,.6,.8],sim,side='right')),dy=delta,hard=sim>=.8 and delta>=1,
            de=float(np.linalg.norm(z[i]-z[j])) if mask[i] and mask[j] else None)
        for a,arm in enumerate(NAMES):
            rec[arm+'_se']=errors[a,col]
            rec[arm+'_ae']=np.abs(residual[a,:,col]).mean()
            rec[arm+'_gain']=(errors[a,col]-errors[NAMES.index('XD'),col])/y.var()
        out.append(rec)
    return out


def audit():
    reg,_=registered()
    raw,data=load_predictions(reg)
    score=np.empty((9,6,7,5))
    common=np.empty((9,7,5))
    variation=np.empty_like(common)
    rng=np.random.default_rng(20261218)
    keymap={k:i for i,k in enumerate(sorted(reg['keys']))}
    weights=rng.exponential(size=(5000,len(keymap)))
    boot=np.zeros((9,5000))
    folds=[]
    near=[]
    for ti,t in enumerate(TASKS):
        with np.load(C/f'features/{t}.npz') as file:
            fp=file['fp']
        with np.load(DATA/f'{t}.npz') as file:
            x=dict(file)
        for f in range(5):
            y,p=data[t,f]
            require(np.isfinite(p).all() and y.var()>0,'invalid predictions')
            residual=p-y
            den=((y-y.mean())**2).sum()
            r2=1-(residual**2).sum(2)/den
            ref=r2_score(np.broadcast_to(y,(54,len(y))).T,p.reshape(54,-1).T,multioutput='raw_values')
            require(np.max(abs(ref-r2.ravel()))<=1e-10,'independent R²')
            score[:,:,ti,f]=r2
            common[:,ti,f]=((y-p.mean(1))**2).sum(1)/den
            variation[:,ti,f]=p.var(1).sum(1)/den
            keys=[raw[t][i]['sample_key'] for i in reg['splits'][f'{t}/{f}']['test']]
            w=weights[:,[keymap[k] for k in keys]]
            centered=y-y.mean()
            scale=w@(centered**2)-(w@centered)**2/w.sum(1)
            boot+=(1-((residual**2).mean(1)@w.T)/scale)/35
            near.extend(neighbors(reg,t,f,y,p,fp,x,raw[t]))
            for a,arm in enumerate(NAMES):
                for j,(pt,ft) in enumerate(SEEDS):
                    err=residual[a,j]
                    folds.append(dict(arm=arm,pt=pt,ft=ft,task=t,fold=f,n=len(y),r2=r2[a,j],
                        rmse=np.sqrt(np.mean(err**2)),mae=np.abs(err).mean()))
    require(np.max(abs(score.mean(1)+common+variation-1))<1e-10,'decomposition')
    require(abs(score[-1].mean()-CFG['targets']['historical_b'])<1e-10,'historical B')
    table('folds.csv',folds)
    table('neighbor_analysis.csv',near)
    import pandas as pd
    frame=pd.DataFrame(near)
    groups=[]
    for t,subset in frame.groupby('task'):
        for group in [0,1,2,3,'hard']:
            g=subset[subset.hard] if group=='hard' else subset[subset.bin==group]
            de=g.dropna(subset=['de'])
            rho=spearmanr(1-de.similarity,de.de).statistic if len(de)>2 else None
            for a in NAMES:
                groups.append(dict(task=t,group=group,n=len(g),descriptive=len(g)<20,arm=a,
                    rmse=np.sqrt(g[a+'_se'].mean()),mae=g[a+'_ae'].mean(),gain=g[a+'_gain'].mean(),rho=rho))
    table('neighbor_groups.csv',groups)
    for name,values in [('common_error',common),('variation',variation)]:
        table(name+'.csv',[dict(arm=a,task=t,fold=f,value=values[i,j,f])
            for i,a in enumerate(NAMES) for j,t in enumerate(TASKS) for f in range(5)])
    summarize(score,common,variation,boot)


def summarize(score,common,variation,boot):
    tasks=score.mean(3)
    cells=tasks.mean(2)
    table('cells.csv',[dict(arm=a,pt=p,ft=s,macro=cells[i,j]) for i,a in enumerate(NAMES)
        for j,(p,s) in enumerate(SEEDS)])
    table('tasks.csv',[dict(arm=a,pt=p,ft=s,task=t,mean=tasks[i,j,k],sd=score[i,j,k].std(ddof=1))
        for i,a in enumerate(NAMES) for j,(p,s) in enumerate(SEEDS) for k,t in enumerate(TASKS)])
    ci={k:np.quantile(a,[.025,.975]).tolist() for k,a in compare(boot).items()}
    write(OUT/'bootstrap.json',dict(seed=20261218,n=5000,intervals=ci))
    diff={}
    for k,a in compare(score).items():
        pt=a.reshape(3,2,7,5).mean((1,2,3))
        d=a.mean((1,2))
        diff[k]=dict(mean=float(d.mean()),positive=int((d>0).sum()),cells=d.tolist(),pt=pt.tolist(),
            task_folds=a.mean(0).tolist(),wins=int((a>0).sum()),losses=int((a<0).sum()),ci=ci[k],
            without_task={t:float(np.delete(a,j,axis=1).mean()) for j,t in enumerate(TASKS)},
            without_pt=[float(np.delete(pt,j).mean()) for j in range(3)],
            common=-float(compare(common)[k].mean()),variation=-float(compare(variation)[k].mean()))
    table('contrasts.csv',[dict(pair=k,**v) for k,v in diff.items()])
    arms={}
    for i,a in enumerate(NAMES):
        m=cells[i].reshape(3,2)
        arms[a]=dict(mean=float(m.mean()),minimum=float(m.min()),maximum=float(m.max()),sd=float(m.std(ddof=1)),
            pt_sd=m.std(0,ddof=1).tolist(),pt_range=np.ptp(m,axis=0).tolist(),ft_range=np.ptp(m,axis=1).tolist(),
            task_range=np.ptp(tasks[i],axis=0).tolist(),over=int((m>.810).sum()))
    x=arms['XD']
    h=diff['XD-AD']
    mean=x['mean']
    targets=dict(application_pass=mean>.810,strong_application_pass=x['minimum']>.810,
        performance_pass=mean>=.814675462276949,better_than_B=mean>.8126351391732879,
        practical_gain_over_B=mean>.8156351391732879,retention_pass=h['mean']>.003,
        fusion_pass=h['mean']>0 and h['positive']>=5 and min(h['pt'])>0 and h['without_task']['xc']>0 and h['ci'][0]>0,
        representation_pass=all(diff['XD-X'+k]['mean']>0 for k in 'SRTQN'),
        stability_pass=max(x['pt_sd'])<=.003 and max(x['pt_range']+x['ft_range'])<=.005 and max(x['task_range'])<=.020,
        interaction=diff['interaction']['mean']>0,tolerance=diff['XD-B']['mean']>=-.001)
    write(OUT/'summary.json',dict(arms=arms,contrasts=diff,targets=targets,rows=282000,missing=720,formal_test=1680,
        independent_review='PENDING'))
    print(targets,flush=True)
