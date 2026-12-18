"""Independent arithmetic over immutable prediction rows. No model imports."""
import csv
import json
from collections import defaultdict
from itertools import product
import numpy as np
from scripts.repeat_pose_common import (ARCHIVE,OUT,DATA,DOWN,C,B,CFG,TASKS,read,write,checked,require,
    iso,sha256,digest)

SEEDS=list(product(CFG['paired_pt'],CFG['ft']))
FOLDS=list(product(TASKS,range(5)))
PAPER=[.934,.923,.911,.839,.787,.856,.423]


def csvrows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def table(name,records):
    with (OUT/name).open('x') as stream:
        w=csv.DictWriter(stream,fieldnames=records[0])
        w.writeheader()
        w.writerows(records)


def verify():
    h=read(OUT/'registered.json')['sha']
    reg=read(checked(OUT/'registration.json',h))
    seal=read(OUT/'seal.json')
    frozen=read(checked(OUT/'frozen.json',seal['sha']))
    jobs=read(OUT/'jobs.json')
    units=reg['units']
    foldrows=csvrows(OUT/'folds.csv')
    folds={r['unit']:r for r in foldrows}
    require(len(foldrows)==len(units) and set(folds)==set(units)==set(frozen['units'])==set(jobs['fit'])==set(jobs['test']),'matrix')
    require(h==seal['registration']==frozen['registration'] and seal['exit']==jobs['control']['seal']['exit']==0
        and max(v['end'] for v in jobs['fit'].values())<frozen['time']<=jobs['control']['seal']['end']<=seal['time']<
        min(v['start'] for v in jobs['test'].values()),'global freeze')
    rows=read(C/'rows.json')
    truth={t:[json.loads(line) for line in (DOWN/f'{t}.jsonl').read_text().splitlines()] for t in TASKS}
    data={}
    total=missing=steps=0
    errors=[]
    for key,u in units.items():
        t,k=u['task'],u['fold']
        a=u['arm']
        s=(u['pt'],u['ft'])
        d=OUT/'predictions'/key
        b=OUT/'bundles'/key
        model=frozen['units'][key]
        checked(b/'best.pt',model['sha'])
        fit=read(checked(b/'receipt.json',jobs['fit'][key]['receipt']))
        test=read(checked(d/'receipt.json',jobs['test'][key]['receipt']))
        require(jobs['fit'][key]['exit']==jobs['test'][key]['exit']==0 and fit['steps']==u['expected_steps']
            and test['model']==fit['sha']==model['sha'] and test['registration']==fit['registration']==h
            and test['unit']==fit['unit']==key and test['start']>seal['time'],'receipts '+key)
        if a!='G0':
            history=[json.loads(line) for line in checked(b/'history.jsonl',fit['history']).read_text().splitlines()]
            require(len(history)==70 and min(history,key=lambda x:x['validation_rmse'])==fit['selected'],'BEST')
        steps+=fit['steps']
        f=folds[key]
        require(test['sha']==f['prediction_sha'],'raw hash')
        raw=read(checked(d/'raw.json',test['sha']))
        scored=read(checked(d/'scored.json',f['scored_sha']))
        ii=u['roles']['test']
        train=np.array([truth[t][i]['label'] for i in u['roles']['train']])
        require((float(train.mean()),float(train.std()))==(u['mu'],u['sd']),'scaler')
        for i,x,r in zip(ii,raw,scored,strict=True):
            z=truth[t][i]
            require(z['fold_membership'][k]['role']=='test' and (i,x['key'],x['smiles'],x['available'])==
                (z['original_row'],z['sample_key'],z['normalized_smiles'],z['geometry_status']=='PASS') and
                r==dict(x,truth=z['label']) and x==dict(rows[t][i],standardized=x['standardized'],
                prediction=x['standardized']*u['sd']+u['mu']),key)
        y=np.array([r['truth'] for r in scored],dtype='d')
        p=np.array([r['prediction'] for r in raw],dtype='d')
        miss=sum(not r['available'] for r in raw)
        require(miss==int(f['missing']) and len(y)==int(f['n']) and np.isfinite(p).all() and y.std()>0,key)
        total+=len(y)
        missing+=miss
        e=p-y
        m=dict(r2=1-e@e/((y-y.mean())@(y-y.mean())),rmse=np.sqrt(e@e/len(y)),mae=np.mean(abs(e)))
        errors.extend(abs(float(f[n])-v) for n,v in m.items())
        data[a,s,t,k]=(m['r2'],p)
    require((steps,total,missing)==tuple(reg['counts'][k] for k in ('updates','rows','missing')),'work')
    archive={('CHAINMAP','P'):'archive_P',('CONTACTPH','B'):'archive_B',('TDRPH','K'):'archive_K'}
    for r in csvrows(ARCHIVE/'folds.csv'):
        a=archive.get((r['run'],r['arm']))
        if a:
            s=(int(r['pt']),int(r['ft']))
            t,k=r['task'].lower(),int(r['fold'])
            data[a,s,t,k]=(float(r['r2']),None)
    groups={}
    for t,k in FOLDS:
        ii=next(u['roles']['test'] for u in units.values() if (u['task'],u['fold'])==(t,k))
        groups[t,k]=([rows[t][i] for i in ii],np.array([truth[t][i]['label'] for i in ii]))
        if ('G0',(42,None),t,k) in data:
            for s in SEEDS:
                d=B/'test'/f'{s[0]}-{s[1]}-{t}-{k}'
                path=checked(d/'B/predictions.csv',read(d/'complete.json')['arms']['B']['sha'])
                old=csvrows(path)
                y=groups[t,k][1]
                require([(int(z['row']),z['sample_key'],float(z['y_true'])) for z in old]==
                    [(i,rows[t][i]['key'],v) for i,v in zip(ii,y)],'B archive')
                p=np.array([float(z['y_pred']) for z in old])
                r2=data['archive_B',s,t,k][0]
                errors.append(abs(1-((p-y)**2).sum()/((y-y.mean())**2).sum()-r2))
                data['archive_B',s,t,k]=(r2,p)
    arms=list(dict.fromkeys(key[0] for key in data))
    scores={a:np.array([[data[a,s,t,k][0] for t,k in FOLDS] for s in
        (SEEDS if a!='G0' else [(p,None) for p in CFG['paired_pt']])]).reshape(-1,7,5) for a in arms}
    for a,v in read(OUT/'metrics.json').items():
        errors.append(abs(scores[a].mean()-v))
    require(max(errors)<=1e-10,'independent metric disagreement')
    return reg,data,scores,groups,float(max(errors))


def statistics(scores):
    cells=[]
    summary={}
    for a,x in scores.items():
        means=x.mean(2)
        macros=means.mean(1)
        seeds=SEEDS if a!='G0' else [(p,None) for p in CFG['paired_pt']]
        for i,(p,f) in enumerate(seeds):
            for j,t in enumerate(TASKS):
                cells.append(dict(arm=a,pt=p,ft=f,task=t,mean=means[i,j],sd=x[i,j].std(ddof=1),macro=macros[i]))
        summary[a]=dict(mean=macros.mean(),sd=macros.std(ddof=1),minimum=macros.min(),maximum=macros.max(),
            over=int((macros>.810).sum()),macros=macros.tolist(),tasks=means.mean(0).tolist(),
            performance_pass=bool(macros.mean()-CFG['base']>=.010))
        if len(seeds)==6:
            z=macros.reshape(3,2)
            sd=z.std(0,ddof=1).max()
            span=max(np.ptp(z,axis=0).max(),np.ptp(z,axis=1).max())
            task_span=np.ptp(means,axis=0).max()
            summary[a].update(max_pt_sd=sd,max_axis_range=span,max_task_range=task_span,
                              stability=bool(sd<=.003 and span<=.005 and task_span<=.020))
    table('cells.csv',cells)
    return summary


def differences(x):
    out={}
    for pair in CFG['comparisons']:
        if pair=='J-J0-N1+N0':
            if 'J' in x:
                out[pair]=(x['J']-x['J0'])-(x['N1']-x['N0'])
        elif pair=='B-G0':
            if 'G0' in x:
                out[pair]=x['archive_B'].reshape(3,2,*x['archive_B'].shape[1:]).mean(1)-x['G0']
        else:
            a,b=pair.split('-')
            if a in x and b in x:
                out[pair]=x[a]-x[b]
    return out


def contrasts(scores):
    rows=[]
    for name,x in differences(scores).items():
        group=x.mean(2).mean(1)
        pt=group.reshape(3,-1).mean(1)
        good=int((group>0).sum())
        loss=int((x<0).sum())
        win=int((x>0).sum())
        masked=[]
        for f in range(5):
            values=x.mean(2)
            values[:,4:6]=np.delete(x[:,4:6],f,axis=2).mean(2)
            masked.append(values.mean())
        rows.append(dict(pair=name,mean=group.mean(),groups=group.tolist(),pt=pt.tolist(),tasks=x.mean((0,2)).tolist(),
            folds=x.mean(0).tolist(),positive=good,wins=win,ties=x.size-win-loss,losses=loss,
            drop_task=[float(np.delete(x,i,axis=1).mean()) for i in range(7)],drop_eps_nc=np.array(masked).tolist(),
            direction=bool(group.mean()>0 and good>=5 and (pt>0).all()) if len(group)==6 else None))
    return rows


def diagnostics(data,scores,groups):
    # Shared exponential weights indexed by material, including overlaps between tasks.
    seed,n=CFG['bootstrap']
    names=sorted({r['key'] for rows,y in groups.values() for r in rows})
    index={v:i for i,v in enumerate(names)}
    weights=np.random.default_rng(seed).exponential(size=(n,len(names)))
    total={a:np.zeros((len(scores[a]),n)) for a in scores if a not in ('archive_K','archive_P')
           and (a!='archive_B' or 'G0' in scores)}
    info=read(DATA/'pose_manifest.json')
    variation=[]
    strata=defaultdict(list)
    examples=defaultdict(list)
    for t,k in FOLDS:
        rows,y=groups[t,k]
        sst=((y-y.mean())**2).sum()
        w=weights[:,[index[r['key']] for r in rows]]
        center=w@y/w.sum(1)
        den=(w*(y[None]-center[:,None])**2).sum(1)
        require(den.min()>0,'weighted SST')
        mse={}
        for a in total:
            seeds=SEEDS if a!='G0' else [(p,None) for p in CFG['paired_pt']]
            p=np.stack([data[a,s,t,k][1] for s in seeds])
            err=(p-y)**2
            total[a]+=(1-(err@w.T)/den)/35
            mse[a]=err.mean(0)
            E=((p.mean(0)-y)**2).sum()/sst
            V=p.var(0).sum()/sst
            check=abs(1-scores[a][:,TASKS.index(t),k].mean()-E-V)
            require(check<=1.e-10,'E+V')
            variation.append(dict(arm=a,task=t,fold=k,E=E,V=V,error=check))
        if 'J' not in mse:
            continue
        for i,row in enumerate(rows):
            key=row['key']
            d=info[key]
            level=dict(views=d['views'],converged=d['converged'],backbone=d['backbone'],
                sin_bin=None if not d['sites'] else int(d['min_sin']*10)/10)
            for name,v in level.items():
                strata[name,str(v)].append((key,(mse['I'][i]-mse['J'][i])/sst/35))
            if t in ('eps','nc','xc'):
                examples[t].append(dict(**row,fold=k,improvement=mse['N1'][i]-mse['J'][i],truth=y[i],**level))
    intervals={k:np.quantile(x.mean(0),[.025,.975]).tolist() for k,x in differences(total).items()}
    table('variation.csv',variation)
    if strata:
        table('strata.csv',[dict(field=k,level=v,keys=len(set(x for x,y in vs)),rows=len(vs),
            contribution=sum(y for x,y in vs)) for (k,v),vs in strata.items()])
        errors=[]
        for t,items in examples.items():
            ranked=sorted(items,key=lambda x:x['improvement'])
            with np.load(C/'features'/f'{t}.npz') as f:
                fp=f['fp']
            for x in ranked[:5]+ranked[-5:]:
                pool=[r for r in items if r['fold']!=x['fold'] and r['key']!=x['key']]
                near=max(pool,key=lambda r:fp[x['row'],r['row']])
                errors.append(dict(**x,nearest=near['smiles'],similarity=float(fp[x['row'],near['row']]),
                    nearest_truth=near['truth'],label_range=[min(r['truth'] for r in pool),max(r['truth'] for r in pool)]))
        table('errors.csv',errors)
    return intervals


def figures(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    real=[r for r in rows if len(r['groups'])==6]
    m=np.array([r['groups'] for r in real])*1000
    lim=max(abs(m).max(),1e-10)
    fig,ax=plt.subplots(figsize=(9,5))
    im=ax.imshow(m,cmap='RdBu',vmin=-lim,vmax=lim,aspect='auto')
    ax.set_xticks(range(6),[f'{p}/{f}' for p,f in SEEDS])
    ax.set_yticks(range(len(real)),[r['pair'] for r in real])
    for (i,j),v in np.ndenumerate(m):
        ax.text(j,i,f'{v:.2f}',ha='center',va='center',color='white' if abs(v)>.6*lim else 'black')
    fig.colorbar(im,label='Macro R² difference × 1000')
    fig.tight_layout()
    fig.savefig(OUT/'pairs.svg')
    if (OUT/'strata.csv').exists():
        fig,axes=plt.subplots(2,2,figsize=(14,8))
        for ax,name in zip(axes.flat,['views','converged','backbone','sin_bin']):
            z=[x for x in csvrows(OUT/'strata.csv') if x['field']==name]
            z.sort(key=lambda x:float(x['level']) if x['level'] not in ('None','True','False') else -1)
            ax.bar(range(len(z)),[float(x['contribution'])*1000 for x in z])
            ax.set_xticks(range(len(z)),[x['level']+' ('+x['keys']+')' for x in z],rotation=90,fontsize=7)
            ax.set_title(name+' (unique structures)')
        fig.suptitle('J minus I · contribution to macro R² × 1000')
        fig.tight_layout()
        fig.savefig(OUT/'geometry.svg')
        fig,axes=plt.subplots(1,3,figsize=(10,3))
        axes[0].plot([-1,0,1],[.4,0,.2],'o-')
        for i,text in enumerate(['RU −1','RU 0','RU +1']):
            axes[0].text(i-1,.55,text,ha='center')
        for s,name in [(-1,'L'),(1,'U')]:
            axes[0].annotate(name,(s*.9,.3 if s<0 else .16),(0,.05),arrowprops=dict(arrowstyle='->'))
        axes[0].set(xlim=(-1.4,1.4),ylim=(-.2,.7),title='Same canonical site')
        axes[0].axis('off')
        for ax,name,w in zip(axes[1:],['J','I'],[np.eye(3)/3,np.ones((3,3))/9]):
            ax.imshow(w,vmin=0,vmax=1/3,cmap='Blues')
            ax.set(title=name,xlabel='Right view',ylabel='Left view',xticks=range(3),yticks=range(3))
            for (i,j),v in np.ndenumerate(w):
                ax.text(j,i,f'{v:.3f}',ha='center',va='center',color='white' if v>.2 else 'black')
        fig.tight_layout()
        fig.savefig(OUT/'mechanism.svg')


def audit():
    reg,data,scores,groups,err=verify()
    summary=statistics(scores)
    contrasts_all=contrasts(scores)
    intervals=diagnostics(data,scores,groups)
    for r in contrasts_all:
        r['interval']=intervals[r['pair']]
    table('contrasts.csv',contrasts_all)
    figures(contrasts_all)
    by={r['pair']:r for r in contrasts_all}
    decisions={}
    if 'J' in summary:
        j=summary['J']
        decisions=dict(target_met=bool(j['mean']>.810),stability=j['stability'],
            mechanism=all(by['J-'+a]['direction'] for a in ('I','A','N1')),
            practical=bool(by['J-N1']['mean']>.003),performance_pass=j['performance_pass'])
    keep={}
    for a,b in CFG['retention_controls'].items():
        if a in summary:
            gain=float((scores[a]-scores[b]).mean(2).mean(1).mean())
            keep[a]=dict(control=b,gain=gain,eligible=gain>.003)
    write(OUT/'retention.json',dict(controls=keep,protected=['I','N1','N0'],status='pending external review and dependency inventory'))
    write(OUT/'summary.json',dict(utc=iso(),arms=summary,decisions=decisions,comparisons=contrasts_all,
        independent_numeric_max_error=err,independent_review='PENDING',counts=reg['counts']))
    lines=['# UA3D-REPEAT-POSE/r1','共享开发评价。P、B、K 为公开归档，G0 只有三个 PT，其余为本轮单模型。','',
        '|臂|均值|SD|最低|最高|过线|参数量|','|---|---:|---:|---:|---:|---:|---:|']
    for a,r in summary.items():
        params=next((u['parameters'] for u in reg['units'].values() if u['arm']==a),'归档')
        lines.append(f"|{a}|{r['mean']:.3f}|{r['sd']:.3f}|{r['minimum']:.3f}|{r['maximum']:.3f}|{r['over']}/{len(r['macros'])}|{params}|")
    lines+=['','## 判定']+[f'- {k}  '+('通过' if v else '未通过') for k,v in decisions.items()]
    lines+=['','## 配对差与结构组成敏感性','|比较|均值|正向组数|95% 区间|方向条件|','|---|---:|---:|---|---|']
    for r in contrasts_all:
        l,h=r['interval']
        uncertain='方向仍有不确定性' if l<=0<=h else ''
        lines.append(f"|{r['pair']}|{r['mean']:+.3f}|{r['positive']}/{len(r['groups'])}|[{l:+.3f}, {h:+.3f}] {uncertain}|{r['direction']}|")
    lines+=['','2000 次共享键指数重采样，只描述固定预测的材料组成敏感性。B−G0 仅诊断旧均值路径。',
        '神经推理依赖完整特征包、冻结 O 及折内变换，G0 另需有序训练特征及中心。独审待完成。']
    if 'J' in summary:
        lines+=['','## 论文数值对照','paper5_outer 五折，3 PT × 2 FT。SOTA_RESULT.md 是配置包络，Egc/Xc 样本与论文不同，折与种子未证实等价。',
            '|任务|J|论文最佳|模型|差值|','|---|---:|---:|---|---:|']
        for t,y,x in zip(TASKS,summary['J']['tasks'],PAPER):
            model='Periodic-TDL'+(' (+Chem, +RC)' if t in ('egb','egc') else '')
            lines.append(f'|{t}|{y:.3f}|{x:.3f}|{model}|{y-x:+.3f}|')
    with (OUT/'report.md').open('x') as stream:
        stream.write('\n'.join(lines)+'\n')
    with (OUT/'independent_review.md').open('x') as stream:
        stream.write(f'待执行者之外的审查者核对。程序独立复算最大差 {err:.3e}。\n')


if __name__=='__main__':
    audit()
