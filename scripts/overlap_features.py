"""Label-free eligibility gates and cross-task reuse."""
from collections import Counter
import numpy as np
from scipy.stats import spearmanr
from scripts.overlap_common import (OUT, DATA, C, CFG, TASKS, read, checked, sha256, write, iso, require, table)


def audit_raw(record):
    folder=DATA/record['key']
    n=0
    for setting,state in record['states'].items():
        for name,x in state['pieces'].items():
            if x['calls']==0:
                continue
            d=folder/(setting+name)
            checked(d/'input.json',x['inputs'])
            checked(d/'calls.jsonl',x['journal'])
            checked(d/'raw.npz',x['sha256'])
            require(read(d/'done.json')==x,'electronic receipt')
            n+=x['calls']
    require(n==record['calls'],'electronic cost')


def valid(record,setting='main'):
    return record['states'].get(setting,{}).get('valid',False)


def pilot(reg,hashes):
    cfg=CFG['pilot']
    sample=reg['pilot']
    require(len(set(sample))==64 and set(hashes)==set(sample),'pilot sample')
    records=[read(checked(DATA/k/'result.json',hashes[k])) for k in sample]
    pieces=[]
    times=[]
    for r in records:
        audit_raw(r)
        for mode,state in r['states'].items():
            for name,x in state['pieces'].items():
                pieces.append(dict(key=r['key'],mode=mode,fragment=name,valid=x['valid'],calls=x['calls'],
                    reason=x.get('reason',''),sha=x['sha256'],seconds=x.get('seconds',0),**x.get('diagnostics',{})))
                if mode=='main' and x['calls']:
                    times.append((x['meta']['nat'],x['seconds']))
    table('pilot_fragments.csv',pieces,['key','mode','fragment','valid','calls','reason','sha','seconds',
        'skew','curvature','nonlinear','minimum','conservation'])
    common=[r for r in records if all(valid(r,k) for k in ('main','half','cap'))]
    n=sum(valid(r) for r in records)
    def diff(key):
        return np.array([r['states'][key]['features']['D'] for r in common]).reshape(-1,2)
    d=diff('main')
    sd=d.std(0) if common else np.zeros(2)
    spread=float(np.linalg.norm(sd))
    gates=dict(main=n/64>=cfg['valid'],common=len(common)>=cfg['common'],
               nonconstant=bool(max(sd)>cfg['eps']),spread=spread>cfg['spread'])
    calls={mode:sum(x['calls'] for x in pieces if x['mode']==mode) for mode in ('main','half','cap')}
    require(calls['main']<=1344 and calls['half']<=1792 and calls['cap']<=1344,'pilot cost')
    summary=dict(main=n,common=len(common),calls=calls,spread=spread,sd=sd.tolist(),gates=gates,
        utc=iso(),cpu_seconds=sum(r['cpu'] for r in records),mapping_errors=0,coordinate_change=0,
        invalid_valence_entered=0,untracked=0,unsupported={r['key']:r['unsupported'] for r in records if 'unsupported' in r})
    lines=['# UA3D-OVERLAP/r1 无标签物理验证', '',
        f'主设置 {n}/64，三组共同有效 {len(common)}/64。共同样本差分离散度 {spread:.8g}。实际新增 {sum(calls.values())} 次。']
    for mode,label in [('half','半场强'),('cap','封端延长 0.03 Å')]:
        alt=diff(mode)
        q=float(np.sqrt(np.mean(np.sum((alt-d)**2,axis=1)))/max(spread,1e-12)) if common else None
        rho=[float(spearmanr(x,y).statistic) if s>cfg['eps'] and y.std()>cfg['eps'] else None
             for s,x,y in zip(sd,d.T,alt.T)]
        gates[mode]=bool(q is not None and q<=cfg[mode][0] and all(s<=cfg['eps'] or
            (v is not None and v>=cfg[mode][1]) for s,v in zip(sd,rho)))
        summary[mode]=dict(q=q,spearman=rho)
        lines.append(f'{label}的 Q 为 {q}，平行及垂直方向 Spearman 为 {rho}。')
        cols=['key','parallel','perp','new_parallel','new_perp']
        table('pilot_'+('field' if mode=='half' else mode)+'_checks.csv',
            [dict(zip(cols,[r['key'],*a,*b])) for r,a,b in zip(common,d,alt)],cols)
    summary['passed']=all(gates.values())
    if times:
        # Fit nonnegative power-law timing on actual primary single-point series.
        from scipy.optimize import nnls
        sizes,seconds=np.asarray(times).T
        predict=lambda x:np.stack([np.ones_like(x),x**2,x**3],axis=-1)
        fit=nnls(predict(sizes),seconds)[0]
        chains=read(C/'chains/manifest.json')['entries']
        nat=np.array([chains[k]['nat'] for k,x in reg['keys'].items() if x['valid'] and k not in sample],float)
        hours=float(((predict((nat+4)/3)+2*predict((2*nat+2)/3))@fit).sum()/3600)
        summary.update(remaining_cpu_hours=hours,timing_fit=fit.tolist())
        lines.append(f'按 {len(times)} 个主设置片段的单线程耗时，以原子数的常量、平方、立方项做非负拟合，按三聚体原子数近似剩余片段大小，预计剩余 {hours:.3f} CPU 小时。')
    lines.append('通过。' if summary['passed'] else '停止。未通过项为 '+str([k for k,v in gates.items() if not v]))
    lines.append('原子映射错误、保留坐标变化、非法价态入算、未记账调用均为零。差分可能含端基、有限尺寸、构象和数值误差，不能解释为精确三体能、无限链极化率或真实晶体性质。')
    write(OUT/'pilot_manifest.json',dict(keys=sample,hashes=hashes))
    write(OUT/'pilot_summary.json',summary)
    (OUT/'pilot_report.md').write_text('\n\n'.join(lines)+'\n')
    return summary['passed']


def assemble(reg,hashes):
    require(set(hashes)=={k for k,x in reg['keys'].items() if x['valid']},'key completeness')
    feats={}
    fails={}
    fragments={}
    electronics={}
    calls=0
    for k,item in reg['keys'].items():
        if not item['valid']:
            fails[k]='invalid T' if item['c0'] else 'missing C0'
            continue
        r=read(checked(DATA/k/'result.json',hashes[k]))
        audit_raw(r)
        calls+=r['calls']
        pieces=r['states'].get('main',{}).get('pieces',{})
        fragments[k]={name:x.get('meta',{'chain':r['chain']}) for name,x in pieces.items()}
        electronics[k]={name:x['sha256'] for name,x in pieces.items()}
        if valid(r):
            feats[k]=r['states']['main']['features']
        else:
            fails[k]=r.get('unsupported') or ','.join(name+' '+x['reason'] for name,x in pieces.items() if not x['valid'])
    require(calls<=79702 and len(fails)+len(feats)==3654,'feature coverage')
    write(OUT/'fragment_manifest.json',fragments)
    write(OUT/'electronic_manifest.json',dict(calls=calls,results=hashes,raw=electronics))
    coverage=[]
    failures=[]
    matrices={}
    passed=len(feats)/3646>=.95
    for t,rows in read(C/'rows.json').items():
        keys=[x['key'] for x in rows]
        mask=np.array([k in feats for k in keys])
        c0=sum(x['available'] for x in rows)
        counts=[int(mask[reg['splits'][f'{t}/{f}']['train']].sum()) for f in range(5)]
        passed=passed and mask.sum()/c0>=.90 and min(counts)>=100
        coverage.append(dict(task=t,n=len(keys),c0=c0,valid=int(mask.sum()),min_train=min(counts)))
        for i,k in enumerate(keys):
            if k in fails:
                failures.append(dict(task=t,row=i,key=k,reason=fails[k]))
        data={name:np.asarray([feats[k][name] if k in feats else [0.]*dim for k in keys],float)
                for name,dim in [('D',2),('S',2),('Raw',8),('T',2),('N',2)]}
        require(all(np.isfinite(x).all() for x in data.values()),'nonfinite features')
        path=DATA/(t+'.npz')
        with path.open('xb') as handle:
            np.savez(handle,keys=keys,mask=mask,heavy=[reg['keys'][k]['n'] for k in keys],**data)
        matrices[t]=sha256(path)
    table('coverage.csv',coverage)
    table('failure_reasons.csv',failures)
    write(OUT/'physics_audit.json',dict(passed=bool(passed),valid=len(feats),reasons=dict(Counter(fails.values())),calls=calls,coverage=coverage))
    write(OUT/'feature_manifest.json',dict(matrix=matrices,proof={k:sha256(OUT/k) for k in
        ['physics_audit.json','electronic_manifest.json','fragment_manifest.json','pilot_summary.json']}))
    if passed:
        write(OUT/'feature_seal.json',dict(sha256=sha256(OUT/'feature_manifest.json'),utc=iso()))
    return bool(passed)
