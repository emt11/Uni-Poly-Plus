"""Evaluation process. Called only after the full matrix of raw predictions is closed."""
import csv
import numpy as np
from scripts.repeat_pose_common import OUT,C,DOWN,read,checked,require,write,sha256
from scripts.response_common import read_y
from scripts.repeat_pose_run import complete


def score():
    from sklearn.metrics import r2_score,mean_absolute_error,mean_squared_error
    h=read(OUT/'registered.json')['sha']
    reg=read(checked(OUT/'registration.json',h))
    jobs=read(OUT/'jobs.json')['test']
    complete(reg['units'],jobs,'test')
    rows=read(C/'rows.json')
    results=[]
    for key,u in reg['units'].items():
        d=OUT/'predictions'/key
        rec=read(checked(d/'receipt.json',jobs[key]['receipt']))
        data=read(checked(d/'raw.json',rec['sha']))
        t,f=u['task'],u['fold']
        idx=u['roles']['test']
        require([dict((k,x[k]) for k in rows[t][i]) for x,i in zip(data,idx,strict=True)]==
                [rows[t][i] for i in idx],key)
        checked(DOWN/f'{t}.jsonl',u['inputs']['labels'])
        y=read_y(t,f,idx,rows[t],'test')
        p=np.array([r['prediction'] for r in data])
        require(np.isfinite(p).all() and y.std()>0,key)
        write(d/'scored.json',[dict(r,truth=v) for r,v in zip(data,y)])
        results.append(dict(unit=key,arm=u['arm'],pt=u['pt'],ft=u['ft'],task=t,fold=f,n=len(y),
            missing=sum(not r['available'] for r in data),r2=float(r2_score(y,p,force_finite=False)),
            rmse=float(mean_squared_error(y,p)**.5),mae=float(mean_absolute_error(y,p)),
            prediction_sha=rec['sha'],scored_sha=sha256(d/'scored.json')))
    with (OUT/'folds.csv').open('x') as stream:
        w=csv.DictWriter(stream,fieldnames=results[0])
        w.writeheader()
        w.writerows(results)
    means={}
    for r in results:
        means.setdefault(r['arm'],[]).append(r['r2'])
    write(OUT/'metrics.json',{a:float(np.mean(v)) for a,v in means.items()})


if __name__=='__main__':
    score()
