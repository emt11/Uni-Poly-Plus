"""Recompute the published scores from retained prediction files without training or inference."""
from statistics import fmean, stdev

from scripts.chain_common import ROOT, OUT, TASKS, GROUPS, read_json, require, sha256
from scripts.ph_stability_eval import prediction_scores, cell_summary, load_cohort, HISTORICAL_BASE


def main():
    cohort,_=load_cohort(ROOT)
    summary=read_json(OUT/'summary.json')
    predicted=read_json(OUT/'predictions.json')
    frozen=read_json(OUT/'frozen.json')
    require(sha256(OUT/'registration.json')==summary['registration']==predicted['registration']==
            frozen['registration'] and frozen['time']<predicted['time'],'registration or freeze')
    n=missing=0
    for a,seed in GROUPS:
        group=f'{a}/{seed}'
        cell=summary['cells'][group]
        scores={}
        for task in TASKS:
            scores[task]=[]
            for fold in range(5):
                key=f'{group}/{task}/{fold}'
                file=OUT/'test'/key/'predictions.csv'
                require(sha256(file)==predicted['predictions'][key],key)
                metrics=prediction_scores(file,cohort[task],fold)
                require(metrics==cell['metrics'][task][fold],key)
                n+=metrics['rows']
                missing+=metrics['geometry_missing']
                scores[task].append(metrics['r2'])
        check=cell_summary(scores)
        require(all(cell[k]==v for k,v in check.items()) and
                cell['performance_pass']==(check['macro']-HISTORICAL_BASE>=.010),group)
    require((n,missing,len(predicted['predictions']))==(188000,480,1120),'coverage')
    for arm,entry in summary['summary'].items():
        values=[summary['cells'][k]['macro'] for k in entry['keys']]
        require(entry['mean']==fmean(values) and entry['sd']==stdev(values) and
                entry['span']==max(values)-min(values),arm)
    retained=read_json(OUT/'retained.json')['best']
    for key,digest in retained.items():
        require(sha256(OUT/'ft'/key/'best.pt')==digest==frozen['best'][key],key)
    print('verified',len(GROUPS),'trajectories',n,'rows',missing,'missing 3D rows',len(retained),'controls')


if __name__=='__main__':
    main()
