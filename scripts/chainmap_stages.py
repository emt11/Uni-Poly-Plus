"""Dependencies of the preregistered runs. No model score is read by dispatch."""
import time
from scripts.chainmap_common import (CACHE, FOLDS, OUT, PLAN, SEEDS, TASKS, TUNES,
        iso, read_json, require, sha256, write)

DEVICES=(3,2)
BASE_TESTS=['tests/test_chainmap_'+v+'.py' for v in ('topology','surface','contract')]


def done(c,name):
    return any(e['name']==name and e['exit']==0 for e in c.jobs.values())


def grade(c,tests,key):
    if not done(c,key):
        tmp=CACHE/'runtime'/(c.revision+'-'+key)
        require(not tmp.exists() and tmp.resolve()==tmp,'occupied test scratch space')
        c.solo(key,['-m','pytest','-q','-p','no:cacheprovider','--basetemp',str(tmp),*tests],cpus=1)


def units():
    """Longer tasks first, sorted only by training row count."""
    splits=read_json(OUT/'inputs.json')['splits']
    return sorted([(s,t,k,f) for s in SEEDS for t in TUNES for k in TASKS for f in FOLDS],
                  key=lambda v:-len(splits[f'{v[2]}/{v[3]}']['train']))


def unit(row):
    return '-'.join(map(str,row))


def isolate_failure(c,key,reason):
    """Only called with a reviewed, named failed attempt in a later revision."""
    job=c.jobs[key]
    name=job['name']
    require(reason and not done(c,name) and job['exit'] not in (None,0) and
            not key.startswith(c.revision+'--') and not c.active,'failure not reconciled')
    require(name.startswith(('P-','O-','fit-')),'isolation only for neural units')
    path=OUT/'parent'/name[4:] if name.startswith('fit-') else OUT/'pretrain'/name[0]/name[2:]
    root=OUT/'failures'/key
    root.mkdir(parents=True)
    require(not (path/'sealed.json').exists() and path.resolve()==path,'protect a sealed or nonlocal unit')
    files={str(p.relative_to(path)):sha256(p) for p in path.rglob('*') if p.is_file()}
    write(root/'receipt.json',dict(prior=job,utc=iso(),reason=reason,files=files,revision=c.revision))
    if path.exists():
        path.rename(root/'partial')


def training(c):
    require(done(c,'prepare') and read_json(OUT/'prepare.json')['plan']==PLAN,'unsealed input')
    require(not (OUT/'frozen.json').exists() and not (OUT/'formal').exists(),'closed training stage')
    tests=BASE_TESTS
    if c.revision=='r1-02a':
        require(c.jobs['r1-02--suite-base']['exit']==1,'missing original suite receipt')
        tests=[BASE_TESTS[0]+'::test_relative_'+v for v in
               ('exchange_uses_only_triangles_present_in_real_views',
                'isomorphism_and_unordered_views_are_invariant')]
    grade(c,tests,'suite-base')
    if not done(c,'resume-inputs'):
        c.solo('resume-inputs',['-m','scripts.chainmap_resume'])
    matrix=units()
    require(len(matrix)==len(set(matrix))==210,'parent grid')
    # The controller charges each attempt before spawning, even on signals.
    cpus={'chains':6,'order':6,'field':8,'geometry':6,'features':1}
    requirements={'chains':(),'order':(),'geometry':('chains',),'field':('chains',),
                  'features':('geometry','field')}
    all_names=set(cpus)|{f'{a}-{s}' for a in ('P','O') for s in SEEDS}|{'fit-'+unit(r) for r in matrix}
    while True:
        c.tick()
        if c.errors:
            # No new launch on a failed stage. Already active independent
            # jobs can finish and are preserved for resumption.
            c.drain()
            raise RuntimeError('reconcile failed jobs '+str(c.errors))
        finished={x['name'] for x in c.jobs.values() if x['exit']==0}
        if all_names<=finished:
            require(not c.active,'trailing training jobs')
            break
        occupied={c.jobs[k]['name'] for k in c.active}
        remaining=all_names-finished-occupied
        for name,cost in cpus.items():
            if name in remaining and all(d in finished for d in requirements[name]):
                args=['-m','scripts.chainmap_features',name] if name!='order' else ['-m','scripts.chainmap_order']
                c.launch(name,args,cpus=cost)
        # A later PT root waits for proof that the first replica window ran.
        # No loss, validation or fitted coefficient conditions entry.
        worked=OUT/'pretrain/P/42/consumption.json'
        p_ready=('P-42' in finished or (worked.is_file() and read_json(worked).get('completed',0)>=1))
        prior_fits=[c.jobs[k]['name'] for k in c.active if c.jobs[k]['name'].startswith('fit-')]
        ft_ready=any(k.startswith('fit-') for k in finished)
        if prior_fits and not ft_ready:
            path=OUT/'parent'/prior_fits[0][4:]/'consumption.json'
            ft_ready=path.is_file() and read_json(path).get('epochs',0)>=1
        for gpu in DEVICES:
            local=[c.jobs[k] for k in c.active if c.jobs[k]['gpu']==gpu]
            if len(local)>=3 or any(e['stage']=='pt' for e in local):
                continue
            waiting=[(a,s) for a in ('P','O') for s in SEEDS if f'{a}-{s}' in remaining and
                     ((a=='P' and (s==42 or p_ready)) or (a=='O' and 'order' in finished))]
            if waiting and not local:
                a,s=waiting[0]
                name=f'{a}-{s}'
                if c.launch(name,['-m','scripts.chainmap_network',a,str(s)],cpus=5 if a=='P' else 1,gpu=gpu,stage='pt'):
                    remaining.remove(name)
                continue
            if prior_fits and not ft_ready:
                continue
            fit=next((r for r in matrix if 'fit-'+unit(r) in remaining and f'P-{r[0]}' in finished),None)
            if fit is None:
                continue
            name='fit-'+unit(fit)
            if c.launch(name,['-m','scripts.chainmap_network','fit',*map(str,fit)],gpu=gpu,stage='ft'):
                remaining.remove(name)
                prior_fits.append(name)
        time.sleep(6)
    write(OUT/'training.json',dict(plan=PLAN,utc=iso(),jobs=sorted(all_names),units=matrix,
                features=sha256(OUT/'features.json'),order=sha256(CACHE/'order/manifest.json')))


def downstream(c,mode):
    """One parent fold per worker for fitting. Each sealed model is evaluated once."""
    for_test=mode=='test'
    require(mode in ('test','solve'),'unknown downstream stage')
    require(read_json(OUT/'training.json')['plan']==PLAN,'training not complete')
    if not for_test:
        require(not (OUT/'frozen.json').exists() and not (OUT/'formal').exists(),'closed fitting stage')
        grade(c,['tests/test_chainmap_gp.py'],'suite-gp')
        if not done(c,'register'):
            c.solo('register',['-m','scripts.chainmap_audit','register'])
    else:
        require(done(c,'seal') and (OUT/'seal.json').is_file(),'incomplete freeze')
    work=units()
    if for_test:
        # Every job claims all seven arms for its fold before the shared
        # forward. A partial claim is not eligible to run a second time.
        launched={x['name'] for x in c.jobs.values() if x['name'].startswith('test-')}
        require(all(done(c,k) for k in launched),'unresolved formal TEST attempt')
    queue=[x for x in work if not done(c,mode+'-'+unit(x))]
    while queue or c.active:
        c.tick()
        if not queue:
            c.drain()
            break
        if any(r['name'].startswith(mode+'-') and r['exit']==0 for r in c.jobs.values()) or not c.active:
            for gpu in DEVICES:
                if not queue:
                    break
                if len([k for k in c.active if c.jobs[k]['gpu']==gpu])>=3:
                    continue
                r=queue[0]
                if c.launch(mode+'-'+unit(r),['-m','scripts.chainmap_gp',mode,*map(str,r)],gpu=gpu,
                            stage='test' if for_test else 'ft'):
                    queue.pop(0)
                    if len(queue)==len(work)-1:
                        break
        time.sleep(5)
    if for_test:
        c.solo('recompute',['-m','scripts.chainmap_audit','recompute'])
    else:
        c.solo('seal',['-m','scripts.chainmap_audit','seal'])


def execute(c):
    require(not (OUT/'summary.json').exists(),'already completed')
    if c.stage=='train':
        training(c)
    else:
        downstream(c,c.stage)
