"""Pre-register neural comparisons and seal every BEST before the first TEST."""
import json
import math
import shutil
import sys
import time
from pathlib import Path

from scripts.add_response_common import (ROOT, OUT, LOG, PLAN, CACHE, SOURCE, SPLITS, TASKS, ROOTS,
    SCHEMA, PAIRS, HISTORICAL_BASE, digest, inventory, sha256, read_json, write, require, test_rows)
from scripts.add_response_controller import publish


def inputs(task):
    files = [CACHE/'rows.json', CACHE/'metadata.json', ROOT/SPLITS/f'{task}.json', ROOT/SOURCE/'direct_source.json']
    return {str(p.relative_to(ROOT)):sha256(p) for p in files}


def code():
    sources = ('scripts/add_response_writeback.py','scripts/add_response_fold.py','scripts/add_response_features.py','scripts/add_response_common.py',
               'scripts/add_response_manifest.py','src/modules/add_response.py','src/modules/add_response_fusion.py',
               'src/modules/compact_attention.py','src/dataset/balanced_finetune.py','src/modules/ua3d_base_opt_r6.py',
               'src/modules/ua3m_paperfuse.py','src/dataset/ua3d_base_scratch3_r1.py','src/dataset/ua3m_paperfuse.py')
    return {p:sha256(ROOT/p) for p in sources}



def verified_code(stage, reg, key=None):
    current=code()
    if stage=='p5':
        require(current==reg['code'],'P5 code changed')
        return current, set()
    revision=read_json(OUT/'writeback_r1b.json')
    old=reg['code']
    allowed={'scripts/add_response_manifest.py','scripts/add_response_fold.py','scripts/add_response_writeback.py'}
    require(stage=='p123' and sha256(OUT/'register_p123.json')==revision['registration']
            and revision['before']==old and revision['after']==current
            and {p for p in current.keys()|old.keys() if current.get(p)!=old.get(p)}==allowed,
            'unregistered changes in r1b')
    previous=set(revision['already_started'])
    require(previous < reg['units'].keys() and key not in previous,'cannot repeat a prior FT')
    return current,previous

def receipts(queue, expected):
    jobs = read_json(OUT/'jobs.json')
    require({v['key'] for v in jobs.values() if v['name']==queue} == set(expected), 'queue coverage')
    for key in expected:
        rec = jobs[queue+'/'+key]
        require(rec['exit']==0 and rec['started'] < rec['ended'] <= time.time(), f'incomplete {key}')
    return jobs


def schedule(stage, phase, units):
    queue = phase+'_'+stage
    jobs = []
    for key, entry in units.items():
        path = OUT/'entries'/queue/(key+'.json')
        path.parent.mkdir(parents=True,exist_ok=True)
        write(path,entry)
        jobs.append(dict(key=key,stage='ft' if phase=='fit' else 'test',devices=[entry['config']['physical_gpu']],
                         args=['scripts.add_response_fold',phase,key,str(path),digest(entry),str(OUT/phase/key)]))
    parent = 'register_' if phase=='fit' else 'freeze_'
    publish(queue,jobs,[parent+stage])


def register(stage):
    require(all((LOG/('cpu_'+x+'.exit')).read_text().strip()=='0' for x in ['core','fusion']), 'CPU checks')
    configs = inventory(stage)
    require(len(configs)==(1680 if stage=='p123' else 1190),'neural experiment count')
    rows = read_json(CACHE/'rows.json')
    manifest = OUT/'features/manifest.json'
    require(read_json(manifest)['code']==sha256(ROOT/'scripts/add_response_features.py'),'features changed')
    hashes, checks, contracts, units = {},set(),{},{}
    def file_sha(path):
        if path not in hashes:
            hashes[path] = sha256(Path(path))
        return hashes[path]
    for task in TASKS:
        contracts[task] = inputs(task)
        require(len({x['smiles'] for x in rows[task]})==len(rows[task]),'nonunique identity')
        parts = [i for f in range(5) for i in test_rows(task,f)]
        require(sorted(parts)==list(range(len(rows[task]))),'nonexhaustive outer split')
    for key,cfg in configs.items():
        path = Path(cfg['pt'])
        if path not in checks:
            receipt = read_json(path.with_name('consumption.json'))
            require(receipt['status']=='COMPLETE' and receipt['completed_updates']==10000, 'PT budget mismatch')
            if stage=='p5':
                require(receipt['endpoint']['sha256']==file_sha(path), 'new endpoint not sealed')
            checks.add(path)
        units[key] = dict(config=cfg, pt_sha=file_sha(path), head_sha=file_sha(cfg['head']),
            scaler_sha=file_sha(cfg['scaler']),features_sha=file_sha(manifest), inputs=contracts[cfg['task']])
    snapshot = OUT/'implementation'/stage
    hashes_code = code()
    for file,h in hashes_code.items():
        dst = snapshot/file
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/file,dst)
        require(sha256(dst)==h,'source changed at registration')
    manifest = dict(plan=PLAN,stage=stage,time=time.time(),code=hashes_code,units=units,
                    pairs=PAIRS if stage=='p123' else ['A30-A50','GD-A30','KD-A30','KD-GD'],
                    historical_base=HISTORICAL_BASE, target=.810, performance_delta=.010, retention_delta=.003)
    write(OUT/f'register_{stage}.json',manifest)
    schedule(stage,'fit',units)
    print(stage,'registered',len(units))


def earliest(history):
    require([r['epoch'] for r in history]==list(range(1,71)) and
            all(math.isfinite(r['metrics']['rmse']) and r['stage']==('head' if r['epoch']<=10 else 'joint')
                for r in history), 'invalid epoch history')
    return min(history,key=lambda r:r['metrics']['rmse'])


def freeze(stage):
    source = OUT/f'register_{stage}.json'
    reg = read_json(source)
    current,previous=verified_code(stage,reg)
    require({k:v['config'] for k,v in reg['units'].items()}==inventory(stage),
            'registration changed')
    jobs = receipts('fit_'+stage,reg['units'])
    cache = read_json(CACHE/'rows.json')
    check = {t:inputs(t) for t in TASKS}
    units = {}
    for key,entry in reg['units'].items():
        cfg = entry['config']
        task,f = cfg['task'],cfg['fold']
        folder = OUT/'fit'/key
        best = read_json(folder/'best.json')
        state = read_json(folder/'consumption.json')
        log = [json.loads(x) for x in (folder/'history.jsonl').read_text().splitlines()]
        selected = earliest(log)
        ids = read_json(ROOT/SPLITS/f'{task}.json')['folds'][f]
        ntrain,nval = len(ids['train_indices']),len(ids['validation_indices'])
        rt = jobs['fit_'+stage+'/'+key]
        require(state.get('revision','r1')==('r1' if key in previous else 'r1b'),'FT writer revision '+key)
        require(state['complete'] and state['epochs']==70 and state['test_rows']==0 and state['pid']==rt['pid']
                and rt['started'] <= state['started'] < state['ended'] <= rt['ended']
                and state['attempted']==state['completed']==70*math.ceil(ntrain/24)
                and state['validation_rows']==70*nval and state['train_rows']==70*ntrain, 'FT accounting '+key)
        require(best['epoch']==selected['epoch'] and best['validation']==selected['metrics']
                and best['config']==cfg and best['schema']==SCHEMA and best['estimator']=='BEST'
                and best['scaler']==read_json(Path(cfg['scaler'])) and check[task]==entry['inputs'],
                'fold selection '+key)
        ix = sorted(ids['test_indices'])
        rows = [cache[task][i] for i in ix]
        units[key] = dict(**entry,best=str(folder/'best.pt'),sha256=sha256(folder/'best.pt'),
                          scaler=best['scaler'],epoch=best['epoch'],indices=ix,keys=[x['key'] for x in rows],
                          identity=digest(rows))
    now = time.time()
    for entry in units.values():
        entry['frozen_at']=now
    frozen = OUT/f'frozen_{stage}.json'
    write(frozen,dict(time=now,stage=stage,registration=sha256(source),units=units))
    write(OUT/f'seal_{stage}.json',dict(sha256=sha256(frozen),time=now,code=current,
                                      units={k:digest(v) for k,v in units.items()}))
    schedule(stage,'test',units)
    print('sealed',stage,len(units),now)


def cpu(name,module,args,after=()):
    publish(name,[dict(key='main',stage='cpu',devices=[],args=[module,*args])],after)


def submit(stage):
    require(stage in ('p123','p5'),'unknown stage')
    cpu('register_'+stage,'scripts.add_response_manifest',['register',stage],
        ['pt_add'] if stage=='p5' else [])
    cpu('freeze_'+stage,'scripts.add_response_manifest',['freeze',stage],['fit_'+stage])


if __name__ == '__main__':
    {'submit':submit,'register':register,'freeze':freeze}[sys.argv[1]](sys.argv[2])
