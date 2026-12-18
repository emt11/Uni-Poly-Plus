"""Immutable inputs and fresh namespaces for REPEAT-POSE."""
from pathlib import Path
from scripts.chainmap_common import (ROOT, CACHE as C, OUT as R, DOWN, SPLIT, FT,
    read_json as read, require, write, append, digest, sha256, iso, host)

NAME = 'ua3d_repeat_pose/r1'
DATA, OUT, LOG = (ROOT / d / NAME for d in ('Data','results','logs'))
B = ROOT/'results/ua3d_contactph_20261217/r1'
BD = ROOT/'Data/ua3d_contactph_20261217/r1'
CONFIG = ROOT/'configs/repeat_pose_r1.json'
CFG = read(CONFIG)
PLAN = CFG['plan']
TASKS = CFG['tasks']
ARCHIVE = ROOT/'docs/research/2026-12-17'


def checked(path, expected):
    require(path.is_file() and not path.is_symlink() and sha256(path)==expected, str(path))
    return path


def endpoint(kind, seed):
    return R/'pretrain'/kind/str(seed)/('step10000.pt' if kind=='P' else 'deploy.pt')


def code():
    paths = [CONFIG, ROOT/'AGENTS.md'] + [p for d in ('scripts','src','tests')
        for p in (ROOT/d).rglob('*.py') if d!='tests' or p.name.startswith('test_repeat_pose')]
    return {str(p.relative_to(ROOT)):sha256(p) for p in sorted(paths)}


def preflight():
    import subprocess, sys, json, math, platform
    from importlib.metadata import version
    import numpy as np
    proof = subprocess.run([sys.executable,'-B',str(ARCHIVE/'verify.py')],capture_output=True,text=True)
    require(proof.returncode==0 and 'Verified 11,970 arm-folds, 57 configurations and 102 contrasts.' in proof.stdout,proof.stderr)
    checks = {}
    def check(p,h):
        checks[str(p.relative_to(ROOT))] = ('missing' if not p.is_file() else
            'mismatch' if p.is_symlink() or sha256(p)!=h else 'available')
    manifest = read(ARCHIVE/'manifest.json')
    for run in manifest['runs'].values():
        for f,h in run['local_sha256'].items():
            check(ROOT/run['local_dir']/f,h)
    reg = read(R/'registration.json')
    for f,h in {**reg['common'],**reg['source']}.items():
        check(ROOT/f,h)
    check(FT/'graphs.lmdb/data.mdb',read(FT/'metadata.json')['sha256'])
    for key,h in reg['endpoints'].items():
        kind,seed = key.split('-')
        p = endpoint(kind,seed)
        check(p,h)
        seal = read(p.parent/'sealed.json')
        require((seal['sha256'],seal['seed'],seal['kind'],seal['steps'])==(h,int(seed),kind,10000 if kind=='P' else 3072),key)
    meta = read(C/'features/manifest.json')
    for k in ['chains','geometry']:
        check(C/k/'manifest.json',meta['sources'][k])
    rows = read(C/'rows.json')
    roles = read(R/'inputs.json')['splits']
    require(rows==read(FT/'rows.json') and len({r['key'] for rs in rows.values() for r in rs})==3654,'rows')
    gp = read(B/'features.json')['matrix'] if checks.get(str((B/'features.json').relative_to(ROOT)))=='available' else {}
    counts = {}
    for t,n in zip(TASKS,CFG['n_rows']):
        check(C/'features'/f'{t}.npz',meta['matrix'][t])
        check(BD/f'{t}.npz',gp.get(t))
        ids = [r['key'] for r in rows[t]]
        with np.load(C/'features'/f'{t}.npz') as x:
            g,v,c0 = x['ground'],x['valid'],x['hasC0']
            require(len(ids)==n and ids==x['keys'].tolist() and c0.tolist()==[r['available'] for r in rows[t]]
                    and (v<=g).all() and (g<=c0).all(),'feature identity '+t)
            counts[t]=dict(n=n,missing=int((~c0).sum()),field_missing=int((g&~v).sum()))
            require(counts[t]['missing']=={'egb':7,'egc':8}.get(t,0) and counts[t]['field_missing']==(9 if t=='egc' else 0),t)
        splits = read(SPLIT/f'{t}.json')['folds']
        for f,fold in enumerate(splits):
            s=roles[f'{t}/{f}']
            require(all(s[k]==fold[k+'_indices'] for k in s) and sorted(sum(s.values(),[]))==list(range(n)),f'{t}/{f}')
        require(sorted(i for f in splits for i in f['test_indices'])==list(range(n)),t)
        with (DOWN/f'{t}.jsonl').open() as stream:
            for i,(r,line) in enumerate(zip(rows[t],stream,strict=True)):
                x=json.loads(line)
                require((x['task'],x['original_row'],x['sample_key'],x['normalized_smiles'],x['geometry_status']=='PASS')==
                        (r['task'],r['row'],r['key'],r['smiles'],r['available']) and i==r['row'] and
                        all(i in roles[f"{t}/{a['fold']}"][a['role']] for a in x['fold_membership']),f'{t}/{i}')
    steps=sum(70*math.ceil(len(s['train'])/24) for s in roles.values())*42
    require(steps==CFG['caps']['updates'],'step budget')
    bad={k:v for k,v in checks.items() if v!='available'}
    info=dict(plan=PLAN,utc=iso(),start=CFG['start_utc'],cwd=str(ROOT),head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        archive=proof.stdout,exit=proof.returncode,checks=checks,bad=bad,counts=counts,steps=steps,resources=host(),
        config=CFG,python=platform.python_version(),packages={k:version(k) for k in ['torch','numpy','scipy','scikit-learn','rdkit']})
    write(OUT/'preflight.json',info)
    print(counts,steps,bad)
    require(not [k for k in bad if 'contactph' not in k],str(bad))
