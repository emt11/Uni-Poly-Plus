"""Verify sealed inputs once on resumption from the user pause. CPU only."""
import os
from scripts.chainmap_common import (CACHE, OUT, FT, PT, PLAN, ROOT, TASKS, iso,
    protected, read_json, require, sha256, write)


def main():
    protected()
    require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU verification only')
    prep=read_json(OUT/'prepare.json')
    checks={}

    def verify(path,expected):
        require(path.resolve()==path and path.is_file() and sha256(path)==expected,'input changed '+str(path))
        checks[str(path.relative_to(ROOT))]=expected
        print(iso(),path.name,expected,flush=True)

    require(prep['plan']==PLAN,'invalid preparation')
    for key,path in [('pt',PT/'chainmap.json'),('down',FT/'metadata.json'),
                     ('inputs',OUT/'inputs.json'),('rows',CACHE/'rows.json')]:
        verify(path,prep[key])
    for name,digest in read_json(PT/'chainmap.json')['sha256'].items():
        verify(PT/name,digest)
    verify(FT/'graphs.lmdb/data.mdb',read_json(FT/'metadata.json')['sha256'])
    require(read_json(FT/'rows.json')==read_json(CACHE/'rows.json'),'graph row identity')
    order=read_json(CACHE/'order/manifest.json')
    require(order['pt']==prep['pt'] and order['rows']==32768 and order['overlap']==0,'O input')
    verify(CACHE/'order/pt.npz',order['sha256'])
    d=CACHE/'features'
    verify(d/'manifest.json',read_json(OUT/'features.json')['manifest'])
    features=read_json(d/'manifest.json')
    verify(d/'diagnostics.json',features['diagnostics'])
    require(set(features['matrix'])==set(TASKS) and features['rows']==prep['rows'],'feature identity')
    for k,h in features['matrix'].items():
        verify(d/(k+'.npz'),h)
    for k,h in features['sources'].items():
        verify(CACHE/k/'manifest.json',h)
    for k,h in read_json(OUT/'inputs.json')['files'].items():
        verify(ROOT/k,h)
    write(OUT/'resume-inputs.json',dict(plan=PLAN,utc=iso(),files=checks,order=sha256(CACHE/'order/manifest.json')))


if __name__=='__main__':
    main()
