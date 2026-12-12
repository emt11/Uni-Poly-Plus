"""Audit the filtration assumption on exactly the registered PT keys."""
from scripts.relative_inputs import (read,write,PT,SPSN,select,guard,lmdb,decode_template,
                                     sys,Path,np,torch)
from scipy.spatial.distance import pdist


def main(root):
    torch.set_num_threads(1)
    project = root.parents[2]
    rows = select(project, read(project/SPSN/'manifest.json')['record_sha256'])
    rows.sort(key=lambda x:x[1])
    events, max_length = [], []
    with lmdb.open(str(project/PT/'templates.lmdb'),readonly=True,create=False,lock=False,
                   readahead=False,max_readers=256) as env, env.begin() as t:
        for i,(key,row) in enumerate(rows):
            if i%32==0:
                guard(root,0)
            r = decode_template(t.get(bytes.fromhex(key)))
            if r['sample_key'].hex()!=key or int(r['source_row'])!=row:
                raise ValueError(key)
            pos = r['positions'].numpy().astype(np.float64)
            a,b = r['endpoint_a'].numpy(),r['endpoint_b'].numpy()
            if not np.isfinite(pos).all():
                raise ValueError(key)
            d = np.linalg.norm(pos[a]-pos[b],axis=1)
            j = int(np.argmax(d))
            m = float(pdist(pos[np.unique(np.r_[a,b])]).min())
            max_length.append(float(d[j]))
            if d[j]>2.5 or m<=0:
                ev = dict(key=key,row=row,max=float(d[j]),minimum=m,
                          pair=[int(r['clean'].bond_z_a[j]),int(r['clean'].bond_z_b[j])])
                events.append(ev)
                if len(events)<5:
                    print(ev)
    write(root/'bond_audit.json',dict(count=len(rows),events=events,
                                      quantiles=np.percentile(max_length,[0,50,95,99,100]).tolist()))
    print('events',len(events),'largest',max(max_length))


if __name__=='__main__':
    main(Path(sys.argv[1]))
