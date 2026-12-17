"""Thirty fixed configurations of one train-only interaction kernel."""
import torch

from scripts import order_response_kernel as order, response_gp as gp
from scripts.chainmap_kernel import ORIGINAL
from scripts.chainmap_topology import SINGLE_DIMS
from scripts.contactph_kernel import SLOTS, center, continuous, fit, predict
from scripts.tdrph_common import ARMS, FACTORIAL, PAIRS, require


def average(*items):
    return sum(items)/len(items)


def configurations(anchor,latent,t,w,h,s,controls):
    def mix(a,b,c,d):
        return .875*anchor+.125*average(a,b,c,d)
    arms = {}
    for arm in FACTORIAL:
        i,j,k,l = map(int,arm[1:])
        arms[arm] = mix(t[i],w[j],h[k],s[l])
    arms['K'] = .875*anchor+.125*latent
    for name,value in controls.items():
        fields = [t[0],w[0],h[0],s[0]]
        fields['TWHS'.index(name[0])] = value
        arms[name] = mix(*fields)
    require(tuple(arms)==ARMS,'arm matrix drift')
    return arms


def bank(arrays,latent,train,query,stats=None):
    base = dict(gp.covariances('D',arrays,latent,train,query))
    require(tuple(base)==ORIGINAL and (stats is not None or torch.equal(train,query)),'reference or query fit')
    c,r = arrays['contact'],arrays['tdrph']
    cross,old = order.additions(dict(sorted=c['sorted'],valid=arrays['valid']),train,query,base,
                                stats=None if stats is None else stats['order'])
    centers = dict(order=old)
    all_rows = torch.ones_like(arrays['valid'])
    def block(name,values,mask,raw=False):
        require(name not in centers,'repeated fitted scale')
        matrix = values if raw else continuous(values,mask,train,query)
        result,centers[name] = center(matrix,mask,train,query,None if stats is None else stats[name])
        return result
    projected = block('latent',base['latent'],all_rows,True)

    # Use the same two within-surface barcodes for a matched route comparison.
    def surface(name):
        return block(name,r[name],r['has_T'])
    ordinary,barcode,diag,full = [surface(k) for k in ('ordinary','barcode','diagonal','rank')]
    t = [average(ordinary,barcode,block('route'+str(i),r['route'][:,i],r['has_T'])) for i in (0,1)]
    negative = [average(*(surface(tag+'_'+k) for k in ('ordinary','barcode','route')))
                for tag in ('swapped','shifted')]
    controls = dict(TO=ordinary,TB=average(ordinary,barcode),TD=average(ordinary,barcode,diag),
                    TR=average(ordinary,barcode,full),TQ=negative[0],TX=negative[1])

    # W's published ordering starts with 4 edge fractions, 5 entry fractions,
    # 34 chemistry, 20 component statistics, then 6 path/fragment features.
    u = arrays['W']
    require(u.shape[1]==69,'chemical schema')
    path = torch.cat([u[:,:4],u[:,9:43],u[:,63:]],dim=1)
    controls['WP'] = block('path',path,all_rows)
    common = block('winding',u,all_rows)
    history = block('history',r['history'],all_rows)
    w = [average(common,history,block('joint'+str(i),r['joint'][:,i],all_rows)) for i in (0,1)]

    valid = c['has_ph']
    require(torch.equal(valid,arrays['hasH']) and torch.equal(valid,arrays['hasC0']),'conformer support')
    v = arrays['H']
    require(v.shape[1]==864 and SINGLE_DIMS==72,'PH layout')
    single = block('view',v[:,:SINGLE_DIMS],valid)
    overlap = block('overlap',v[:,SINGLE_DIMS:2*SINGLE_DIMS],valid)
    losses = block('loss',v[:,2*SINGLE_DIMS:],valid)
    controls.update(HV=single,HJ=average(single,overlap))
    h = [average(single,overlap,losses,*(block(k+str(i),c[k][:,i],valid) for k in ('same','cross')))
         for i in (0,1)]

    valid = c['has_surface']
    size = block('size',c['area'][:,:,0,1:5].flatten(1),valid)
    curve = block('curve',r['curve'],valid)
    terms = {}
    for k in ('area','normal','charge'):
        for i in (0,1):
            data = c[k][:,:,i]
            if k=='area':
                data = data[:,:,5:] # geometric size handled above
            terms[k,i] = average(*(block(f'{k}{i}-{j}',data[:,j],valid) for j in range(3)))
    s = [average(size,curve,terms['area',i],terms['normal',i],terms['charge',i]) for i in (0,1)]
    controls.update(SZ=size,SC=average(size,curve),SA=average(size,curve,terms['area',1]),
                    SN=average(size,curve,terms['area',1],terms['normal',1]))
    arms = configurations(cross['SORT_CROSS'],projected,t,w,h,s,controls)
    require((stats is None or stats.keys()==centers.keys()) and
            all(torch.isfinite(x).all() for x in (*base.values(),*arms.values())),'nonfinite kernel or drift')
    return base,arms,centers


def diagnostics(extra):
    data = {}
    for pair in PAIRS:
        a,b = pair.split('-')
        delta = extra[a]-extra[b]
        data[pair] = dict(changed_rows=int((delta.abs().amax(1)>1.e-10).sum()),
            relative=float(torch.linalg.vector_norm(delta)/torch.linalg.vector_norm(extra[b]).clamp_min(1.e-12)))
    return data
