"""One constrained covariance slot shared across the twelve preregistered arms."""
import torch

from scripts import response_gp as gp
from scripts.chainmap_kernel import ORIGINAL, standardize
from scripts.order_response_kernel import order_similarity
from scripts.contactph_common import ARMS, PAIRS, SLOT, require

SLOTS = ORIGINAL+(SLOT,)


def center(matrix, good, train, query, frozen=None):
    """Double-center against valid training observations; never center the query batch."""
    left,right = good[query],good[train]
    require(good.dtype==torch.bool and right.sum()>=2 and matrix.dtype==torch.float64
            and matrix.shape==(len(query),len(train)), 'center inputs')
    row = matrix[:,right].mean(1)
    if frozen is None:
        require(torch.equal(train,query), 'fitting a center on queries')
        grand = row[right].mean()
        size = matrix.diagonal()[right].mean()-grand
        require(torch.isfinite(size) and size>=-1.e-9, 'invalid centered variance')
        # A valid but identically zero feature has zero training covariance.
        frozen = dict(column=row.cpu(), grand=float(grand), scale=max(.03,float(size)))
    column = frozen['column'].to(matrix.device)
    require(column.shape==train.shape and frozen['scale']>=.03, 'center identity')
    norm = (matrix-row[:,None]-column[None,:]+frozen['grand'])/frozen['scale']
    return norm.masked_fill(~(left[:,None]&right[None,:]),0.),frozen


def continuous(x, valid, train, query):
    x,n = standardize(x,valid,train)
    u,v = x[query],x[train]
    dot = u @ v.T
    d2 = (u.square().sum(1)[:,None] + v.square().sum(1)[None,:] - 2*dot).clamp_min(0.)
    size = n.clamp_min(1)
    return .45*dot/size + .55*torch.exp(-.5*d2/size)


def bank(arrays, latent, train, query, stats=None):
    base = dict(gp.covariances('D',arrays,latent,train,query))
    require(tuple(base)==ORIGINAL, 'reference kernel drift')
    # The heptamer contact block called charge is distinct from D's C0 charges.
    extra,centers = interventions(arrays['contact'],base,train,query,stats)
    return base,extra,centers


def interventions(arrays, base, train, query, stats=None):
    centers = {}
    def block(name, mat, mask):
        result,centers[name] = center(mat,mask,train,query,None if stats is None else stats[name])
        return result

    valid = arrays['valid']
    chems = block('sorted',order_similarity(arrays['sorted'],train,query),valid)
    chems = (chems+block('fp',base['fp'],valid))/2
    field = (block('response',base['response'],valid)+block('tensor',base['tensor'],valid))/2
    anchor = block('product',chems*field,valid)

    def kernel(name, x, ok):
        return block(name,continuous(x,ok,train,query),ok)

    # Surface data layout: row, crop, shuffled/real, descriptor.
    channels = ('area','normal','charge')
    long = {}
    for k in channels:
        mask = arrays['has_charge' if k=='charge' else 'has_surface']
        for i in range(3):
            for j in range(2):
                long[k,i,j] = kernel(f'{k}-{i}-{j}',arrays[k][:,i,j],mask)
    def surf(real, lengths=(0,1,2), fields=channels):
        return sum(long[k,i,real] for i in lengths for k in fields)/(len(fields)*len(lengths))
    control,actual = surf(0),surf(1)
    ph = {(k,i):kernel(f'{k}-{i}',arrays[k][:,i],arrays['has_ph'])
          for k in ('same','cross') for i in (0,1)}
    def mix(s, same, cross):
        return .875*anchor+.0625*s+.03125*(ph['same',same]+ph['cross',cross])
    arms = {'B':anchor,'C':mix(control,0,0),'S':mix(actual,0,0),
            'H':mix(control,1,1),'J':mix(actual,1,1)}
    for i,length in enumerate((3,5,7)):
        arms['L'+str(length)] = mix(surf(1,(i,)),1,1)
    arms.update(AREA=mix(surf(1,fields=channels[:1]),1,1),
                NORM=mix(surf(1,fields=channels[:2]),1,1),
                SAME=mix(actual,1,0), CROSS=mix(actual,0,1))
    require(tuple(arms)==ARMS and (stats is None or stats.keys()==centers.keys()) and
            all(torch.isfinite(m).all() for m in (*base.values(),*arms.values())), 'kernel inventory')
    return arms,centers


def diagnostics(extra):
    result = {}
    for pair in PAIRS:
        a,b = pair.split('-')
        diff = extra[a]-extra[b]
        result[pair] = dict(changed_rows=int((diff.abs().amax(1)>1.e-10).sum()),
            relative=float(torch.linalg.vector_norm(diff)/torch.linalg.vector_norm(extra[b]).clamp_min(1.e-12)))
    return result


def fit(base, extra, pilot, rhs):
    terms = {**base,SLOT:extra}
    require(tuple(terms)==SLOTS and len(pilot)==min(len(rhs),gp.PILOT), 'training pilot')
    subset = {k:x[pilot[:,None],pilot[None,:]] for k,x in terms.items()}
    solution = gp.amplitudes(subset,rhs[pilot].cpu().numpy())
    matrix = gp.combine(solution,terms.items())
    require(torch.allclose(matrix,matrix.T,rtol=1.e-10,atol=1.e-10),'asymmetric covariance')
    matrix.diagonal().add_(solution['noise'])
    chol = torch.linalg.cholesky(matrix)
    dual,u = torch.cholesky_solve(torch.stack([rhs,torch.ones_like(rhs)],1),chol).T
    offset = dual.sum()/u.sum()
    alpha = dual-offset*u
    estimate = matrix@alpha+offset
    require(alpha.sum().abs()<1.e-6 and torch.allclose(estimate,rhs,atol=1.e-7,rtol=1.e-7),
            'GP equation residual')
    return dict(**solution,alpha=alpha.cpu(),offset=float(offset),
                residual_max=float((estimate-rhs).abs().max()))


def predict(model,base,extra):
    matrix = gp.combine(model,{**base,SLOT:extra}.items())
    return matrix@model['alpha'].to(matrix.device) + model['offset']
