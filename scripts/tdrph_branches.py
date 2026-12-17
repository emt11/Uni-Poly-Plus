"""Chemical decoration of a lifted component filtration and a geometry-only control."""
import numpy as np

from scripts import chainmap_topology as topo
from scripts.tdrph_common import require

# Five winding-entry indicators, then four levels of four component attributes.
POS = 5+4*4
CURVE_BINS = np.array([-np.inf,-1.,-.5,-.25,-.1,0.,.1,.25,.5,1.,np.inf])
BRANCH_SHAPES = dict(history=(POS,),joint=(2,POS*topo._CHEM_WIDTH),curve=(12,))


def profile(atoms,edges,backbone):
    """Each entry records an atom's branch size, local cycles, accretion and winding.

    Lifted finite branches have the same size after changing unit cell. For an
    infinite component use saturation 1, and remove the winding generator from
    the cycle density. For a finite component use size/(size+1).
    """
    n = len(atoms)
    require(n>0,'empty chemical graph')
    adjacency = [[] for _ in atoms]
    for a,b,d,c in edges:
        require(0<=a<n and 0<=b<n and int(d)==d and 1<=c<=4,'gain graph schema')
        adjacency[a].append(b)
        adjacency[b].append(a)
    distances = topo._distances(adjacency,backbone)
    decoration = np.zeros((n,topo._CHEM_WIDTH))
    for i,(number,aromatic,hybrid) in enumerate(atoms):
        position = min(distances[i],3) if distances[i]>=0 else 4
        labels = (topo._ELEMENT_INDEX.get(number,len(topo._ELEMENTS)),aromatic,hybrid,
                  position,5*aromatic+position)
        decoration[i,topo._CHEM_OFFSETS+labels] = 1.
    tau = np.full(n,5,dtype=np.int64)
    x = np.zeros((n,POS))
    previous = np.full(n,.5)
    for level in range(1,5):
        active = [e for e in edges if e[3]<=level]
        degree = np.bincount([i for edge in active for i in edge[:2]],minlength=n)
        j = 5+4*(level-1)
        for group,winds in topo._components(n,active):
            k = len(group)
            if winds:
                tau[group] = np.minimum(tau[group],level)
            local = int(degree[group].sum())//2-k+int(not winds)
            require(local>=0, 'invalid lifted cycle count')
            size = 1. if winds else k/(k+1.)
            x[group,j:j+3] = float(winds),size,local/k
            x[group,j+3] = size-previous[group]
            previous[group] = size
        require(np.min(x[:,j+3])>=0,'branch shrank under inclusion')
    x[np.arange(n),tau-1] = 1.
    marginal = x.mean(axis=0)
    independent = np.outer(marginal,decoration.mean(axis=0))
    joint = x.T@decoration/n
    return marginal,np.stack([independent.ravel(),joint.ravel()])


def enlarged(atoms,edges,backbone,copies):
    n = len(atoms)
    shifted = []
    for index in range(copies):
        for i,j,d,c in edges:
            turn,cell = divmod(index+d,copies)
            shifted.append((index*n+i,cell*n+j,turn,c))
    return atoms*copies,shifted,[index*n+i for index in range(copies) for i in backbone]


def winding(smiles,chain):
    atoms,edges,backbone = topo._periodic_chemistry(smiles)
    common,joint = profile(atoms,edges,backbone)
    require(np.array_equal(common[:5],chain['W'][4:9]) and
            np.allclose(joint[:,:5*topo._CHEM_WIDTH],np.stack([chain['W0'],chain['W1']]),
                        rtol=0.,atol=1.e-13),'historical winding identity')
    # A gauge change relabels individual atom lifts. Reversal negates all gains.
    gauge = [(a,b,d+a%3-b%3,c) for a,b,d,c in edges]
    reverse = [(a,b,-d,c) for a,b,d,c in edges]
    errors = {}
    for name,graph in [('recut',(atoms,gauge,backbone)),('reverse',(atoms,reverse,backbone)),
                       ('double',enlarged(atoms,edges,backbone,2)),('triple',enlarged(atoms,edges,backbone,3))]:
        other,switched = profile(*graph)
        errors[name] = float(max(np.abs(other-common).max(),np.abs(switched-joint).max()))
    require(max(errors.values())<1.e-11, 'chemical filtration invariance')
    return dict(history=common,joint=joint),dict(atoms=len(atoms),
        tau_constant=bool(np.count_nonzero(common[:5])==1),
        distinguishable=bool(np.max(np.abs(joint[1]-joint[0]))>1.e-12),errors=errors)


def curvature(mesh):
    """Area-weighted angular-defect density on the isolated central VDW mesh."""
    xyz,faces,area = (mesh[k] for k in ('xyz','faces','area'))
    require(np.all(area>0) and np.isfinite(area).all(), 'missing curvature support')
    angles = np.zeros(len(xyz))
    for j in range(3):
        p,q,r = np.roll(faces,j,axis=1).T
        a,b = xyz[q]-xyz[p],xyz[r]-xyz[p]
        theta = np.arctan2(np.linalg.norm(np.cross(a,b),axis=1),np.sum(a*b,axis=1))
        angles += np.bincount(p,weights=theta,minlength=len(xyz))
    deficit = 2*np.pi-angles
    characteristic = len(xyz)-len(mesh['edges'])+len(faces)
    require(abs(deficit.sum()-2*np.pi*characteristic)<1.e-6,'integrated curvature')
    bins = np.histogram(deficit/area,CURVE_BINS,weights=area)[0]
    out = np.r_[bins,np.maximum(deficit,0).sum(),np.minimum(deficit,0).sum()]/area.sum()
    require(np.isfinite(out).all() and abs(out[:-2].sum()-1)<1.e-10,'curvature distribution')
    return out
