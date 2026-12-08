"""Two-repeat cells regularized by independently generated local distance geometry.

The four-repeat ETKDG initializer supplies local distance restraints and atom identity.
OPEN retains its central two repeats. A/B solve in a cell with translation/screw
boundary conditions. No dataset, labels or stored Trimer coordinates are read.
"""
from collections import deque
import zlib

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from src.dataset.glt_bond_chemistry import bond_type_index
from src.dataset.graph_data import build_periodic_multimer_mol


SCHEMA = "isolated_chain_cell_v1"
ARMS = ("OPEN", "A", "B")
EPS = 1e-8


class GeometryUnavailable(Exception):
    """A defined chemical/conformational limitation, preserved in the manifest."""


def _initial(smiles):
    mol, meta = build_periodic_multimer_mol(smiles, 4, close_periodic=False)
    if len(Chem.GetMolFrags(mol)) != 1:
        raise GeometryUnavailable("disconnected_repeat_unit")
    if any(a.GetAtomicNum() <= 1 for a in mol.GetAtoms()):
        raise GeometryUnavailable("nonheavy_explicit_repeat_atom")
    canonical = Chem.MolToSmiles(Chem.MolFromSmiles(smiles), isomericSmiles=True)
    seed = zlib.crc32(canonical.encode()) & 0x7fffffff
    mol_h = Chem.AddHs(mol)
    for random_coords in (False, True):
        p = AllChem.ETKDGv3()
        p.randomSeed = seed
        p.maxIterations = 8
        p.numThreads = 1
        p.enforceChirality = True
        p.useRandomCoords = random_coords
        if AllChem.EmbedMolecule(mol_h, p) >= 0:
            break
    else:
        raise GeometryUnavailable("ETKDGv3_no_conformer")
    xyz = mol_h.GetConformer().GetPositions()[:mol.GetNumAtoms()].copy()
    if not np.isfinite(xyz).all():
        raise FloatingPointError("nonfinite ETKDG initialization")
    return mol, meta, xyz


def _topology(mol, n):
    count = 2*n
    edges, types, rigid = [], [], []
    for b in mol.GetBonds():
        i,j = sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
        if n <= i < 3*n:
            edges.append((i-n, (j-n) % count, (j-n)//count))
            types.append(bond_type_index(b))
            rigid.append(b.IsInRing() or b.GetIsConjugated() or b.GetBondTypeAsDouble() > 1.)
    if sum(e[2] for e in edges) != 1:
        raise ValueError("expected precisely one inter-cell bond in a linear two-repeat cell")
    return np.array(edges, np.int64), np.array(types, np.int64), np.array(rigid, bool)


def _graph(count, edges):
    adj = [[] for _ in range(count)]
    for e,(i,j,s) in enumerate(edges):
        adj[i].append((int(j),int(s),e))
        adj[j].append((int(i),-int(s),e))
    return adj


def _constraints(xyz, n, edges):
    # Every unique image pair at chemical distance 1..3, independent of RU cut.
    count = 2*n
    pairs, target, weight, hop = [], [], [], []
    adj = _graph(count, edges)
    for i in range(count):
        seen = {(i,0)}
        todo = deque([(i,0,0)])
        while todo:
            j,s,d = todo.popleft()
            if d and (s > 0 or (s == 0 and j > i)):
                # Prefer central observations of the chemically identical lifted pair.
                obs = []
                for a in range(i % n,len(xyz),n):
                    b = a+j-i+s*count
                    if 0 <= b < len(xyz):
                        obs.append((int((a-n) % count != i), abs((a+b)/2-(len(xyz)-1)/2),
                                    np.linalg.norm(xyz[a]-xyz[b])))
                if not obs:
                    raise ValueError("four repeats did not cover three-bond constraint")
                pairs.append((i,j,s))
                target.append(min(obs)[2])
                weight.append((0.,72.,18.,2.)[d])
                hop.append(d)
            if d == 3:
                continue
            for k,ds,_ in adj[j]:
                node = (k,s+ds)
                if node not in seen:
                    seen.add(node)
                    todo.append((*node,d+1))
    return np.asarray(pairs,np.int64), np.array(target), np.array(weight), np.array(hop)


def _turn(points, phi):
    """Right-handed z rotation, row-vector storage."""
    c,s = np.cos(phi),np.sin(phi)
    out = np.empty_like(points)
    out[...,0] = c*points[...,0]-s*points[...,1]
    out[...,1] = s*points[...,0]+c*points[...,1]
    out[...,2] = points[...,2]
    return out


def _image(x, j, s, theta, rise):
    v = _turn(x[j],theta*s)
    v[...,2] += rise*s
    return v


def _start(xyz, n, screw):
    x1,x2 = xyz[:2*n],xyz[2*n:]
    c1,c2 = x1.mean(0),x2.mean(0)
    d = c2-c1
    theta = 0.
    origin = (c1+c2)/2
    if screw and np.linalg.matrix_rank(x1-c1) >= 2:
        u,_,vt = np.linalg.svd((x1-c1).T@(x2-c2))
        proper = np.eye(3)
        proper[-1,-1] = np.linalg.det(vt.T@u.T)
        rotation = vt.T@proper@u.T
        vec = Rotation.from_matrix(rotation).as_rotvec()
        theta = np.linalg.norm(vec)
        if theta > 0.05:
            axis = vec/theta
            if axis@d < 0:
                axis,theta = -axis,-theta
            t = c2-rotation@c1
            origin = np.linalg.lstsq(np.vstack([np.eye(3)-rotation,axis]),
                        np.r_[t-(t@axis)*axis, origin@axis],rcond=None)[0]
        else:
            theta = 0.
    if theta == 0.:
        norm = np.linalg.norm(d)
        if norm < EPS:
            raise GeometryUnavailable("degenerate_cell_axis")
        axis = d/norm
    v = np.eye(3)[np.argmin(abs(axis))]
    u = np.cross(v,axis)
    u /= np.linalg.norm(u)
    basis = np.column_stack((u,np.cross(axis,u),axis))
    x = (xyz[n:3*n]-origin)@basis
    return x,theta,max(0.8,float(d@axis))


def _contacts(x, theta, rise, radii, excluded):
    # Rotation about z preserves axial coordinates, bounding *all* interacting images.
    cutoff = 1.36*radii.max()
    n = len(x)
    max_image = int(np.floor((np.ptp(x[:,2])+cutoff)/rise))
    tree = cKDTree(x)
    out = []
    for shift in range(max_image+1):
        other = x if shift == 0 else _image(x,np.arange(n),shift,theta,rise)
        observed = tree.sparse_distance_matrix(cKDTree(other),cutoff,output_type="coo_matrix")
        i,j = observed.row,observed.col
        mask = (i < j) if shift == 0 else np.ones(len(i),bool)
        keys = shift*n*n+i.astype(np.int64)*n+j
        mask &= ~np.isin(keys,excluded,assume_unique=False)
        limit = .68*(radii[i]+radii[j])
        mask &= observed.data < limit
        if mask.any():
            ii,jj=i[mask],j[mask]
            out.append(np.column_stack((ii,jj,np.full(len(ii),shift))))
    return np.concatenate(out).astype(np.int64) if out else np.empty((0,3),np.int64)


def _fit(xyz, n, constraints, radii, screw):
    pairs,lengths,weights,hops = constraints
    x,theta,rise = _start(xyz,n,screw)
    na = len(x)
    excluded = pairs[:,2]*na*na+pairs[:,0]*na+pairs[:,1]
    def objective(v):
        x = v[:-2].reshape(na,3)
        theta,rise = v[-2:]
        close = _contacts(x,theta,rise,radii,excluded)
        if len(close):
            p = np.concatenate((pairs,close))
            target = np.r_[lengths,.68*(radii[close[:,0]]+radii[close[:,1]])]
            weight = np.r_[weights,np.full(len(close),24.)]
        else:
            p,target,weight = pairs,lengths,weights
        i,j,s = p.T
        dest = _image(x,j,s,theta,rise)
        delta = dest-x[i]
        length = np.linalg.norm(delta,axis=1)
        err = length-target
        g = (weight*err/np.maximum(length,EPS))[:,None]*delta
        inv = _turn(g,-s*theta)
        grad = np.stack([np.bincount(j,weights=inv[:,k],minlength=na)
                         -np.bincount(i,weights=g[:,k],minlength=na) for k in range(3)],axis=1)
        dphi = np.sum(s*(-g[:,0]*dest[:,1]+g[:,1]*dest[:,0]))
        dh = np.dot(s,g[:,2])
        return .5*np.dot(weight*err,err),np.r_[grad.ravel(),dphi,dh]
    bounds = [(None,None)]*(3*na) + [((None,None) if screw else (0.,0.)),(.7,None)]
    result = minimize(objective,np.r_[x.ravel(),theta,rise],method="L-BFGS-B",jac=True,
                      bounds=bounds,options=dict(maxiter=140,ftol=1e-9,gtol=1e-4))
    if not np.isfinite(result.x).all() or not np.isfinite(result.fun):
        raise FloatingPointError("nonfinite cell optimization")
    if not result.success and result.status != 1:
        raise GeometryUnavailable(f"optimizer_{result.status}")
    x = result.x[:-2].reshape(na,3)
    theta,rise = result.x[-2:]
    i,j,s=pairs.T
    error=abs(np.linalg.norm(_image(x,j,s,theta,rise)-x[i],axis=1)-lengths)
    if np.max(error[hops==1]) > .24 or np.max(error[hops==2],initial=0.) > .55:
        raise GeometryUnavailable("strained_local_bond_geometry")
    close = _contacts(x,theta,rise,radii,excluded)
    if len(close):
        i,j,s=close.T
        if np.any(np.linalg.norm(_image(x,j,s,theta,rise)-x[i],axis=1)<.51*(radii[i]+radii[j])):
            raise GeometryUnavailable("nonbonded_image_overlap")
    return x,theta,rise,dict(iterations=int(result.nit),objective=float(result.fun),
               converged=bool(result.success),maximum_bond_error=float(np.max(error[hops==1])))


def _stereo(mol, xyz, n):
    # Audit actual source-declared stereo on the two interior units. Flanking
    # atoms implement real neighbors for stereo crossing the cell boundary.
    expected_tags = {a.GetIdx():a.GetChiralTag() for a in mol.GetAtoms()
                     if n<=a.GetIdx()<3*n and a.GetChiralTag() in
                     (Chem.ChiralType.CHI_TETRAHEDRAL_CW,Chem.ChiralType.CHI_TETRAHEDRAL_CCW)}
    if expected_tags:
        observed = Chem.Mol(mol)
        observed.RemoveAllConformers()
        conf = Chem.Conformer(len(xyz))
        for i,pos in enumerate(xyz):
            conf.SetAtomPosition(i,pos)
        observed.AddConformer(conf)
        Chem.AssignAtomChiralTagsFromStructure(observed,replaceExistingTags=True)
        if any(observed.GetAtomWithIdx(i).GetChiralTag()!=v for i,v in expected_tags.items()):
            raise GeometryUnavailable("tetrahedral_stereo_mismatch")
    for b in mol.GetBonds():
        i,j = b.GetBeginAtomIdx(),b.GetEndAtomIdx()
        if not (n<=i<3*n or n<=j<3*n):
            continue
        stereo = b.GetStereo()
        if stereo not in (Chem.BondStereo.STEREOE,Chem.BondStereo.STEREOZ,
                          Chem.BondStereo.STEREOCIS,Chem.BondStereo.STEREOTRANS):
            continue
        u,v = b.GetStereoAtoms()
        axis = xyz[j]-xyz[i]
        axis /= np.linalg.norm(axis)
        left,right=xyz[u]-xyz[i],xyz[v]-xyz[j]
        dot = (left-(left@axis)*axis)@(right-(right@axis)*axis)
        if (dot if stereo in (Chem.BondStereo.STEREOCIS,Chem.BondStereo.STEREOZ) else -dot)<=1e-7:
            raise GeometryUnavailable("double_bond_stereo_mismatch")


def _paths(count, edges, rigid):
    # Fix the central bond, extend two non-retracing bonds on each side. Use
    # every simple lifted path satisfying the same endpoint rigidity criterion.
    adj = _graph(count,edges)
    paths,owners = [],[]
    for e,(i,j,s) in enumerate(edges):
        a,b = (int(i),0),(int(j),int(s))
        def extend(start,blocked):
            v,q=start
            for w,d1,e1 in adj[v]:
                wq=(w,q+d1)
                if wq==blocked:
                    continue
                for u,d2,e2 in adj[w]:
                    uq=(u,wq[1]+d2)
                    if uq not in (start,blocked) and (rigid[e1] or rigid[e2]):
                        yield (wq,uq)
        left,right = list(extend(a,b)),list(extend(b,a))
        for l1,l0 in left:
            for r1,r2 in right:
                path=(l0,l1,a,b,r1,r2)
                if len(set(path))==6:
                    paths.append(path)
                    owners.append(e)
    return np.asarray(paths,dtype=np.int64).reshape(-1,6,2),np.asarray(owners,np.int64)


def _orient(x, theta, rise, path_data, n_edges):
    paths,owners=path_data
    tor = np.zeros((n_edges,2),np.float32)
    tr = np.zeros_like(tor)
    if not len(paths):
        return tor,tr
    pts = _image(x,paths[:,:,0],paths[:,:,1],theta,rise)
    d = np.diff(pts,axis=1)
    norm = np.linalg.norm(d,axis=-1)
    if (norm<EPS).any():
        raise GeometryUnavailable("zero_bond_in_direction_path")
    tangent = d/norm[:,:,None]
    normal = np.cross(tangent[:,:-1],tangent[:,1:])
    size = np.linalg.norm(normal,axis=-1)
    valid = (size>1e-4).all(axis=1)
    if not valid.any():
        return tor,tr
    tangent = tangent[valid]
    normals = normal[valid]/size[valid,:,None]
    dphi = np.mean(np.square(np.sum(normals[:,1:]*normals[:,:-1],axis=-1)),axis=1)
    transported = normals[:,0].copy()
    for j in (1,2):
        a,b = tangent[:,j],tangent[:,j+1]
        v = np.cross(a,b)
        # Rodrigues' minimal tangent-to-tangent rotation.
        transported += np.cross(v,transported)+np.cross(v,np.cross(v,transported))/(1+np.sum(a*b,1))[:,None]
    pt = np.square(np.sum(transported*normals[:,-1],axis=1))
    if np.any(pt>1+1e-6) or not np.isfinite(pt).all():
        raise FloatingPointError("invalid transported frame")
    total = np.bincount(owners,minlength=n_edges)
    obs = np.bincount(owners[valid],minlength=n_edges)
    for out,values in ((tor,dphi),(tr,np.minimum(pt,1.))):
        out[:,0] = np.bincount(owners[valid],weights=values,minlength=n_edges)/np.maximum(obs,1)
        out[:,1] = obs/np.maximum(total,1)
    return tor,tr


def _record(smiles, x, theta, rise, z, edges, types, path_data, base, diag):
    torsion,transport = _orient(x,theta,rise,path_data,len(edges))
    rotation = _turn(np.eye(3),theta).T
    return dict(schema=SCHEMA,smiles=smiles,geometry_valid=True,reason="",xyz=x.astype(np.float32),
                atomic_number=z.copy(),bonds=edges.copy(),bond_type=types.copy(),base_atom=base.copy(),
                rotation=rotation.astype(np.float32),translation=np.array([0.,0.,rise],np.float32),
                torsion=torsion,transport=transport,diagnostics=diag)


def generate_cells(smiles):
    """Generate OPEN/A/B heavy-atom records. Expected geometry failures carry reasons."""
    def unavailable(reason):
        return dict(schema=SCHEMA,smiles=smiles,geometry_valid=False,reason=str(reason))
    try:
        mol,meta,xyz=_initial(smiles)
    except GeometryUnavailable as error:
        return {arm:unavailable(error) for arm in ARMS}
    n=meta["base_atom_count"]
    if mol.GetNumAtoms()!=4*n or n<=0:
        raise ValueError("unexpected initializer identity")
    positions=xyz[n:3*n]
    z=np.array([a.GetAtomicNum() for a in mol.GetAtoms()][n:3*n],np.int64)
    base=np.tile(np.arange(n),2)
    edges,types,rigid=_topology(mol,n)
    constraints=_constraints(xyz,n,edges)
    radii=np.array([Chem.GetPeriodicTable().GetRvdw(int(v)) for v in z])
    results={}
    try:
        _stereo(mol,xyz,n)
        use=edges[:,2]==0
        results["OPEN"]=_record(smiles,positions,0.,0.,z,edges[use],types[use],
                _paths(len(z),edges[use],rigid[use]),base,dict(initializer="ETKDGv3-central-open-tetramer"))
    except GeometryUnavailable as error:
        return {arm:unavailable(error) for arm in ARMS}
    paths=_paths(len(z),edges,rigid)
    for arm in ("A","B"):
        try:
            x,theta,rise,diag=_fit(xyz,n,constraints,radii,screw=arm=="B")
            physical=np.arange(4*n)-n
            reconstructed=_image(x,physical%(2*n),physical//(2*n),theta,rise)
            _stereo(mol,reconstructed,n)
            results[arm]=_record(smiles,x,theta,rise,z,edges,types,paths,base,diag)
        except GeometryUnavailable as error:
            results[arm]=unavailable(error)
    return results
