"""Full-cohort adapter and exact, unlabelled signed triangle query preparation."""
import os
from pathlib import Path
import time
import traceback
import numpy as np
from scipy.spatial import cKDTree

SCHEMA='ua3d-pcgr-query-r1'
COUNTS=dict(eea=368,egb=561,egc=3380,ei=370,eps=382,nc=382,xc=432)
MISSING=dict(eea=[],egb=list(range(553,560)),egc=[2894,*range(3226,3233)],ei=[],eps=[],nc=[],xc=[])

def closest_triangle(points,triangles):
    """Exact paired point/triangle distance: projected interior or three edges."""
    a,b,c=triangles.transpose(1,0,2)
    ab=b-a;ac=c-a;ap=points-a
    n=np.cross(ab,ac);n2=(n*n).sum(-1)
    if np.any(n2<=0):raise ValueError('degenerate full-mesh triangle')
    projected=points-n*((ap*n).sum(-1)/n2)[:,None]
    v=projected-a
    aa=(ab*ab).sum(-1);bb=(ab*ac).sum(-1);cc=(ac*ac).sum(-1)
    va=(v*ab).sum(-1);vc=(v*ac).sum(-1);den=aa*cc-bb*bb
    u=(cc*va-bb*vc)/den;w=(aa*vc-bb*va)/den
    inside=(u>=0)&(w>=0)&(u+w<=1)
    distance=np.full(len(points),np.inf)
    distance[inside]=np.linalg.norm(points[inside]-projected[inside],axis=-1)
    for x,y in ((a,b),(b,c),(c,a)):
        edge=y-x;t=np.clip(((points-x)*edge).sum(-1)/(edge*edge).sum(-1),0,1)
        distance=np.minimum(distance,np.linalg.norm(points-x-t[:,None]*edge,axis=-1))
    return distance

class TriangleDistance:
    """Conservative centre-sphere nearest search and two exact ray parity signs.

    Every triangle closer than the current bound has its centre within bound +
    the global maximum triangle radius. Projected centre spheres similarly
    retain every possible ray intersection. No vertex-distance approximation.
    Ambiguous edge rays are resolved by the complete oriented solid-angle sum.
    """
    def __init__(self,vertices,faces):
        self.vertices=np.asarray(vertices,np.float64);self.faces=np.asarray(faces,np.int64)
        if not np.isfinite(self.vertices).all() or self.faces.ndim!=2 or self.faces.shape[1]!=3:
            raise ValueError('mesh schema/finite')
        if self.faces.min()<0 or self.faces.max()>=len(self.vertices):raise ValueError('mesh index')
        directed=np.concatenate((self.faces[:,[0,1]],self.faces[:,[1,2]],self.faces[:,[2,0]]))
        edges=np.sort(directed,axis=1)
        _,inverse,count=np.unique(edges,axis=0,return_inverse=True,return_counts=True)
        orientation=np.bincount(inverse,weights=np.where(directed[:,0]<directed[:,1],1,-1))
        if np.any(count!=2) or np.any(orientation!=0):raise ValueError('NON_CLOSED_OR_ORIENTED_MESH')
        self.triangles=self.vertices[self.faces]
        cross=np.cross(self.triangles[:,1]-self.triangles[:,0],self.triangles[:,2]-self.triangles[:,0])
        self.area=np.linalg.norm(cross,axis=1)/2
        if np.any(self.area<=0) or not np.isfinite(self.area).all():raise ValueError('degenerate mesh face')
        self.normal=cross/(2*self.area[:,None])
        self.centres=self.triangles.mean(1)
        self.radius=np.linalg.norm(self.triangles-self.centres[:,None],axis=-1).max()
        self.tree=cKDTree(self.centres)
        self.rays=[]
        for direction in (np.array([1.,2**.5,3**.5]),np.array([5**.5,-1.,7**.5])):
            direction=direction/np.linalg.norm(direction)
            e=np.cross(direction,[0.,0.,1.]);e/=np.linalg.norm(e);f=np.cross(direction,e)
            basis=np.stack((direction,e,f),axis=1)
            tri=self.triangles@basis;centres=tri.mean(1)
            radius=np.linalg.norm(tri[:,:,1:]-centres[:,None,1:],axis=-1).max()
            self.rays.append((basis,tri,cKDTree(centres[:,1:]),radius))
        self.ambiguous_ray_points=0

    def winding(self,points):
        result=[]
        for point in points:
            total=0.
            for start in range(0,len(self.triangles),4096):
                tri=self.triangles[start:start+4096]-point
                a,b,c=tri.transpose(1,0,2);la=np.linalg.norm(a,axis=-1);lb=np.linalg.norm(b,axis=-1);lc=np.linalg.norm(c,axis=-1)
                numerator=(a*np.cross(b,c)).sum(-1)
                denominator=la*lb*lc+(a*b).sum(-1)*lc+(b*c).sum(-1)*la+(c*a).sum(-1)*lb
                total+=np.sum(2*np.arctan2(numerator,denominator))
            value=abs(total)/(4*np.pi)
            if min(abs(value),abs(value-1))>1e-6:raise ValueError('UNCERTAIN_MESH_WINDING')
            result.append(value>.5)
        return np.asarray(result,dtype=bool)

    def _ray(self,points,setup):
        basis,tri,tree,radius=setup;q=points@basis
        groups=tree.query_ball_point(q[:,1:],radius+1e-10,workers=1)
        sizes=np.asarray([len(x) for x in groups]);rows=np.repeat(np.arange(len(q)),sizes)
        if len(rows)==0:return np.zeros(len(q),bool),np.zeros(len(q),bool)
        ids=np.concatenate([np.asarray(x,np.int64) for x in groups if len(x)])
        a,b,c=tri[ids].transpose(1,0,2);v=b[:,1:]-a[:,1:];w=c[:,1:]-a[:,1:];p=q[rows,1:]-a[:,1:]
        det=v[:,0]*w[:,1]-v[:,1]*w[:,0]
        regular=np.abs(det)>1e-14
        u=np.zeros(len(det));t=np.zeros(len(det))
        u[regular]=(p[regular,0]*w[regular,1]-p[regular,1]*w[regular,0])/det[regular]
        t[regular]=(v[regular,0]*p[regular,1]-v[regular,1]*p[regular,0])/det[regular]
        valid=regular&(u>=-1e-10)&(t>=-1e-10)&(u+t<=1+1e-10)
        hit=a[:,0]+u*(b[:,0]-a[:,0])+t*(c[:,0]-a[:,0])-q[rows,0]
        crossing=valid&(hit>1e-10)
        ambiguous=valid&((np.minimum(np.minimum(abs(u),abs(t)),abs(1-u-t))<1e-9)|(abs(hit)<1e-9))
        counts=np.bincount(rows[crossing],minlength=len(q))
        suspect=np.bincount(rows[ambiguous],minlength=len(q))>0
        return counts%2==1,suspect

    def inside(self,points):
        points=np.asarray(points,np.float64)
        a,aa=self._ray(points,self.rays[0]);b,bb=self._ray(points,self.rays[1])
        suspect=aa|bb|(a!=b)
        if suspect.any():
            self.ambiguous_ray_points+=int(suspect.sum());a[suspect]=self.winding(points[suspect])
        return a

    def signed(self,points):
        points=np.asarray(points,np.float64);out=[]
        for start in range(0,len(points),256):
            q=points[start:start+256];_,index=self.tree.query(q,k=1,workers=1)
            bound=closest_triangle(q,self.triangles[index])
            groups=self.tree.query_ball_point(q,bound+self.radius+1e-10,workers=1)
            sizes=np.asarray([len(x) for x in groups]);rows=np.repeat(np.arange(len(q)),sizes)
            ids=np.concatenate([np.asarray(x,np.int64) for x in groups])
            distances=closest_triangle(q[rows],self.triangles[ids])
            nearest=np.full(len(q),np.inf);np.minimum.at(nearest,rows,distances)
            nearest[self.inside(q)]*=-1
            out.append(nearest)
        result=np.concatenate(out)
        if not np.isfinite(result).all():raise FloatingPointError('nonfinite triangle distance')
        return result

def categories(z):
    value=np.full(len(z),7,np.int64)
    for i,group in enumerate(([6],[7],[8],[16],[15],[9],[17,35,53])):value[np.isin(z,group)]=i
    return value

def fixed_fields(q,pos,radii,category):
    """Fixed independent teacher log density and boundary radial inputs."""
    density=[];boundary=[]
    for start in range(0,len(q),128):
        points=q[start:start+128];rho=np.zeros((len(points),8,3));edge=np.zeros_like(rho)
        for at in range(0,len(pos),64):
            radius=radii[at:at+64];dist=np.linalg.norm(points[:,None]-pos[None,at:at+64],axis=-1)
            g=np.exp(-.5*(dist[:,:,None]/(.5*radius[:,None]*np.array([.5,1.,2.])))**2)
            s=np.exp(-.5*((dist[:,:,None]-radius[:,None]-np.array([-1.,0.,1.]))/.5)**2)
            for c in range(8):
                rho[:,c]+=g[:,category[at:at+64]==c].sum(1)
                edge[:,c]+=s[:,category[at:at+64]==c].sum(1)
        density.append(np.log1p(rho).reshape(len(points),24));boundary.append(np.log1p(edge).reshape(len(points),24))
    return np.concatenate(density).astype(np.float32),np.concatenate(boundary).astype(np.float32)

def prepare_structure(item,output,surface,structure_root,radii,seed_index,deadline):
    from scripts.bootstrap_ua3d_pcgr_r1 import write,identity
    from src.dataset.ua3d_ph_r2 import StructureReader
    from src.dataset.mcl_ph_view import build_trimer_view,centre_mapping
    sid=item['id'];folder=Path(output)/sid;folder.mkdir(parents=True,exist_ok=False)
    started=time.time();write(folder/'process.json',dict(identity=identity(),started_unix=started,seed_index=seed_index,threads=1))
    reader=None
    try:
        if time.time()>=deadline:raise TimeoutError('preparation deadline')
        reader=StructureReader(structure_root);record=reader.get(item['key'])
        if record.final_geometry_status!='PASS':raise ValueError('source geometry unavailable')
        if record.normalized_smiles!=item['smiles']:raise ValueError('source normalized SMILES mismatch')
        view=build_trimer_view(record.trimer);center,_,_=centre_mapping(record.topology,record.trimer,view)
        pos=view.positions.numpy().astype(np.float64);z=view.z.numpy();ru=view.offset.numpy()
        if not np.all(z>1):raise ValueError('non-heavy physical atom')
        with np.load(Path(surface)/'structures'/sid/'geometry.npz',allow_pickle=False) as saved:
            for key,values in (('atom_pos',view.positions.numpy()),('atom_base',view.base_id.numpy()),('atom_ru',ru),('center',center.numpy())):
                if not np.array_equal(saved[key],values):raise ValueError('SURF real structure identity mismatch '+key)
            mesh=TriangleDistance(saved['vertices'],saved['faces'])
            vertex_owner=saved['vertex_owner'].copy()
            if not np.isin(vertex_owner,np.arange(len(pos))).all():raise ValueError('surface vertex owner')
        radius=np.asarray([radii[str(int(x))] for x in z]);cat=categories(z)
        bond=view.bond_ends.numpy();tensor=np.zeros((len(pos),3,3));degree=np.zeros(len(pos))
        for left,right in bond:
            u=pos[right]-pos[left];norm=np.linalg.norm(u)
            if norm<=0:raise ValueError('zero heavy covalent bond length')
            t=np.outer(u/norm,u/norm);tensor[left]+=t;tensor[right]+=t;degree[left]+=1;degree[right]+=1
        tensor/=np.maximum(degree,1)[:,None,None]
        chem=np.c_[np.eye(8)[cat],view.aromatic.numpy(),np.tanh(view.charge.numpy()),degree/4]
        # Child stream depends only on the frozen source registry index.
        rng=np.random.default_rng(np.random.SeedSequence(20261111,spawn_key=(seed_index,)))
        central=np.flatnonzero(ru==0)
        if not len(central):raise ValueError('no real central-RU heavy atoms')
        read_owner=np.r_[rng.choice(central,128),rng.integers(0,len(pos),128)]
        direction=rng.normal(size=(256,3));direction/=np.linalg.norm(direction,axis=-1)[:,None]
        qread=pos[read_owner]+direction*(rng.uniform(.5,2.,256)*radius[read_owner])[:,None]
        origin=pos.mean(0);domain_radius=np.max(np.linalg.norm(pos-origin,axis=-1)+radius)+3.
        candidates=0
        def pool(near_count,inside_count,outside_count):
            nonlocal candidates
            face=rng.choice(len(mesh.area),near_count,p=mesh.area/mesh.area.sum())
            a,b,c=mesh.triangles[face].transpose(1,0,2)
            uv=rng.uniform(size=(near_count,2));root=np.sqrt(uv[:,0])
            near=(1-root)[:,None]*a+(root*(1-uv[:,1]))[:,None]*b+(root*uv[:,1])[:,None]*c
            near+=mesh.normal[face]*rng.uniform(-.5,.5,near_count)[:,None]
            inside=[];outside=[];ni=no=0
            while ni<inside_count or no<outside_count:
                if time.time()>=deadline:raise TimeoutError('sphere rejection exceeds preparation deadline')
                direction=rng.normal(size=(2048,3));direction/=np.linalg.norm(direction,axis=-1)[:,None]
                q=origin+direction*(domain_radius*rng.uniform(size=2048)**(1/3))[:,None]
                candidates+=len(q);mask=mesh.inside(q)
                if ni<inside_count:
                    take=q[mask][:inside_count-ni];inside.append(take);ni+=len(take)
                if no<outside_count:
                    take=q[~mask][:outside_count-no];outside.append(take);no+=len(take)
            return np.concatenate((near,*inside,*outside)),np.r_[np.zeros(near_count,np.int8),np.ones(inside_count,np.int8),np.full(outside_count,2,np.int8)]
        qtrain,train_strata=pool(768,384,384);qval,val_strata=pool(256,128,128)
        q=np.concatenate((qread,qtrain,qval));distance=mesh.signed(q)
        teacher,boundary=fixed_fields(q,pos,radius,cat)
        # Owner/RU are provenance only. The network consumes no target strata.
        owner=cKDTree(pos).query(q,k=1,workers=1)[1]
        result=dict(schema=np.array(SCHEMA),pos=pos.astype(np.float32),z=z,radii=radius.astype(np.float32),
            category=cat,chem=chem.astype(np.float32),tensor=tensor.astype(np.float32),atom_ru=ru,center=center.numpy(),
            q=q.astype(np.float32),dstar=distance.astype(np.float32),teacher=teacher,boundary=boundary,
            owner=owner,query_ru=ru[owner],read_sampled_owner=read_owner,
            strata=np.r_[np.full(256,-1,np.int8),train_strata,val_strata],
            set_id=np.r_[np.zeros(256,np.int8),np.ones(1536,np.int8),np.full(512,2,np.int8)])
        if any(not np.isfinite(v).all() for v in result.values() if np.asarray(v).dtype.kind=='f'):
            raise FloatingPointError('nonfinite query cache')
        temp=folder/'query.tmp.npz';np.savez(temp,**result);os.replace(temp,folder/'query.npz')
        value=dict(status='COMPLETE',started_unix=started,ended_unix=time.time(),seconds=time.time()-started,
            source_geometry=str(Path(surface)/'structures'/sid/'geometry.npz'),key=item['key'],normalized_smiles=item['smiles'],
            seed=dict(entropy=20261111,spawn_key=[seed_index]),atoms=len(pos),faces=len(mesh.faces),queries=2304,
            sphere_candidates=candidates,ambiguous_ray_points=mesh.ambiguous_ray_points,
            distance='complete nearest triangle; two conservative exact ray parities; complete winding for ambiguous rays',
            labels_read=False,new_conformers=0,new_fp=0,new_mesh=0,bytes=(folder/'query.npz').stat().st_size)
        write(folder/'end.json',value);return value
    except BaseException:
        write(folder/'end.json',dict(status='FAILED',started_unix=started,ended_unix=time.time(),traceback=traceback.format_exc()))
        raise
    finally:
        if reader:reader.close()

def query_indices(training,epoch=1):
    if training:
        block=(epoch-1)%6
        return np.r_[np.arange(256),256+np.r_[np.arange(128*block,128*(block+1)),768+np.arange(64*block,64*(block+1)),1152+np.arange(64*block,64*(block+1))]]
    return np.r_[np.arange(256),1792+np.r_[np.arange(128),256+np.arange(64),384+np.arange(64)]]

# Training interfaces use the existing full-cohort materialized input cache.
def make_data(task,fold,source,split,cache,geometry,mapping,arm):
    import torch
    from functools import lru_cache
    from src.dataset import ua3m_paperfuse as raw
    class FullData(raw.Data):
        def __init__(self):
            super().__init__(task,fold,False,source,split,cache)
            self.epoch=1;self.training_queries=True;self.with_pcgr=arm!='B0_MATCH'
            self.geo_by_row={x['row']:x for x in mapping if x['task']==task}
        @lru_cache(maxsize=256)
        def geometry(self,sid):
            with np.load(Path(geometry)/sid/'query.npz',allow_pickle=False) as f:return {k:f[k].copy() for k in f.files}
        def __getitem__(self,i):
            x=super().__getitem__(i);x['row']=self.indices[i];x['sample_key']=self.keys[i]
            if self.with_pcgr and x['available']:
                info=self.geo_by_row[self.indices[i]]
                if info['key']!=self.keys[i] or info['smiles']!=self.smiles[i]:raise ValueError('PCGR row/key/SMILES')
                g=self.geometry(info['structure_id']);ids=query_indices(self.training_queries,self.epoch)
                x['pcgr']={k:torch.from_numpy(g[k].copy()) for k in ('pos','radii','category','chem','tensor')}
                x['pcgr'].update({k:torch.from_numpy(g[k][ids].copy()) for k in ('q','dstar','teacher','boundary','strata')})
                x['pcgr']['structure_id']=info['structure_id']
            else:x['pcgr']=None
            return x
    return FullData()

class PCGRBatch:
    def __init__(self,base,geometry,original_rows=None):self.base=base;self.geometry=geometry;self.original_rows=original_rows
    def __getattr__(self,name):return getattr(self.base,name)
    def to(self,device,non_blocking=False):
        import torch
        return PCGRBatch(self.base.to(device,non_blocking),[{k:v.to(device,non_blocking=non_blocking) if torch.is_tensor(v) else v for k,v in g.items()} if g is not None else None for g in self.geometry],self.original_rows)

def collate(samples):
    from src.dataset import ua3m_paperfuse as raw
    return PCGRBatch(raw.collate(samples),[x['pcgr'] for x in samples],[x['row'] for x in samples])

def loader(ds,indices,shuffle=False):
    import torch
    return torch.utils.data.DataLoader(torch.utils.data.Subset(ds,indices),batch_size=24,shuffle=shuffle,num_workers=0,drop_last=False,
        collate_fn=collate,generator=torch.Generator().manual_seed(42) if shuffle else None)
