"""Rebuilt frozen inputs and bounded deterministic PT/FT dataset adapters."""
import json
import os
import time
import traceback
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.spatial import cKDTree
import torch
import lmdb
from torch_geometric.data import Data as GraphData
from src.dataset import ua3m_paperfuse as raw
from src.dataset.ua2d_fast_pretrain import encode,decode_template,build_template
from src.dataset.ua3d_ph_r2 import StructureReader
from src.dataset.ua3d_pcgr_r1 import TriangleDistance,categories,fixed_fields,query_indices,PCGRBatch,collate,loader,COUNTS,MISSING
from src.dataset.ua2d_a020_fp_fusion import source_rows
from scripts.finetune_mcl_ph import compact_train_validation_indices

PLAN='UA3D-PCGR-RECOVER-20261111-01'
SCHEMA='ua3d-pcgr-query-r1'
_READER=None;_FP=None;_COUNTERS=None;_READS=0

class UnlabelledReader(StructureReader):
    def __init__(self,root):
        self.root=Path(root);meta=json.loads((self.root/'direct_source.json').read_text())
        if meta.get('conclusion')!='PASS' or meta.get('coordinate_generation_calls')!=0 or not (self.root/'.frozen').exists():raise ValueError('frozen direct source')
        self.env=lmdb.open(str(self.root/'data.lmdb'),readonly=True,lock=False,readahead=False,max_readers=128)

def build_initializer(root,counters):
    global _READER,_FP,_COUNTERS,_READS
    from src.training.xc_kernel import generator
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    _READER=UnlabelledReader(root);_FP=generator();_COUNTERS=counters;_READS=0

def build_chunk(entries,kind):
    global _READS,_READER
    from src.dataset.glt_dual import build_glt_2d_sample,build_dual_sample
    from src.training.xc_kernel import fingerprint
    result=[]
    for entry in entries:
        with _COUNTERS.get_lock():_COUNTERS[0]+=1;_COUNTERS[1]+=1
        if _READS and _READS%512==0:
            root=_READER.root;_READER.close();_READER=UnlabelledReader(root)
        record=_READER.get(entry['key']);_READS+=1
        if record.normalized_smiles!=entry['smiles'] or (record.final_geometry_status=='PASS')!=entry['available']:raise ValueError('frozen key/SMILES/geometry mismatch')
        fp,_=fingerprint(entry['smiles'],_FP);bits=np.packbits(np.asarray(list(fp),np.uint8),bitorder='little')
        if kind=='pt':
            if not entry['available']:raise ValueError('PT missing geometry')
            item=build_template(record.topology,record.trimer,record.normalized_smiles,record.static)
            if not item['clean'].geometry_valid:raise ValueError('PT PASS tensor geometry mismatch')
            item.update(sample_key=bytes.fromhex(entry['key']),fp_bits=torch.from_numpy(bits.copy()),source_row=entry['source_index'])
        else:
            graph=build_glt_2d_sample(record.topology,record.normalized_smiles,static=record.static)
            geometry=build_dual_sample(record.topology,record.trimer,record.normalized_smiles,static=record.static,geometry_mode='finite_incident') if entry['available'] else None
            if geometry is not None:
                if not geometry.geometry_valid:raise ValueError('downstream PASS tensor geometry mismatch')
                for name in ('mips_x','mips_backbone_mask','lga_spd','bond_path_features'):
                    if not torch.equal(getattr(graph,name),getattr(geometry,name)):raise ValueError('2D/3D shared chemical input mismatch')
            item=dict(schema=raw.CACHE_SCHEMA,plan=PLAN,task=entry['task'],row=entry['row'],sample_key=entry['key'],smiles=entry['smiles'],
                clean=graph,geometry=geometry.to_dict() if geometry is not None else None,fp=torch.from_numpy(np.unpackbits(bits,bitorder='little').copy()).float(),available=entry['available'])
        result.append((entry,encode(item),bits.tobytes()))
    return result

class InputCache(raw.InputCache):
    def __init__(self,root):
        self.root=Path(root);self.metadata=json.loads((self.root/'metadata.json').read_text())
        m=self.metadata
        if m.get('plan')!=PLAN or m.get('schema')!=raw.CACHE_SCHEMA or m.get('status')!='COMPLETE' or (m.get('records'),m.get('geometry_available'),m.get('geometry_missing'))!=(5875,5860,15):raise ValueError('rebuilt full input provenance')
        self.rows=json.loads((self.root/'rows.json').read_text());self.mapping={t:{e['row']:e for e in rows} for t,rows in self.rows.items()};self.memory={}
        self.env=lmdb.open(str(self.root/'graphs.lmdb'),readonly=True,lock=False,readahead=False,max_readers=128)
        if self.env.stat()['entries']!=5875:raise ValueError('rebuilt input record count')

class Data(raw.Data):
    def __init__(self,task,fold,source,split,cache,geometry,mapping,arm):
        entry=json.loads((Path(split)/f'{task}.json').read_text())['folds'][fold]
        self.indices,self.train,self.validation=compact_train_validation_indices(entry['train_indices'],entry['validation_indices'])
        self.keys,self.raw_targets,self.smiles=source_rows(task,self.indices,source,split);self.targets=self.raw_targets.copy();self.task=task
        self.cache=InputCache(cache);self.epoch=1;self.training_queries=True;self.with_pcgr=arm!='B0_MATCH';self.geometry_root=Path(geometry)
        self.geometry_paths=json.loads((self.geometry_root.parent/'canonical.json').read_text())['paths']
        self.geo_by_row={e['row']:e for e in mapping if e['task']==task}
        for row,key,sm in zip(self.indices,self.keys,self.smiles):
            e=self.cache.mapping[task].get(row)
            if not e or e['key']!=key or e['smiles']!=sm or e['available']!=(row not in MISSING[task]):raise ValueError('full original-row input join')
    @lru_cache(maxsize=256)
    def geometry(self,sid):
        with np.load(self.geometry_paths[sid],allow_pickle=False) as f:return {k:f[k].copy() for k in f.files}
    def __getitem__(self,i):
        x=super().__getitem__(i);x['row']=self.indices[i];x['sample_key']=self.keys[i]
        if self.with_pcgr and x['available']:
            info=self.geo_by_row[self.indices[i]]
            if info['key']!=self.keys[i] or info['smiles']!=self.smiles[i]:raise ValueError('PCGR input/geometry identity')
            g=self.geometry(info['structure_id']);ids=query_indices(self.training_queries,self.epoch)
            x['pcgr']={k:torch.from_numpy(g[k].copy()) for k in ('pos','radii','category','chem','tensor')}
            x['pcgr'].update({k:torch.from_numpy(g[k][ids].copy()) for k in ('q','dstar','teacher','boundary','strata')});x['pcgr']['structure_id']=info['structure_id']
        else:x['pcgr']=None
        return x

def make_data(task,fold,source,split,cache,geometry,mapping,arm):return Data(task,fold,source,split,cache,geometry,mapping,arm)

def pt_initializer(worker):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)

class PTData(torch.utils.data.Dataset):
    def __init__(self,root,prepared,start=0):
        self.root=Path(root);self.prepared=prepared;self.environment=None;self.start=start;self.source_micros=0
        self.keys=np.load(self.root/'keys.npy',allow_pickle=False);self.rows=np.load(self.root/'source_rows.npy',allow_pickle=False)
        meta=json.loads((self.root/'metadata.json').read_text())
        if meta.get('plan')!=PLAN or meta.get('status')!='COMPLETE' or len(self.keys)!=910756 or len(self.rows)!=910756:raise ValueError('new PT pool provenance')
    def __len__(self):return 60000-self.start
    def __getitem__(self,index):
        from src.training.glt_dual_runtime import OrderedSampleStream
        from src.dataset.ua3d_base_ptstable_r1 import TemplateLRU
        from src.dataset.ua2d_p10k_nofp_align import prepare_arm_sample,collate_arm_samples
        from src.modules.ua2d_p10k_nofp_align import arm_config
        if self.environment is None:
            self.environment=lmdb.open(str(self.root/'templates.lmdb'),readonly=True,lock=False,readahead=False,max_readers=128)
            self.stream=OrderedSampleStream(910756,142);self.lru=TemplateLRU();self.config=arm_config('D_A020')
        elif self.source_micros and self.source_micros%64==0:
            self.environment.close();self.environment=lmdb.open(str(self.root/'templates.lmdb'),readonly=True,lock=False,readahead=False,max_readers=128)
        micro=int(index)+self.start;items=[];fps=[];rows=[];slots=[]
        for offset in range(168):
            with self.prepared.get_lock():self.prepared.value+=1
            position=micro*168+offset;logical=self.stream.index_at(position);key=self.keys[logical].tobytes()
            item=self.lru.get(key)
            if item is None:
                with self.environment.begin(buffers=False) as txn:payload=txn.get(key)
                if payload is None:raise ValueError('PT source payload absent')
                item=decode_template(payload);self.lru.put(key,item)
            if item['sample_key']!=key or item['source_row']!=int(self.rows[logical]) or not item['clean'].geometry_valid:raise ValueError('PT ordered identity')
            items.append(prepare_arm_sample(item,config=self.config,seed=142,position=position));fps.append(raw.unpack_fp(item['fp_bits']));rows.append(int(self.rows[logical]));slots.append(logical)
        data,labels=collate_arm_samples(items)
        if 'fp_target' in labels:raise ValueError('FP supervision prohibited')
        data.morgan_fp=torch.stack(fps);self.source_micros+=1
        return PinnedPT(data,labels,dict(micro_index=micro,start_position=micro*168,source_rows=rows,logical_slots=slots,seed=142,worker_seed=int(torch.initial_seed()),
            mask_atom_selected=labels['atom_selected'].nonzero().view(-1).tolist(),mask_token_selected=labels['token_selected'].nonzero().view(-1).tolist()))

class PinnedPT:
    def __init__(self,data,labels,trace):self.data=data;self.labels=labels;self.trace=trace
    def pin_memory(self):
        self.data=self.data.pin_memory();self.labels={k:v.pin_memory() if torch.is_tensor(v) else v for k,v in self.labels.items()};return self

def pt_collate(value):return value

_MESH_COUNTERS=None

def mesh_initializer(counters):
    global _MESH_COUNTERS
    torch.set_num_threads(1);torch.set_num_interop_threads(1);_MESH_COUNTERS=counters

def mesh_query_worker(entry,asset,source,radii,seed_index,deadline):
    import time
    from scripts.bootstrap_ua3d_pcgr_recovery_r1 import write,identity
    from src.dataset.mcl_ph_view import build_trimer_view,centre_mapping
    from src.dataset.ua3d_hmr_r2 import mesh_surface
    counters=_MESH_COUNTERS
    root=Path(asset);sid=entry['id'];folder=root/'surface/structures'/sid
    reader=None
    try:
        if time.time()>=deadline:raise TimeoutError('asset deadline')
        if (folder/'geometry.npz').exists() and (folder/'mesh.json').exists():
            with counters.get_lock():counters[1]+=1
            return prepare_query(entry,entry['query_root'],str(root/'surface'),source,radii,seed_index,deadline)
        folder.mkdir(parents=True,exist_ok=False);reader=UnlabelledReader(source)
        with counters.get_lock():counters[0]+=1
        r=reader.get(entry['key']);v=build_trimer_view(r.trimer);center,_,_=centre_mapping(r.topology,r.trimer,v)
        pos=v.positions.numpy();radius=np.array([radii[str(int(z))] for z in v.z])
        vertices,faces,audit=mesh_surface(pos.astype(np.float64),radius)
        # Preserve closed manifold vertex links without curvature/spectrum/FPS.
        links=[[] for _ in vertices]
        for a,b,c in faces:links[a].append((b,c));links[b].append((c,a));links[c].append((a,b))
        for edges in links:
            neighbors={}
            for a,b in edges:neighbors.setdefault(a,[]).append(b);neighbors.setdefault(b,[]).append(a)
            if not neighbors or any(len(x)!=2 for x in neighbors.values()):raise ValueError('NONMANIFOLD vertex link')
            seen=set();todo=[next(iter(neighbors))]
            while todo:
                i=todo.pop()
                if i not in seen:seen.add(i);todo.extend(neighbors[i])
            if len(seen)!=len(neighbors):raise ValueError('NONMANIFOLD disconnected vertex link')
        owner=np.concatenate([np.argmin(np.linalg.norm(vertices[i:i+128,None]-pos[None],axis=-1)-radius,axis=1) for i in range(0,len(vertices),128)])
        np.savez(folder/'geometry.npz',vertices=vertices,faces=faces,atom_pos=pos,atom_base=v.base_id.numpy(),atom_ru=v.offset.numpy(),center=center.numpy(),vertex_owner=owner)
        write(folder/'mesh.json',dict(audit=audit,key=entry['key'],smiles=entry['smiles'],identity=identity(),new_coordinates=0))
        with counters.get_lock():counters[1]+=1
        reader.close();reader=None
        return prepare_query(entry,entry['query_root'],str(root/'surface'),source,radii,seed_index,deadline)
    finally:
        if reader is not None:reader.close()


def prepare_query(item,output,surface,structure_root,radii,seed_index,deadline):
    from scripts.bootstrap_ua3d_pcgr_recovery_r1 import write,identity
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
