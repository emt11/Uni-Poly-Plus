"""Frozen Trimer identity checks and area-weighted canonical atom summaries."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from multiprocessing import get_context

import numpy as np
from rdkit import Chem

from scripts.base_surface_protocol_r3_contract import CFG, DOWN, FOLDS, LEGACY, OUT, R2, RICH, SPLITS, read, sha, write
from src.dataset import ua3d_hmr_r2 as hmr
from src.dataset.mcl_ph_view import build_trimer_view
from src.dataset.ua3d_pcgr_recovery_r1 import UnlabelledReader

FIELDS = ('area','area_relative_to_same_element_mean','H_q10','H_q50','H_q90',
          'K_q10','K_q50','K_q90','mean_abs_H','mean_abs_K','H_entropy','K_entropy',
          'positive_H_fraction','negative_H_fraction','normal_cov_eig1','normal_cov_eig2','normal_cov_eig3',
          'signed_H_available')
RADII = np.array([0.] + [Chem.GetPeriodicTable().GetRvdw(z) for z in range(1,119)])


@lru_cache(maxsize=1)
def surface_rows():
    return read(LEGACY/'rows.json')


@lru_cache(maxsize=4096)
def tokens(sid, rich):
    with np.load(LEGACY/'structures'/f'{sid}.npz', allow_pickle=False) as p:
        if str(p['sid']) != sid:
            raise ValueError('legacy token structure identity')
        legacy, elements, valid, permutation, center = (
            p[k] for k in ('features','elements','valid','permutation','canonical_to_heavy'))
    if rich:
        with np.load(RICH/f'{sid}.npz', allow_pickle=False) as p:
            if str(p['sid']) != sid:
                raise ValueError('rich token structure identity')
            extension = p['features']
    else:
        extension = np.zeros((len(valid),len(FIELDS)),dtype=np.float32)
    return np.column_stack((legacy,extension)),elements,valid,permutation,center


def digest(*arrays):
    digest = sha256()
    for array in arrays:
        digest.update(str((array.dtype,array.shape)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def outward_fraction(vertices, faces, pos, radii):
    tri = vertices[faces]
    cross = np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    gradient = hmr.density(tri.mean(1),pos,radii,True)
    areas = np.linalg.norm(cross,axis=1)
    proj = np.einsum('ij,ij->i',cross,gradient)
    edges = np.concatenate((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]))
    _, inverse = np.unique(np.sort(edges,axis=1),axis=0,return_inverse=True)
    imbalance = np.bincount(inverse, np.where(edges[:,0]<edges[:,1],1.,-1.))
    return float(areas[proj>0].sum()/areas.sum()), bool(np.all(imbalance==0))


def distribution(x, weights):
    order = np.argsort(x,kind='stable')
    quantiles = x[order[np.searchsorted(np.cumsum(weights[order]),weights.sum()*np.array([.1,.5,.9]))]]
    bins = np.histogram(x,bins=CFG['surface']['entropy_bins'],weights=weights)[0]
    p = bins[bins>0]/bins.sum()
    return [*quantiles, np.average(abs(x),weights=weights), -np.dot(p,np.log(p))]


def covariance_eigenvalues(normals, weights):
    centered = normals-np.average(normals,axis=0,weights=weights)
    return np.linalg.eigvalsh((centered.T*weights)@centered/weights.sum()).clip(0)


def aggregate(item):
    sid,pos,z,center,elements = item
    radii = RADII[z]
    vertices,faces,mesh = hmr.mesh_surface(pos,radii)
    _, mass, normal, H, K = hmr.operators(vertices,faces)
    owners = np.concatenate([np.argmin(
        np.linalg.norm(vertices[i:i+128,None]-pos,axis=-1)-radii,axis=1)
        for i in range(0,len(vertices),128)])
    old_owner = read(LEGACY/'structures'/f'{sid}.json')['owner_sha256']
    if digest(owners,mass,H,K) != old_owner:
        raise ValueError(f'recomputed mesh owner/curvature bytes differ from legacy {sid}')
    fraction,winding = outward_fraction(vertices,faces,pos,radii)
    signed = winding and min(mesh['component_signed_volumes'])>0 and fraction>=CFG['surface']['min_outward_face_fraction']
    if not signed:
        H = abs(H)
    area = np.bincount(owners,mass,minlength=len(z))
    result = np.zeros((len(center),len(FIELDS)),np.float32)
    mapped = center>=0
    for slot in np.flatnonzero(mapped):
        atom = center[slot]
        result[slot,0] = area[atom]
        same_area = area[center[mapped & (elements==elements[slot])]].mean()
        result[slot,1] = area[atom]/same_area if same_area else 0
        selected = owners==atom
        if not selected.any():
            continue
        weights,h,k = mass[selected],H[selected],K[selected]
        hq = distribution(h,weights)
        kq = distribution(k,weights)
        result[slot,2:12] = [*hq[:3],*kq[:3],hq[3],kq[3],hq[4],kq[4]]
        if signed:
            result[slot,12:14] = [weights[h>0].sum()/weights.sum(), weights[h<0].sum()/weights.sum()]
        result[slot,14:17] = covariance_eigenvalues(normal[selected],weights)
        result[slot,17] = signed
    hmr.finite(result)
    return sid,result,signed,fraction,winding,len(vertices),len(faces),mesh['grid_points']


def verified_inputs():
    identities = read(LEGACY/'source_identities.json')
    reader = UnlabelledReader(DOWN)
    try:
        for sid,identity in identities.items():
            record = reader.get(identity['source_key'])
            view = build_trimer_view(record.trimer)
            pos,z,base,offset = (a.numpy() for a in (view.positions,view.z,view.base_id,view.offset))
            topo = record.topology
            center = np.asarray(identity['canonical_to_heavy'])
            canonical = topo.canonical_to_trimer_base_atom_id.numpy()
            elements = topo.z.numpy()
            _, cached_elements, _, _, cached_center = tokens(sid,False)
            hmr.validate_center(center,z,offset,identity['center_isotope_h'],elements,base,canonical)
            signature = digest(pos,z,base,offset,center,canonical)
            if (signature!=identity['geometry_sha256'] or identity['canonical_to_base']!=canonical.tolist()
                    or identity['heavy_to_trimer']!=view.indices.tolist()
                    or record.normalized_smiles!=identity['smiles']
                    or sha256(f'{identity["smiles"]}:{signature}'.encode()).hexdigest()!=sid
                    or not np.array_equal(cached_elements,elements) or not np.array_equal(cached_center,center)):
                raise ValueError(f'legacy canonical atom/source mismatch {sid}')
            yield sid,pos.astype(np.float64),z,center,elements
    finally:
        reader.close()


def fit_scalers():
    records = {}
    rows = surface_rows()
    for task,fold in FOLDS:
        ids = read(SPLITS/f'{task}.json')['folds'][fold]['train_indices']
        sids = [rows[task][i]['sid'] for i in ids if rows[task][i]['sid']]
        for arm,rich in (('S1',False),('S2',True)):
            pieces = [tokens(sid,rich) for sid in sids]
            sample = np.concatenate([p[0][p[2]] for p in pieces]).astype(np.float64)
            mean,std = sample.mean(0),sample.std(0)
            std[std==0] = 1
            records[f'{arm}/{task}/{fold}'] = dict(mean=mean.tolist(),scale=std.tolist(),
                                                  fitted_atoms=len(sample),train_rows=len(ids))
        records[f'S3/{task}/{fold}'] = records[f'S2/{task}/{fold}']
    return records


def main():
    import torch
    torch.set_num_threads(1)
    RICH.mkdir()
    counts = Counter()
    fallback = {}
    summary = []
    with ProcessPoolExecutor(8,mp_context=get_context('fork')) as pool:
        for sid,result,signed,fraction,winding,vertices,faces,grid in pool.map(aggregate,list(verified_inputs()),chunksize=4):
            np.savez_compressed(RICH/f'{sid}.npz',sid=np.asarray(sid),features=result)
            _,z,valid,perm,_ = tokens(sid,False)
            moved = perm!=np.arange(len(perm))
            if not np.array_equal(z,z[perm]) or not np.array_equal(valid,valid[perm]) or len(set(perm))!=len(perm):
                raise ValueError('within-element canonical shuffle mismatch')
            combined = np.column_stack((tokens(sid,False)[0][:,:-len(FIELDS)],result))
            changed = np.any(combined!=combined[perm],axis=1)
            counts.update(structures=1,vertices=vertices,faces=faces,grid_points=grid,canonical_atoms=len(valid),
                          mapped_atoms=int(valid.sum()),moved_atoms=int(moved.sum()),
                          changed_atoms=int(changed.sum()),changed_structures=int(changed.any()),signed_meshes=int(signed))
            if not signed:
                fallback[sid] = dict(outward_area_fraction=fraction,consistent_winding=winding)
            summary.append(combined[valid])
    if counts['structures']!=3646:
        raise ValueError('unexpected rich surface coverage')
    matrix = np.concatenate(summary)
    write(OUT/'surface_feature_analysis.json',dict(
        source_rows_sha256=sha(LEGACY/'rows.json'), geometry_sha256=sha(LEGACY/'source_identities.json'),
        computed_meshes=counts['structures'], coordinate_generation=0, spectral_calls=0, counts=dict(counts),
        fallback_absolute_H=fallback, legacy_fields=read(LEGACY/'metadata.json')['features'],rich_fields=FIELDS,
        quantiles=dict(zip(('q05','q50','q95'),np.quantile(matrix,[.05,.5,.95],axis=0).tolist())),
        shuffle='fixed legacy seed 42 keyed by verified structure/sample identity within element',
        distance_units='angstrom', rows=5875, absent_3d=15))
    scalers = fit_scalers()
    previous = read(R2/'surface_scalers.json')
    old = read(R2/'surface_feature_analysis.json')
    new = read(OUT/'surface_feature_analysis.json')
    for key in ('counts','fallback_absolute_H','quantiles','legacy_fields','rich_fields',
                'source_rows_sha256','geometry_sha256'):
        if old[key] != new[key]:
            raise ValueError(f'reconstructed R2 surface statistics differ: {key}')
    if previous!=scalers:
        raise ValueError('reconstructed R2 fold training scalers differ')
    write(OUT/'surface_scalers.json',scalers)
    write(OUT/'cache_verification.json',dict(status='PASS',source='R2 frozen Trimer',
        verified=counts['structures'],verified_signed_H_fallbacks=len(fallback),
        source_mesh_owner_digest_per_structure=True,all_training_scalers_equal=True,
        all_feature_quantiles_equal=True,new_trimers=0,new_spectra=0))


if __name__ == '__main__':
    main()
