"""Read-only project, partition and repeat-unit audit. No property labels or predictions."""
import argparse
import ast
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
from collections import Counter, defaultdict

import numpy as np
from rdkit import Chem


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def inventory(root):
    paths = sorted(p for area in ['scripts','src','tests'] for p in (root/area).rglob('*.py'))
    tracked = set(subprocess.check_output(['git','ls-files'],cwd=root,text=True).splitlines())
    modules = {'.'.join(p.relative_to(root).with_suffix('').parts) for p in paths}
    invalid, missing, untracked, files = [], {}, [], {}
    for p in paths:
        key = str(p.relative_to(root))
        files[key] = digest(p)
        if key not in tracked:
            untracked.append(key)
        try:
            tree = ast.parse(p.read_text())
            compile(tree, str(p), 'exec')
        except SyntaxError as exc:
            invalid.append((key,str(exc)))
            continue
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom):
                base = n.module or ''
                if n.level:
                    base = '.'.join([*p.relative_to(root).parts[:-n.level],base]).strip('.')
                if base in ('src.dataset','src.modules','src.training','scripts'):
                    refs=[base+'.'+item.name for item in n.names if item.name!='*']
                else:
                    refs=[base]
            elif isinstance(n, ast.Import):
                refs=[item.name for item in n.names]
            else:
                continue
            for ref in refs:
                if ref.startswith(('src.', 'scripts.')) and ref not in modules and not (root/ref.replace('.','/')).is_dir():
                    missing.setdefault(ref,[]).append(f'{key}:{n.lineno}')
    configs = list((root/'configs').glob('*.json'))
    return dict(head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
                files=files, by_area=Counter(k.split('/')[0] for k in files),
                syntax_errors=invalid, unresolved_local_imports=missing, untracked=untracked,
                configs={p.name:digest(p) for p in configs if isinstance(read(p),dict)})


def recuts(smiles):
    """Conservative single-bond repeat-unit recuts with no chiral/stereo changes."""
    mol=Chem.MolFromSmiles(smiles)
    dummy=[a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum()==0]
    assert len(dummy)==2 and all(mol.GetAtomWithIdx(i).GetDegree()==1 for i in dummy)
    l,r=[mol.GetAtomWithIdx(d).GetNeighbors()[0].GetIdx() for d in dummy]
    if (l==r or len(Chem.GetMolFrags(mol))!=1 or
        any(a.GetChiralTag()!=Chem.ChiralType.CHI_UNSPECIFIED for a in mol.GetAtoms()) or
        any(b.GetStereo()!=Chem.BondStereo.STEREONONE for b in mol.GetBonds()) or
        any(mol.GetAtomWithIdx(d).GetBonds()[0].GetBondType()!=Chem.BondType.SINGLE for d in dummy)):
        return
    path=Chem.GetShortestPath(mol,l,r)
    for i,j in zip(path,path[1:]):
        b=mol.GetBondBetweenAtoms(i,j)
        if b.IsInRing() or b.GetBondType()!=Chem.BondType.SINGLE:
            continue
        new=Chem.RWMol(mol)
        new.RemoveBond(i,j)
        if new.GetBondBetweenAtoms(l,r) is not None:
            continue
        new.AddBond(l,r,Chem.BondType.SINGLE)
        for end in (i,j):
            new.AddBond(end,new.AddAtom(Chem.Atom(0)),Chem.BondType.SINGLE)
        for atom in sorted(dummy,reverse=True):
            new.RemoveAtom(atom)
        Chem.SanitizeMol(new)
        yield Chem.MolToSmiles(new)


def identities(project, root):
    manifest=read(root/'manifest.json')
    tasks=manifest['tasks']
    unique={k:(s,v) for rows in tasks.values() for k,s,v in rows}
    assert all(hashlib.sha256(s.encode()).hexdigest()==k and unique[k]==(s,v)
               for rows in tasks.values() for k,s,v in rows)
    keys=np.load(project/'results/ua3d_optimization_20261124/shared_pt/r1/pt_templates/keys.npy',mmap_mode='r')
    matches={x.tobytes().hex() for x in keys if x.tobytes().hex() in unique}
    canon={k:Chem.MolToSmiles(Chem.MolFromSmiles(s)) for k,(s,_) in unique.items()}
    equivalent={k:min([canon[k],*recuts(s)]) for k,(s,_) in unique.items()}
    totals, reports=Counter(),{}
    for t,rows in tasks.items():
        splits=read(project/'data/splits/mips_paper5_outer'/f'{t}.json')
        assert splits['sample_count']==len(rows) and len(splits['folds'])==5 and splits['validation_is_test'] is False
        seen=Counter()
        checks=[]
        for i,split in enumerate(splits['folds']):
            tr,va,te=[split[role+'_indices'] for role in ('train','validation','test')]
            assert split['fold']==i and sorted(tr+va+te)==list(range(len(rows)))
            seen.update(te)
            totals.update(dict(train=len(tr),validation=len(va),test=len(te)))
            out={'sizes':[len(tr),len(va),len(te)]}
            for name,ids in [('key',{k:k for k in unique}),('canonical',canon),('single_bond_recut',equivalent)]:
                fit={ids[rows[j][0]] for j in tr}
                valid={ids[rows[j][0]] for j in va}
                out[name]=dict(test_seen_train=[j for j in te if ids[rows[j][0]] in fit],
                               test_seen_val=[j for j in te if ids[rows[j][0]] in valid],
                               val_seen_train=[j for j in va if ids[rows[j][0]] in fit])
            checks.append(out)
        assert seen==Counter(range(len(rows)))
        reports[t]=dict(n=len(rows),missing=sum(not v for k,s,v in rows),
                        exact_PT_overlap=sum(k in matches for k,s,v in rows),folds=checks)
    aliases=defaultdict(list)
    for k in unique:
        aliases[equivalent[k]].append(k)
    return dict(unique=len(unique),pt_keys=len(keys),exact_PT_overlap=len(matches),counts=totals,tasks=reports,
                recut_groups=[g for g in aliases.values() if len(g)>1])


def carriers(root, alternate):
    manifest=read(root/'manifest.json')
    ext=read(alternate/'index.json')['records']
    counts=Counter()
    errors=defaultdict(list)
    def check(condition,what):
        if not condition:
            errors[what].append(key)
    for key,value in manifest['record_sha256'].items():
        file=root/'records'/f'{key}.npz'
        assert digest(file)==value
        with np.load(file,allow_pickle=False) as data:
            a=dict(data)
        counts['records']+=1
        n=len(a['x'])
        check(a['x'].shape==(n,138) and a['cf'].shape==(a['ce'].shape[1],15),'chem_shape')
        check(np.isin(a['fp'],[0,1]).all() and 0<a['fp'].sum()<2048,'fingerprint')
        check(all(np.isfinite(x).all() for x in a.values()),'finite')
        bonds=Counter((int(u),int(v),int(seam)) for (u,v),seam in zip(a['ce'].T,a['cf'][:,-1]))
        check(all(bonds[v,u,s]==num for (u,v,s),num in bonds.items()),'bidirectional')
        check(int(a['cf'][:,-1].sum())==2,'seam_count')
        counts['directed_periodic_self_relation']+=int(np.any(a['ce'][0]==a['ce'][1]))
        if 'z' not in a:
            counts['missing']+=1
            check(key not in ext,'missing_inconsistency')
            continue
        counts['available']+=1
        bfile=alternate/ext[key]['path']
        assert digest(bfile)==ext[key]['sha256']
        with np.load(bfile,allow_pickle=False) as b:
            offsets,canonical=a['offsets'],a['canonical']
            for k,f in [('canonical','canonical_atom_id'),('offsets','ru_offset'),('z','atomic_numbers')]:
                check(np.array_equal(a[k],b[f]),k)
            mol=Chem.MolFromSmiles(str(b['smiles']))
            atoms=[atom for atom in mol.GetAtoms() if atom.GetAtomicNum()>0]
            heavy={i for i,atom in enumerate(atoms) if atom.GetAtomicNum()>1}
            counts['deuterated']+=int(any(atom.GetAtomicNum()==1 and atom.GetIsotope()==2 for atom in atoms))
            check(n==len(atoms) and len(a['z'])==3*len(heavy) and
                  set(zip(offsets,canonical))==set(itertools.product((-1,0,1),heavy)),'three_copies')
            check(all(atoms[i].GetAtomicNum()==z for i,z in zip(canonical,a['z'])),'element_identity')
            physical={tuple(sorted((u,v))):t for (u,v),t in zip(b['edge_index'].T,b['bond_type'])}
            encoded={tuple(e):t for e,t in zip(a['edges'].T,a['kinds']) if t}
            check(physical==encoded,'spatial_bond_type')
            projected=Counter()
            for u,v in physical:
                for i,j in ((u,v),(v,u)):
                    if not offsets[j]:
                        projected[int(canonical[i]),int(canonical[j]),int(offsets[i]!=0)]+=1
            check(projected==Counter({k:v for k,v in bonds.items() if k[0] in heavy and k[1] in heavy}),
                  'physical_to_chemical')
            check(np.allclose(a['rank'][14:][np.array([0,6,11,15,18,20])],a['betti'][14::4],rtol=0,atol=0),'ph_shared_diagonal')
            for slot in (1,2):
                if bool(b[f'valid{slot}']):
                    xyz=b[f'pos{slot}']
                    check(len(xyz)==len(a['z']) and np.isfinite(xyz).all(),'extra_coords')
                    counts['valid_extra']+=1
    return dict(counts=counts,errors=dict(errors))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--project',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    p=args.project
    r=p/'results/ua3d_spsn_20261211/r1/input_r2'
    extra=p/'results/ua3d_chainwindow_20261211/trimer_only/downstream_geometry_r2'
    for name,call in [('dev',lambda:inventory(p)),('spsn',lambda:inventory(Path(__file__).resolve().parents[1])),
                      ('identity',lambda:identities(p,r)),('features',lambda:carriers(r,extra))]:
        obj=call()
        with (args.out/(name+'.json')).open('x') as f:
            json.dump(obj,f,indent=2)
        print(name, 'checked', flush=True)


if __name__=='__main__':
    main()
