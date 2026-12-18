"""Reconstruct connectivity only. All original coordinates are copied by atom ID."""
import numpy as np
from rdkit import Chem, rdBase
from scripts.overlap_common import require, digest

UNITS={'M':(0,), 'L':(-1,0), 'R':(0,1), 'T':(-1,0,1)}


class Unsupported(ValueError):
    """A known chemistry limitation, never an identity mismatch."""


def mapped(smiles, chain):
    if 'xyz' not in chain:
        raise Unsupported('missing C0')
    from scripts.chainwindow_trimer_audit_geometry import mapped_trimer
    base,meta,_,mapping=mapped_trimer(smiles)
    if (meta['attachment_bond_type_left'],meta['attachment_bond_type_right'])!=('SINGLE','SINGLE'):
        raise Unsupported('non-single or mismatched attachment')
    for name,field in [('heavy','trimer_atom_index'),('canonical','canonical_atom_id'),('bonds','physical_bonds')]:
        require(np.array_equal(chain[name],mapping[field]),'C0 mapping '+name)
    mol=Chem.AddHs(base)
    atoms=list(mol.GetAtoms())
    offsets=[int(i)-1 for i in meta['atom_ru_index']]
    for atom in atoms[len(offsets):]:
        require(atom.GetAtomicNum()==1 and atom.GetDegree()==1,'generated H')
        offsets.append(offsets[atom.GetNeighbors()[0].GetIdx()])
    for name,values in dict(z=[a.GetAtomicNum() for a in atoms],offset=offsets,
            isotope=[a.GetIsotope() for a in atoms],formal=[a.GetFormalCharge() for a in atoms]).items():
        require(np.array_equal(chain[name],values),'all-atom mapping '+name)
    for a in atoms:
        if a.GetAtomicNum()==1:
            require(a.GetDegree()==1 and offsets[a.GetIdx()]==offsets[a.GetNeighbors()[0].GetIdx()],'H parent')
    seams=[]
    for b in mol.GetBonds():
        i,j=b.GetBeginAtomIdx(),b.GetEndAtomIdx()
        if offsets[i]!=offsets[j]:
            if b.GetBondType()!=Chem.BondType.SINGLE or b.GetIsAromatic():
                raise Unsupported('non-single seam')
            seams.append((i,j))
    require(sorted(sorted([offsets[i],offsets[j]]) for i,j in seams)==[[-1,0],[0,1]],'seam identity')
    return mol,seams


def closed(mol):
    if Chem.SanitizeMol(mol,catchErrors=True)!=Chem.SanitizeFlags.SANITIZE_NONE:
        raise Unsupported('valence')
    a=list(mol.GetAtoms())
    electrons=sum(v.GetAtomicNum()-v.GetFormalCharge() for v in a)
    if electrons%2 or any(v.GetNumRadicalElectrons() or v.GetNumImplicitHs() for v in a):
        raise Unsupported('open shell or implicit H')
    return electrons


def crop(chain, graph, name, shift=0.):
    mol,seams=graph
    keep=np.isin(chain['offset'],UNITS[name])
    ids=np.flatnonzero(keep).tolist()
    xyz=chain['xyz']
    edit=Chem.RWMol(mol)
    for i in reversed(np.flatnonzero(~keep).tolist()):
        edit.RemoveAtom(i)
    caps=[]
    coords=list(xyz[ids])
    table=Chem.GetPeriodicTable()
    for a,b in seams:
        if keep[a]==keep[b]:
            continue
        if not keep[a]:
            a,b=b,a
        atom=mol.GetAtomWithIdx(a)
        length=table.GetRcovalent(atom.GetAtomicNum())+table.GetRcovalent(1)+shift
        v=xyz[b]-xyz[a]
        require(np.linalg.norm(v)>1e-8,'zero seam')
        coords.append(xyz[a]+length*v/np.linalg.norm(v))
        edit.AddBond(ids.index(a),edit.AddAtom(Chem.Atom(1)),Chem.BondType.SINGLE)
        caps.append(dict(kept=a,removed=b,element=atom.GetSymbol(),length=length))
    frag=edit.GetMol()
    electrons=closed(frag)
    z=np.array([a.GetAtomicNum() for a in frag.GetAtoms()])
    formal=np.array([a.GetFormalCharge() for a in frag.GetAtoms()])
    xyz_new=np.asarray(coords,dtype=np.float64)
    require(len(caps)==3-len(UNITS[name]) and np.array_equal(xyz_new[:len(ids)],xyz[ids])
            and np.array_equal(z[:len(ids)],chain['z'][ids]) and np.array_equal(formal[:len(ids)],chain['formal'][ids])
            and not formal[len(ids):].any() and np.isfinite(xyz_new).all(),'crop identity')
    meta=dict(fragment=name,old_ids=ids,caps=caps,rdkit=rdBase.rdkitVersion,charge=int(formal.sum()),
        electrons=electrons,nat=len(z),input_sha=digest([z.tolist(),formal.tolist(),xyz_new.tolist()]))
    return z,xyz_new,formal,meta


def axis_counts(chain):
    heavy=chain['z']>1
    left,center,right=[heavy & (chain['offset']==i) for i in (-1,0,1)]
    require(left.sum()==center.sum()==right.sum()>0,'unequal heavy count')
    e=chain['xyz'][right].mean(0)-chain['xyz'][left].mean(0)
    if np.linalg.norm(e)<1e-8:
        raise Unsupported('degenerate axis')
    return e/np.linalg.norm(e),int(center.sum()),int(chain['z'][center].sum())
