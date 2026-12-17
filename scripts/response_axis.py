"""Repeat-cut invariant axial locations on a lifted head-to-tail polymer graph."""
from collections import Counter
import math
import numpy as np
from rdkit import Chem
from rdkit.Chem import Crippen, rdMolDescriptors as md
from scripts.periodic_readout import _token


def primitive(seq):
    for n in range(1,len(seq)+1):
        if len(seq)%n==0 and seq==seq[:n]*(len(seq)//n):
            return seq[:n]
    raise ValueError('empty sequence')


def projection(mol):
    """Twice the shortest-path coordinate, with branches placed at the fork."""
    caps=[a.GetIdx() for a in mol.GetAtoms() if not a.GetAtomicNum()]
    if len(caps)!=2 or len(Chem.GetMolFrags(mol))!=1:
        raise ValueError('not one open unit with two attachment sites')
    left,right=caps
    dist=Chem.GetDistanceMatrix(mol).astype(int)
    period=int(dist[left,right])-1
    bins=[[] for _ in range(2*period)]
    paths=[]
    for a in mol.GetAtoms():
        if a.GetAtomicNum()<=1:
            continue
        i=a.GetIdx()
        excess=int(dist[left,i]+dist[right,i])-period-1
        axis=int(dist[left,i]-dist[right,i])+period-1
        h=a.GetTotalNumHs(includeNeighbors=True)
        isotopes=tuple(sorted(b.GetIsotope() for b in a.GetNeighbors() if b.GetAtomicNum()==1))
        stereo=a.GetProp('_CIPCode') if a.HasProp('_CIPCode') else ''
        bonds=tuple(sorted((int(b.GetBondType()),int(b.GetStereo())) for b in a.GetBonds()
                           if b.GetOtherAtom(a).GetAtomicNum()!=1))
        token=(a.GetAtomicNum(),a.GetIsAromatic(),h,len(bonds),excess,a.GetFormalCharge(),
               a.GetIsotope(),isotopes,stereo,bonds)
        bins[axis%(2*period)].append(token)
        paths.append((i,excess))
    return primitive(tuple(_token(sorted(row)) for row in bins)),paths,period


def fragments(seq):
    """Identical counting operation after cyclic ordering or deterministic scrambling."""
    counts=Counter()
    n=len(seq)
    stream=seq*((n+32)//n+1)
    for start in range(n):
        for width in (1,3,5,9,17,33):
            s=stream[start:start+width]
            counts[_token('w',width,min(s,s[::-1]))]+=1
        for step in (2,4,6,8,12,16,24,32):
            a,b=stream[start],stream[start+step]
            counts[_token('d',step,min(a,b),max(a,b))]+=1
    v=np.zeros(1024)
    for k,c in counts.items():
        v[k%len(v)]+=c
    return np.sqrt(v/v.sum()).astype('f')


def sequences(smiles):
    mol=Chem.MolFromSmiles(smiles)
    seq,_,_=projection(mol)
    return fragments(tuple(sorted(seq))),fragments(seq)


def volume(numbers,nbonds,ra,rn):
    """VABC form with radii from the installed RDKit table, in Å^3."""
    pt=Chem.GetPeriodicTable()
    raw=math.fsum(4*math.pi/3*pt.GetRvdw(int(z))**3 for z in numbers)
    v=raw-5.92*nbonds-14.7*ra-3.8*rn
    if v<=0 or not math.isfinite(v):
        raise ValueError('invalid approximate volume')
    return v


def chemical(smiles):
    m=Chem.MolFromSmiles(smiles)
    seq,paths,p=projection(m)
    idx,depth=zip(*paths)
    atoms=[m.GetAtomWithIdx(i) for i in idx]
    n=len(atoms)
    elements=Counter(a.GetAtomicNum() for a in atoms)
    nh=sum(a.GetTotalNumHs(includeNeighbors=True) for a in atoms)
    rings=md.CalcNumRings(m)
    ra=md.CalcNumAromaticRings(m)
    rn=rings-ra
    vol=volume([a.GetAtomicNum() for a in atoms]+[1]*nh,
        m.GetNumBonds()-1+nh-sum(a.GetAtomicNum()==1 for a in m.GetAtoms()),ra,rn)
    mr=Crippen.MolMR(m)
    mw=md.CalcExactMolWt(m)
    polar=md.CalcTPSA(m)
    aro=np.array([a.GetIsAromatic() for a in atoms])
    sp3=np.array([a.GetHybridization()==Chem.HybridizationType.SP3 for a in atoms])
    degree=np.array([sum(b.GetAtomicNum()!=1 for b in a.GetNeighbors()) for a in atoms])
    d=np.array(depth)/2
    core=(d==0)
    counts=np.array(list(Counter(seq).values()))/len(seq)
    comp=[*(elements[k]/n for k in (6,7,8,9,14,15,16,17,35,53)),nh/n,
          (elements[7]+elements[8]+elements[16])/n, aro.mean(),sp3.mean(),
          rings/n,ra/n,rn/n,polar/n,md.CalcNumHBA(m)/n,md.CalcNumHBD(m)/n,
          md.CalcFractionCSP3(m),Crippen.MolLogP(m)/n, *(np.mean(degree==k) for k in (1,2,3,4))]
    density=[mr/vol,mr/mw,vol/n,mr/n,mw/n,mw/vol,polar/vol,nh/vol,ra/vol,
             (n+nh)/vol,md.CalcLabuteASA(m)/vol]
    # Scalar backbone statistics have no ordered k-mers and are common to both arms.
    backbone=[math.log(len(seq)/2),p/n,(len(seq)%4)/2, len(counts)/len(seq),
        counts.max(),-counts@np.log(counts), (counts**2).sum(),d.mean(),d.std(), d.max(),
        core.mean(),(d>=2).mean(),(d>=3).mean(),sp3[core].mean(),aro[core].mean(),
        (degree[core]>=3).mean(),md.CalcNumRotatableBonds(m)/n,vol/p,n/p,nh/p]
    return dict(comp=comp,density=density,backbone=backbone,volume=vol,rings=[ra,rn])
