"""Observe how a frozen 2D encoder responds to equivalent repeat-unit views on train rows."""
from collections import Counter
from pathlib import Path
import ast
import json

import numpy as np
import torch
from rdkit import Chem

from scripts import base_modal_features as modal
from scripts.periodic_cell_fold import dataset
from scripts.periodic_opt_device import initialize
from scripts.periodic_opt_fold import ROOT
from src.dataset import ua3m_paperfuse as native_data
from src.dataset.canonical_periodic import build_canonical_periodic_topology
from src.dataset.glt_dual import build_glt_2d_sample, glt_2d_collate


def view(mol):
    Chem.SanitizeMol(mol)
    s = Chem.MolToSmiles(mol, canonical=True)
    order = ast.literal_eval(mol.GetProp("_smilesAtomOutputOrder"))
    origins = [mol.GetAtomWithIdx(i).GetIntProp("_origin") for i in order if mol.GetAtomWithIdx(i).GetAtomicNum()]
    return s, origins


def make_views(smi, *, recut_only=False):
    mol = Chem.MolFromSmiles(smi)
    if Chem.MolToSmiles(mol) != smi:
        raise ValueError("noncanonical training row")
    dummies, n = [], 0
    for a in mol.GetAtoms():
        if a.GetAtomicNum() == 0:
            dummies.append(a.GetIdx())
        else:
            a.SetIntProp("_origin", n)
            n += 1
    if len(dummies) != 2:
        raise ValueError("repeat unit requires two dummies")
    # Reverse traversal, then let the registered input builder canonicalize normally.
    out = {}
    if not recut_only:
        reverse = Chem.MolToSmiles(mol, rootedAtAtom=dummies[-1], canonical=False)
        if Chem.MolToSmiles(Chem.MolFromSmiles(reverse)) != smi:
            raise ValueError("reverse serialization changed chemistry")
        out["reverse"] = (reverse, list(range(n)))
    left, right = [mol.GetAtomWithIdx(d).GetNeighbors()[0].GetIdx() for d in dummies]
    if (len(Chem.GetMolFrags(mol)) != 1 or
        any(a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for a in mol.GetAtoms()) or
        any(b.GetStereo() != Chem.BondStereo.STEREONONE for b in mol.GetBonds()) or
        any(mol.GetBondBetweenAtoms(d, h).GetBondType() != Chem.BondType.SINGLE for d,h in zip(dummies,(left,right)))):
        return out
    if not recut_only:
        joined = Chem.RWMol(Chem.CombineMols(mol,mol))
        offset = mol.GetNumAtoms()
        joined.AddBond(right, left+offset, Chem.BondType.SINGLE)
        for idx in sorted((dummies[1],dummies[0]+offset),reverse=True):
            joined.RemoveAtom(idx)
        out["double"] = view(joined.GetMol())
    if left == right:
        return out
    path = Chem.GetShortestPath(mol,left,right)
    for i,j in zip(path,path[1:]):
        b = mol.GetBondBetweenAtoms(i,j)
        if b.IsInRing() or b.GetBondType()!=Chem.BondType.SINGLE:
            continue
        cut = Chem.RWMol(mol)
        cut.RemoveBond(i,j)
        if left == right or cut.GetBondBetweenAtoms(left,right) is not None:
            continue
        cut.AddBond(left,right,Chem.BondType.SINGLE)
        for site in (i,j):
            end = cut.AddAtom(Chem.Atom(0))
            cut.AddBond(end,site,Chem.BondType.SINGLE)
        for k in sorted(dummies,reverse=True):
            cut.RemoveAtom(k)
        text, ids = view(cut.GetMol())
        if text != smi:
            out["recut"]=(text,ids)
            break
    return out


@torch.no_grad()
def main():
    policy=initialize()
    task,fold="eea",0
    parent=modal._parent_units()["MID50/eea/0"]
    model=modal._load_mid50(task,fold,parent)
    ds=dataset(task,fold,False)
    records=[]
    try:
        for pos in ds.train[:32]:
            smi=ds.smiles[pos]
            batch=native_data.collate([ds[pos]]).to("cuda:0")
            z,orig_atoms,_=model.encode_modalities(batch)
            ref=model.head(model.fuse(z,batch.availability)[0]).item()
            n=len(orig_atoms)
            for mode,(text,order) in make_views(smi).items():
                topo=build_canonical_periodic_topology(text)
                sample=build_glt_2d_sample(topo,text)
                graph=glt_2d_collate([sample]).to("cuda:0")
                atoms,_=model.o8(graph)
                if len(atoms)!=len(order) or sorted(Counter(order).keys())!=list(range(n)):
                    raise ValueError("unmatched physical atoms")
                idx=torch.tensor(order,device=atoms.device)
                if not torch.equal(topo.atomic_numbers,build_canonical_periodic_topology(smi).atomic_numbers[order]):
                    raise ValueError("element mapping mismatch")
                z2=model.A2(model.norm2(atoms.mean(0,keepdim=True)))
                pred=model.head(model.fuse([z2,z[1],z[2]],batch.availability)[0]).item()
                if not torch.isfinite(z2).all() or not np.isfinite(pred):
                    raise ValueError("nonfinite view diagnostic")
                records.append(dict(row=ds.indices[pos],mode=mode,atoms=len(order),
                    atom_max_abs=(atoms-orig_atoms[idx]).abs().max().item(),
                    z2_max_abs=(z2-z[0]).abs().max().item(),delta_prediction=(pred-ref)*float(parent['scaler']['scale'][0])))
    finally:
        ds.close()
    summary={}
    for name in ("reverse","double","recut"):
        selected=[x for x in records if x['mode']==name]
        summary[name]=dict(checked=len(selected),ineligible=32-len(selected))
        for key in ("atom_max_abs","z2_max_abs","delta_prediction"):
            values=[abs(row[key]) for row in selected]
            if values:
                summary[name][key]=dict(median=float(np.median(values)),maximum=max(values))
    with (ROOT/"view_diagnostics.json").open("x") as f:
        json.dump(dict(policy=policy,source=parent['path'],role="train",task=task,fold=fold,
                       registered_rows=32,summary=summary,records=records),f,indent=2,allow_nan=False)


if __name__ == "__main__":
    main()
