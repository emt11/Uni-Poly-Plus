"""Load one audited response GP. Inputs are the frozen paper5_outer feature blocks."""
from dataclasses import dataclass
import torch
from scripts.response_common import (ROOT, OUT, CHAIN, CACHE, ARMS, SEEDS, TASKS, PARENT_SHA,
    checked, require, read_json, sha256, parent, pt_arm, read_features)
from scripts.response_gp import predict, encoder
from scripts.chain_readout import build_parent


@torch.inference_mode()
def fixed_mean(cache,name,t,f,rec,rows,indices,device):
    from src.dataset.ua3m_paperfuse import collate
    net=build_parent(name,t,f,rec,device)
    outputs=[]
    for start in range(0,len(indices),24):
        group=[rows[k] for k in indices[start:start+24]]
        samples=[dict(cache.get(t,r['row'],r['key'],r['smiles']),y=torch.zeros(())) for r in group]
        b=collate(samples)
        b.y=None
        require(b.identity==[r['smiles'] for r in group] and
                b.availability[:,1].tolist()==[r['available'] for r in group],'parent identity')
        outputs.append(net.predict(b.to(device))[0].double())
    values=torch.cat(outputs)
    require(values.shape==(len(indices),) and torch.isfinite(values).all(),'parent output')
    return .5*values


def endpoint(arm,seed,digest,device):
    state=torch.load(checked(OUT/'pt'/arm/str(seed)/'deploy.pt',digest),weights_only=True,map_location='cpu')
    info=state['info']
    require((info['arm'],info['seed'],info['completed'],info['epochs'])==(arm,seed,3072,24),'PT source')
    model=encoder()
    model.load_state_dict(state['state'],strict=True)
    return model.eval().requires_grad_(False).to(device)


def features(model,arrays,seq,nrows,train,query=None):
    x=torch.cat((arrays['x'],arrays[seq]),1)*32
    z=torch.zeros((nrows,256),device=x.device)
    z[train]=model(x[train])
    if query is not None:
        z[query]=model(x[query])
    return z


@dataclass
class ResponseFold:
    """One seed, one task and one fold. No validation/TEST target reads."""
    arm: str
    task: str
    fold: int
    net: torch.nn.Module
    source: dict | None
    state: dict
    inputs: dict
    rows: list

    @classmethod
    def load(cls,arm,seed,task,fold,device='cpu'):
        require(arm in ARMS and seed in SEEDS and task in TASKS and fold in range(5),'unavailable model')
        key=f'{arm}/{seed}/{task}/{fold}'
        frozen=read_json(OUT/'frozen.json')
        reg=read_json(checked(OUT/'registration.json',frozen['registration']))
        digest=read_json(OUT/'retained.json')['best'][key]
        require(frozen['best'][key]==digest,'unrecognized checkpoint')
        data=read_json(checked(CHAIN/'parents.json',PARENT_SHA))
        record=data['parents'][f'F/{task}/{fold}'] if parent(arm) else None
        state=torch.load(checked(OUT/'ft'/key/'best.pt',digest),map_location='cpu',weights_only=True)
        seq=pt_arm(arm)
        pt=reg['pt'][f'{seq}/{seed}']
        require(state['meta']==dict(key=key,registration=frozen['registration'],pt=pt,
                source=record['sha256'] if record else None,train=data['folds'][f'{task}/{fold}']['train']),
                'model provenance')
        path=CACHE/'rows.json'
        rows=read_json(checked(path,reg['inputs'][str(path.relative_to(ROOT))]))[task]
        with torch.random.fork_rng(devices=[]):
            net=endpoint(seq,seed,pt,device)
        return cls(arm,task,fold,net,record,state,reg['inputs'],rows)

    @torch.inference_mode()
    def predict_rows(self,indices):
        """Use registered row numbers. Drivers must respect the frozen TEST budget."""
        require(len(indices)>0 and len(indices)==len(set(indices)) and
                all(0<=i<len(self.rows) for i in indices),'row numbers')
        device=next(self.net.parameters()).device
        train=torch.as_tensor(self.state['meta']['train'],device=device)
        query=torch.as_tensor(indices,device=device)
        arrays=read_features(self.task,self.rows,self.inputs,device)
        z=features(self.net,arrays,pt_arm(self.arm),len(self.rows),train,query)
        result=predict(self.state,self.arm,arrays,z,train,query)
        if self.source:
            from src.dataset.ua3d_pcgr_recovery_r1 import InputCache
            cache=InputCache(CACHE)
            try:
                result+=fixed_mean(cache,'F',self.task,self.fold,self.source,self.rows,indices,device)
            finally:
                cache.close()
        result=self.state['mu']+self.state['sd']*result
        require(torch.isfinite(result).all(),'response prediction')
        return result
