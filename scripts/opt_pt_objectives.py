"""Registered PT objectives sharing the native three-modal encoder and sampling protocol."""
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Data

from src.modules import ua3d_base_scratch3_r1 as base
from src.modules.ua3d_base_opt_r6 import alignment_terms
from src.modules.ua2d_galformer_pretrain import task_sum
from src.modules.ua2d_p10k_nofp_align import branch_deterministic_rng

STUDIES={'13':('SAME','RENUMBER','RECUT'),'14':('IID','FRAGMENT'),
         '15':('JOINT256','JOINT128','FACT128'),'16':('ZERO','RESTORE'),'17':('MICRO168','WINDOW1008'),'18':('STANDARD','FP_AUX'),'19':('ORDERED','UNIFORM','WEIGHTED'),
         '26':('WIDE512','DOT256','ADD256')}
RESTORATION_WEIGHTS = {'ZERO': 0., 'RESTORE': .05}


def encode_class(lo,hi,kind):
    return 5*(101*lo-lo*(lo-1)//2)+kind*(101-lo)+hi-lo


def class_components():
    table=torch.tensor([(lo,hi,k) for lo in range(101) for k in range(5) for hi in range(lo,101)])
    if not torch.equal(encode_class(*table.T),torch.arange(25755)):
        raise ValueError('native joint bond label codebook')
    return table


class FactoredHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden=nn.Sequential(nn.Linear(512,128),nn.GELU())
        self.element=nn.Embedding(101,16)
        self.first=nn.Linear(128,101)
        self.second=nn.Linear(144,101)
        self.bond=nn.Linear(160,5)

    def conditional(self,h,lo):
        return self.second(torch.cat([h,self.element(lo)],dim=1)).masked_fill(
                torch.arange(101,device=h.device)[None,:]<lo[:,None],-torch.inf)

    def kind(self,h,lo,hi):
        return self.bond(torch.cat([h,self.element(lo),self.element(hi)],dim=1))

    def losses(self,x,target):
        lo,hi,k=target.T
        h=self.hidden(x)
        a=self.first(h)
        b=self.conditional(h,lo)
        c=self.kind(h,lo,hi)
        loss=sum(F.cross_entropy(logits.float(),label,reduction='none') for logits,label in zip((a,b,c),(lo,hi,k)))
        with torch.no_grad():
            pred_lo=a.argmax(1)
            pred_hi=self.conditional(h,pred_lo).argmax(1)
            guess=encode_class(pred_lo,pred_hi,self.kind(h,pred_lo,pred_hi).argmax(1))
        return loss,guess


class Objective(base.PTModel):
    def __init__(self,item,arm,initial):
        super().__init__(42)
        if arm not in STUDIES[item] or (initial['plan'],initial['run'],initial['seed'],initial['step'])!=(
                base.PLAN,'R42_A',42,0):
            raise ValueError('PT step0 or arm')
        base.native.strict_module_state(self,initial['state_dict'])
        self.item,self.treatment=item,arm
        self.diag={}
        self.restoration_weight = None
        if item=='18':
            from src.modules.ua3d_base_gate_fp_r1 import FP_SEED
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(FP_SEED)
                self.fp_head=nn.Linear(256,2048)
        if item=='15':
            self.register_buffer('label_table',class_components(),persistent=False)
            self.register_buffer('past_classes',torch.zeros(25755,dtype=torch.long),persistent=False)
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(120215)
                if arm=='JOINT128':
                    self.line_head=nn.Sequential(nn.Linear(512,128),nn.GELU(),nn.Linear(128,25755))
                elif arm=='FACT128':
                    self.line_head=FactoredHead()
        if item=='16':
            self.add_restoration(512, RESTORATION_WEIGHTS[arm])

    def add_restoration(self, width, weight):
        self.restoration_weight = weight
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(120216)
            self.restore_length = nn.Sequential(nn.Linear(width,64),nn.GELU(),nn.Linear(64,1))
            self.restore_angle = nn.Sequential(nn.Linear(2*width,64),nn.GELU(),nn.Linear(64,2))

    def weights(self):
        result=super().weights()
        if self.item=='18':
            result['fp_prediction']=.10 if self.treatment=='FP_AUX' else 0.
        if self.item=='13':
            result['consistency_2d']=.08
        if self.restoration_weight is not None:
            result['restore_length'] = result['restore_angle'] = self.restoration_weight
        return result

    def target_counts(self,batch,labels):
        result=super().target_counts(batch,labels)
        if self.item=='18':
            result['fp_prediction']=torch.tensor(float(len(batch.identity)))
        if self.item=='13':
            result['consistency_2d']=torch.tensor(float(len(batch.identity)))
        if self.restoration_weight is not None:
            for target,ids in [('restore_length',labels['distance_ids']),('restore_angle',labels['angle_pairs'][:,0])]:
                result[target]=torch.tensor(float(len(batch.two_d.bond_batch[ids].unique())))
        return result

    def pretrain_result(self,batch,labels,replay=False):
        z,atoms,bonds=self.encode_modalities(batch,labels)
        data=batch.two_d
        sel=labels['atom_selected']
        valid=labels['token_selected'] & (data.bond_length_weight>0)
        y=labels['token_label'][valid]
        n=len(batch.identity)
        logits=self.atom_head(atoms[sel])
        if self.item=='15' and self.treatment=='FACT128':
            states3,targets3=self.line_head_inputs(bonds[valid],self.label_table[y])
            loss3,guess=self.line_head.losses(states3,targets3)
        else:
            states3,targets3=self.line_head_inputs(bonds[valid],y)
            joint=self.line_head(states3)
            loss3=F.cross_entropy(joint.float(),targets3,reduction='none')
            guess=joint.detach().argmax(1) if self.item=='15' else None
        loss3=loss3.to(atoms.device,non_blocking=True)
        self.diag={}
        with torch.autocast(atoms.device.type,enabled=False):
            loss2=F.cross_entropy(logits.float(),labels['atom_label'][sel],reduction='none')
            sums,counts={},{}
            sums['mask_2d'],counts['mask_2d']=task_sum(loss2,data.canonical_graph_index[sel],n)
            sums['mask_3d'],counts['mask_3d']=task_sum(loss3,data.bond_batch[valid],n,data.bond_length_weight[valid])
            projected=self.contrastive_features(z)
            if replay:
                if self.item!='17':
                    raise ValueError('unexpected cached gradient path')
                return dict(sums=sums,counts=counts,projected=projected)
            sums2,counts2=alignment_terms(projected,batch.availability,batch.identity,self.pt['directions'])
            sums.update(sums2)
            counts.update(counts2)
        if self.item=='18':
            from src.modules.ua3d_base_gate_fp_r1 import balanced_fp_loss
            with torch.autocast(atoms.device.type,enabled=False):
                fingerprint=balanced_fp_loss(self.fp_head(z[0].float()),batch.morgan_fp)
            sums['fp_prediction']=fingerprint.sum()
            counts['fp_prediction']=fingerprint.new_tensor(float(n))
            self.diag['fp_bce_sum']=float(fingerprint.detach().sum())
        if self.item=='15':
            with torch.no_grad():
                guess=guess.to(y.device,non_blocking=True)
                rare=self.past_classes[y]<100
                self.diag.update(rare_total=int(rare.sum()),frequent_total=int((~rare).sum()),
                                 rare_correct=int(((guess==y)&rare).sum()),frequent_correct=int(((guess==y)&~rare).sum()))
                self.past_classes.add_(torch.bincount(y,minlength=25755))
        if self.item=='13':
            view=Data(**{k[5:]:v for k,v in labels.items() if k.startswith('view_') and k!='view_micro'})
            with branch_deterministic_rng(72130000+labels['view_micro'],atoms.device):
                second,_=self.o8(view)
            original=F.normalize(atoms[labels['physical_origin']].float(),dim=1)
            diff=(original-F.normalize(second.float(),dim=1)).square().sum(1)
            sums['consistency_2d'],counts['consistency_2d']=task_sum(diff,view.canonical_graph_index,n)
        if self.restoration_weight is not None:
            ids=labels['distance_ids']
            pairs=labels['angle_pairs']
            left,right=bonds[pairs[:,0]],bonds[pairs[:,1]]
            lp=self.restore_length(bonds[ids]).view(-1).float()
            ap=self.restore_angle(torch.cat([left+right,(left-right).abs()],dim=1)).float()
            angle=labels['clean_angle']
            target=torch.stack([angle.cos(),angle.sin()],dim=1)
            el=(lp-labels['clean_distance']).square()
            ea=(ap-target).square().mean(1)
            for name,err,graphs,shift,cut in (
                ('restore_length',el,data.bond_batch[ids],labels['distance_delta'],.03),
                ('restore_angle',ea,data.bond_batch[pairs[:,0]],labels['angle_delta'],.05)):
                sums[name],counts[name]=task_sum(err,graphs,n)
                with torch.no_grad():
                    for level,mask in [('small',shift<cut),('large',shift>=cut)]:
                        self.diag[name+'_'+level+'_n']=int(mask.sum())
                        self.diag[name+'_'+level+'_sse']=float(err[mask].sum())
        return dict(sums=sums,counts=counts)
