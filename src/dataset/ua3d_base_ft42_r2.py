"""Original-row projection onto the registered complete-3D cohort."""
import json
from pathlib import Path
import numpy as np
import torch
from src.dataset import ua3m_paperfuse as raw
from src.dataset.ua2d_a020_fp_fusion import source_rows
from scripts.finetune_mcl_ph import compact_train_validation_indices
MISSING={'eea':[],'egb':list(range(553,560)),'egc':[2894,*range(3226,3233)],'ei':[],'eps':[],'nc':[],'xc':[]}
COUNTS={'eea':368,'egb':561,'egc':3380,'ei':370,'eps':382,'nc':382,'xc':432}
finite=raw.np.isfinite

class Data(raw.Data):
 def __init__(self,task,fold,formal,source,split,cache):
  entry=json.loads((Path(split)/f'{task}.json').read_text())['folds'][fold]
  self.projected={k:[int(i) for i in entry[k] if i not in MISSING[task]] for k in ('train_indices','validation_indices','test_indices')}
  if formal:self.indices=sorted(self.projected['test_indices']);self.train=[];self.validation=list(range(len(self.indices)))
  else:self.indices,self.train,self.validation=compact_train_validation_indices(self.projected['train_indices'],self.projected['validation_indices'])
  self.keys,self.raw_targets,self.smiles=source_rows(task,self.indices,source,split)
  self.targets=self.raw_targets.copy();self.task=task;self.cache=raw.InputCache(cache)
  self.training_rows=[];self.record_training=False
  for row,key,sm in zip(self.indices,self.keys,self.smiles):
   e=self.cache.mapping[task].get(row)
   if not e or e['key']!=key or e['smiles']!=sm or not e['available']:raise ValueError('projected original row/key/3D mismatch')
 def __getitem__(self,i):
  x=super().__getitem__(i)
  if x['three_d'] is None or not x['available']:raise ValueError('missing3D forbidden; no fallback')
  if self.record_training:self.training_rows.append(dict(row=self.indices[i],key=str(self.keys[i])))
  return x

def collate(samples):
 if any(not x['available'] or x['three_d'] is None for x in samples):raise ValueError('incomplete3D batch forbidden')
 b=raw.collate(samples)
 if not b.availability.all() or not torch.equal(b.three_d_rows,torch.arange(len(samples))):raise ValueError('3D batch bijection')
 return b

def loader(ds,indices,shuffle=False,seed=42):
 if seed!=42:raise ValueError('all actual FT loader seeds42')
 return torch.utils.data.DataLoader(torch.utils.data.Subset(ds,indices),batch_size=24,shuffle=shuffle,num_workers=0,drop_last=False,collate_fn=collate,generator=torch.Generator().manual_seed(42) if shuffle else None)
