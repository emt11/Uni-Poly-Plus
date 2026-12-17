"""Matched A50 fine-tuning and label-free diagnostics on fixed training rows."""
import hashlib
import math
import os
import random
import time
import traceback

import numpy as np
import torch
from torch.nn.functional import cosine_similarity

from scripts.add_response_fold import seed_all
from scripts.add_response_writeback import snapshot, publish_best
from scripts.chainmap_common import DOWN, FT, SPLIT, append, digest, require, write, sha256
from scripts.chainmap_network import base, scaler_from
from scripts.ft_drift_common import PLAN, SCHEMA, PROBES, folder_for
from scripts.ft_drift_audit import configuration, load_pt, expected_lr
from src.dataset.ua3d_base_scratch3_r1 import Data, loader
from src.dataset.ua3m_paperfuse import collate
from src.modules.add_response import AddResponse
from src.modules.add_response_pt import tensor_digest
from src.modules.model_optimization import SingleHead, ft_stage
from src.modules.ua3m_paperfuse import NATIVE, entropy
from src.training.ua2d_a020_fp_fusion import transform
from src.training.ua3d_base_scratch3_r1 import evaluate


def tensor_sha(model):
    return digest({k:tensor_digest(v) for k,v in model.state_dict().items()})


def rng():
    return [hashlib.sha256(t.cpu().numpy()).hexdigest() for t in
            (torch.get_rng_state(), torch.cuda.get_rng_state())]


def relative(x, reference):
    norm = torch.linalg.vector_norm(reference.double())
    require(norm > 0, 'zero parameter norm')
    return float(torch.linalg.vector_norm(x.double()-reference.double()) / norm)


def shifts(z, initial, available):
    result = {}
    for i,k in enumerate(('2D','3D','FP')):
        x = z[i][available[:,i]].double()
        y = initial[i][available[:,i]].double()
        require(len(x)>0 and x.shape == y.shape and x.shape[1]==256 and
                (x.norm(dim=-1)>0).all() and (y.norm(dim=-1)>0).all(), 'empty probe vector')
        result[k] = float((1.-cosine_similarity(x,y,dim=-1).clamp(-1,1)).mean())
    return result


def vectors(model):
    groups = dict(N=[], M=[], H=[])
    for name, p in model.named_parameters():
        if name == 'encoder3d.mask_token':
            continue
        role = name.split('.')[0]
        if role in NATIVE:
            k = 'N'
        elif role in ('A2','A3','fp_encoder','Q2','Q3'):
            k = 'M'
        else:
            require(role in ('fusion','head'), 'unexpected parameter')
            k = 'H'
        groups[k].append(p.detach().reshape(-1))
    return {k:torch.cat(v) for k,v in groups.items()}


class Diagnostic:
    def __init__(self, model, data, info, rows):
        idx = {i:j for j,i in enumerate(data.indices)}
        sample = info['probe']
        require(sample == sorted(info['train'], key=lambda i:rows[i]['key'])[:24], 'probe outside train')
        self.batch = collate([data[idx[i]] for i in sample])
        self.batch.y = None
        require(self.batch.identity == [rows[i]['smiles'] for i in sample] and
                self.batch.availability[:,1].tolist() == [rows[i]['available'] for i in sample], 'probe identity')
        self.token = model.encoder3d.mask_token.detach().clone()
        self.reset()
        self.history = []

    def reset(self):
        self.steps = self.clips = 0

    @torch.inference_mode()
    def record(self, epoch, model):
        before = rng()
        py, np_rng, training = random.getstate(), np.random.get_state(), model.training
        try:
            with torch.random.fork_rng(devices=[0]):
                model.eval()
                batch = self.batch.to('cuda:0')
                pred, weights, z = model.predict(batch)
                require(torch.isfinite(pred).all() and torch.equal(self.token, model.encoder3d.mask_token),
                        'invalid probe or changed mask token')
                now = vectors(model)
                if epoch == 0:
                    self.initial = self.prev = now
                    self.z0 = [t.detach().clone() for t in z]
                changes = shifts(z, self.z0, batch.availability)
                vals = dict(entropy=float(entropy(weights)), **changes)
                for k in now:
                    vals['drift_'+k] = relative(now[k], self.initial[k])
                    vals['update_'+k] = relative(now[k], self.prev[k])
                self.prev = now
                require(all(math.isfinite(x) for x in vals.values()), 'invalid diagnostic')
                self.history.append(dict(epoch=epoch, steps=self.steps, clips=self.clips,
                    clip_fraction=self.clips/self.steps if self.steps else None, values=vals,
                    available=batch.availability.sum(0).tolist()))
                self.reset()
        finally:
            model.train(training)
            random.setstate(py)
            np.random.set_state(np_rng)
        require(before==rng(), 'diagnostic altered training RNG')


def train(folder, model, ds, cfg, state, info, rows):
    scale = scaler_from(ds)
    require(scale==info['scaler'], 'training-only scale changed')
    ds.targets = transform(ds.raw_targets,scale)
    train_loader = loader(ds,ds.train,True,cfg['seed'])
    valid = loader(ds,ds.validation)
    arm = cfg['arm']
    wrapper = SingleHead(model)
    diag = Diagnostic(model, ds, info, rows)
    lookup = {r['smiles']:r['row'] for r in rows}
    seed_all(cfg['seed'])
    initial_rng = rng()
    best, winner, params = math.inf, None, None
    meter = folder/'consumption.json'
    for stage, count in (('head',10), ('joint',60)):
        opt, sched = ft_stage(wrapper, arm, stage)
        target = 12084882 if stage=='joint' else (465436 if arm[1]=='1' else 2106396)
        require(sum(p.numel() for p in model.parameters() if p.requires_grad)==target and
                not model.encoder3d.mask_token.requires_grad, 'trainable parameter count')
        if stage=='head':
            diag.record(0,model)
            state['probes'] += 1
        for _ in range(count):
            epoch = state['epochs']+1
            model.train()
            lr = {g['name']:g['lr'] for g in opt.param_groups}
            want = expected_lr(arm,epoch)
            require(lr.keys()==want.keys() and all(math.isclose(lr[k],v,rel_tol=1e-12)
                    for k,v in want.items()), 'LR schedule')
            seen, clips, norms, losses = [], 0, [], []
            components = {k:[] for k in ('mse','align','entropy')}
            boundary = []
            for step,batch in enumerate(train_loader,1):
                indices = [lookup[k] for k in batch.identity]
                require(batch.availability[:,1].tolist()==[rows[i]['available'] for i in indices],
                        'training mask')
                seen.extend(indices)
                state['attempted'] += 1
                state['train_rows'] += len(indices)
                write(meter,state,replace=True)
                opt.zero_grad(set_to_none=True)
                loss, parts = model.training_loss(batch.to('cuda:0'))
                if not torch.isfinite(loss):
                    raise FloatingPointError('nonfinite FT loss')
                loss.backward()
                norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True))
                norms.append(norm)
                clips += int(norm>5.)
                losses.append(float(loss.detach()))
                for k in components:
                    components[k].append(float(parts[k]))
                if step==1 or step>=len(train_loader)-1:
                    boundary.append(dict(step=step, size=len(indices), grad=norm,
                                         **{k:v[-1] for k,v in components.items()}))
                opt.step()
                state['completed'] += 1
            require(sorted(seen)==sorted(info['train']), 'training coverage')
            sched.step()
            _, _, metrics = evaluate(model,ds,valid,scale,state,'validation')
            if not all(math.isfinite(v) for v in metrics.values()):
                raise FloatingPointError('nonfinite validation')
            state['epochs'] = epoch
            if metrics['rmse'] < best:
                best = metrics['rmse']
                winner = dict(schema=SCHEMA, config=cfg, epoch=epoch, stage=stage, estimator='BEST',
                              scaler=scale, validation=metrics)
                params = snapshot(model)
                write(folder/'best.json',winner,replace=True)
            diag.clips += clips
            diag.steps += len(train_loader)
            if epoch in PROBES:
                diag.record(epoch,model)
                state['probes'] += 1
                write(folder/'diagnostic.json',diag.history,replace=True)
            append(folder/'history.jsonl', dict(stage=stage, epoch=epoch, metrics=metrics, lr=lr,
                   order=digest(seen), rng=rng(), clips=clips, max_grad=max(norms), loss=sum(losses)/len(losses),
                   loss_components={k:sum(v)/len(v) for k,v in components.items()}, boundary=boundary,
                   trainable=target))
            write(meter,state,replace=True)
        if stage=='head':
            head = tensor_sha(model)
        del opt, sched
    require(state['completed']==state['attempted']==info['steps'] and state['train_rows']==len(ds.train)*70
            and state['validation_rows']==len(ds.validation)*70 and state['test_rows']==0 and
            state['probes']==6 and state['epochs']==70, 'incomplete FT')
    publish_best(folder,winner,params)
    return initial_rng, head


def run(job, info, rows, reg, signature):
    folder = folder_for(job)
    folder.mkdir()
    cfg = configuration(info,job['arm'],reg,signature)
    write(folder/'config.json',cfg)
    state = dict(plan=PLAN, key=job['key'], started=time.time(), pid=os.getpid(), status='RUNNING',
                 epochs=0, attempted=0, completed=0, train_rows=0, validation_rows=0, test_rows=0, probes=0)
    write(folder/'consumption.json',state)
    ds = None
    try:
        pack = load_pt(info['seed'],cfg['pt_sha'],reg['pt'])
        t, f = info['task'], info['fold']
        ds = Data(t,f,False,DOWN,SPLIT,FT)
        require([ds.indices[i] for i in ds.train]==info['train'] and
                [ds.indices[i] for i in ds.validation]==info['validation'] and
                set(ds.indices).isdisjoint(info['test']) and
                all((ds.keys[j],ds.smiles[j])==(rows[i]['key'],rows[i]['smiles'])
                    for j,i in enumerate(ds.indices)), 'FT identity or split')
        model = AddResponse(cfg,pack,base.new_head(t,f))
        initial = tensor_sha(model)
        rng0, head = train(folder,model.cuda(),ds,cfg,state,info,rows)
        state['status'] = 'COMPLETE'
    except BaseException:
        state.update(status='FAILED',error=traceback.format_exc())
        raise
    finally:
        if ds is not None:
            ds.close()
        state.update(ended=time.time(), peak=torch.cuda.max_memory_allocated())
        write(folder/'consumption.json',state,replace=True)
    write(folder/'receipt.json', dict(pid=os.getpid(), initial=initial, head=head, start_rng=rng0,
          weights=sha256(folder/'best.pt'), config=sha256(folder/'config.json'), best=sha256(folder/'best.json'),
          state=sha256(folder/'consumption.json'), history=sha256(folder/'history.jsonl'),
          diagnostic=sha256(folder/'diagnostic.json'), time=time.time()))
    print(state)
