"""Compare the actual four replicas with serial PT on seven registered synthetic cases."""
import argparse
from collections import Counter
import copy
import json
import os
from pathlib import Path

import torch
from torch_geometric.data import Data

from scripts.opt_base_retrain import fresh_pt_model
from scripts.opt_compact import CompactPT
from scripts.opt_pt_objectives import Objective
from scripts.opt_pt_parallel import clip_grad_norm
from scripts.opt_pt_replicas import ReplicatedPT
from scripts.periodic_opt_device import initialize
from src.dataset.ua3m_paperfuse import pt_batch
from src.modules import ua3d_base_scratch3_r1 as base
from src.training.ua3m_paperfuse import window_objective


PRIMARY = torch.device('cuda:0')
ATOL, RTOL = 2e-6, 2e-5


def packet(step, rng):
    molecules, atoms_per_molecule = 168, 4
    n = molecules * atoms_per_molecule
    atoms = torch.arange(n)
    molecule = atoms // atoms_per_molecule
    next_atom = molecule * atoms_per_molecule + (atoms + 1) % atoms_per_molecule
    previous_atom = molecule * atoms_per_molecule + (atoms - 1) % atoms_per_molecule
    source = atoms.repeat(3)
    target = torch.cat((atoms, next_atom, previous_atom))
    self_edge = source == target
    path = torch.stack((source, torch.where(self_edge, -1, target), -torch.ones_like(source)), dim=1)
    chemistry = torch.zeros(len(source), 2, 14)
    chemistry[~self_edge, 0, 0] = 1.
    chemistry[~self_edge, 0, 7] = 1.
    atom_selected = atoms % 4 == step % 4
    token_selected = atoms % 4 == (step + 1) % 4
    features = torch.rand(n, 137, generator=rng)
    features[atom_selected] = 0.
    fp = torch.randint(0, 2, (molecules, 2048), generator=rng).float()
    line_path = torch.stack((source, target, -torch.ones_like(source)), dim=1)
    graph = Data(
        mips_x=features, mips_backbone_mask=atoms % 2 == 0,
        canonical_graph_index=molecule, graph_available=torch.ones(molecules, dtype=torch.bool),
        lga_edge_index=torch.stack((source, target)), lga_spd=(~self_edge).long(),
        lga_path_index=path, lga_path_mask=path >= 0, lga_relation_mask=self_edge,
        bond_path_features=chemistry, bond_path_mask=torch.stack((~self_edge, torch.zeros_like(self_edge)), dim=1),
        bond_z_a=6 + atoms % 3, bond_z_b=6 + next_atom % 3, bond_type=atoms % 5,
        bond_distance=1. + torch.rand(n, generator=rng), bond_batch=molecule, bond_length_weight=torch.ones(n),
        line_path=line_path, line_angle=torch.stack((0.5 + torch.rand(len(source), generator=rng),
                                                    torch.zeros(len(source))), dim=1),
        line_mask=torch.stack((torch.ones_like(self_edge), torch.zeros_like(self_edge)), dim=1),
        line_is_self=self_edge, line_path_group=torch.arange(len(source)), line_source=source, line_target=target,
        incidence_index=torch.stack((atoms.repeat(2), torch.cat((atoms, next_atom)))),
        geometry_valid=torch.ones(molecules, dtype=torch.bool), morgan_fp=fp,
    )
    identity = [f'{(step * (molecules - 12) + graph) % 920}' for graph in range(molecules)]
    identity[-2:] = identity[:2]  # Within- and cross-micro deduplication.
    labels = dict(identity=identity, atom_selected=atom_selected,
                  atom_label=torch.randint(0, 101, (int(atom_selected.sum()),), generator=rng),
                  token_selected=token_selected, token_action=token_selected.long(), token_donor=atoms,
                  token_label=torch.randint(0, 25755, (n,), generator=rng))
    return graph, labels


def model_for(case, initial):
    if case == 'BASE':
        return fresh_pt_model()
    item, arm = case.split('_', 1)
    return CompactPT(initial, arm) if arm in ('DOT256', 'ADD256') else Objective(item, arm, initial)


def native_window(model, micros, totals, optimizer):
    weights = model.weights()
    sums = {key: torch.zeros((), device=PRIMARY) for key in weights}
    optimizer.zero_grad(set_to_none=True)
    losses = []
    for graph, labels in micros:
        moved = graph.clone().to(PRIMARY, non_blocking=True)
        tags = {key: value.to(PRIMARY, non_blocking=True) if torch.is_tensor(value) else value
                for key, value in labels.items()}
        with torch.autocast('cuda', dtype=torch.bfloat16):
            result = model.pretrain_result(pt_batch(moved, tags), tags)
        with torch.autocast('cuda', enabled=False):
            loss = window_objective(result, weights, totals)
        if not torch.isfinite(loss):
            raise FloatingPointError('nonfinite synthetic PT loss')
        loss.backward()
        losses.append(float(loss.detach()))
        for key in sums:
            sums[key] += result['sums'][key].detach().float()
    norm = clip_grad_norm(model.parameters())
    optimizer.step()
    return dict(grad_norm=float(norm), objective=sum(losses), raw_sums={key: float(value) for key, value in sums.items()},
                target_counts={key: int(value) for key, value in totals.items()})


def compare_tensors(one, four):
    if one.keys() != four.keys():
        raise ValueError('tensor key mismatch')
    different, max_abs = 0, 0.
    for key, left in one.items():
        right = four[key]
        if left.shape != right.shape or left.dtype != right.dtype:
            raise ValueError(f'{key} tensor schema mismatch')
        if not torch.equal(left, right):
            different += 1
            torch.testing.assert_close(right, left, atol=ATOL, rtol=RTOL)
            max_abs = max(max_abs, float((right.float() - left.float()).abs().max()))
    return dict(tensors=len(one), non_bitwise_tensors=different, max_abs_diff=max_abs)


def run(case, initial, fixture):
    ref = model_for(case, initial).train()
    model = copy.deepcopy(ref)
    ref.to('cuda:0')
    replicas = ReplicatedPT(model)
    opt_ref = torch.optim.AdamW(ref.parameters(), lr=2e-4, weight_decay=0.)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.)
    reports = []
    try:
        for update in (5000, 5001):
            ref.completed_updates = model.completed_updates = update
            ref.counters = model.counters = [6*update]*3
            counts = Counter()
            for g,tags in fixture:
                counts.update(ref.target_counts(pt_batch(g,tags),tags))
            totals = {k:v.to('cuda:0') for k,v in counts.items()}
            os.environ['UNI_OPT_DATA_PARALLEL'] = '0'
            serial = native_window(ref, fixture, totals, opt_ref)
            os.environ['UNI_OPT_DATA_PARALLEL'] = '1'
            before = base.rng_state()
            optimizer_inputs = [(g.clone(), tags) for g, tags in fixture]
            losses, diag, sums = replicas.backward(optimizer_inputs, update, model.weights(), totals)
            assert base.exact_compare(before, base.rng_state())['equal']
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            assert ref.stream_state() == model.stream_state()
            for a, b in [(sum(losses),serial['objective']), (float(norm),serial['grad_norm'])] + [
                (float(value),serial['raw_sums'][key]) for key,value in sums.items()]:
                torch.testing.assert_close(a,b,atol=ATOL,rtol=RTOL)
            def gradients(m):
                return {k:p.grad.detach().cpu() for k,p in m.named_parameters() if p.grad is not None}
            def adam(opt):
                return {f'{k}/{field}':x.detach().cpu() for k, state in opt.state_dict()['state'].items() for field,x in state.items()}
            checks = compare_tensors
            stats = dict(gradient=checks(gradients(ref),gradients(model)),
                         parameters=checks(base.clone_tree(ref.state_dict()),base.clone_tree(model.state_dict())),
                         adam=checks(adam(opt_ref),adam(opt)))
            assert all({p.device.index for p in replica.parameters()} == {idx} for idx,replica in enumerate(replicas.models))
            reports.append(dict(update=update+1, assignment=replicas.last_assignment,loss=sum(losses),
                                norm=float(norm),diagnostics=dict(diag),**stats))
    finally:
        replicas.close()
    return reports

def check(output):
    if not __debug__:
        raise RuntimeError("equivalence checks require Python assertions")
    policy = initialize()
    assert policy['parallelism']=='data_parallel'
    rng=torch.Generator().manual_seed(120217)
    fixture=[packet(i,rng) for i in range(6)]
    initial=dict(plan=base.PLAN,run='R42_A',seed=42,step=0,state_dict=base.PTModel(42).state_dict())
    cases={}
    for case in ('18_STANDARD','18_FP_AUX','19_ORDERED','26_WIDE512','26_DOT256','26_ADD256','BASE'):
        cases[case]=run(case,initial,fixture)
        print(case, json.dumps(cases[case]),flush=True)
    with output.open('x') as f:
        json.dump(dict(policy=policy,cases=cases,registered_training_updates=0),f,indent=2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    check(parser.parse_args().output)
