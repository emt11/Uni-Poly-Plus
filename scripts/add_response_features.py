"""Build label-free downstream MD200, C0 atom-pair and electronic features."""

import argparse
from collections import defaultdict
import hashlib
import importlib.metadata
from pathlib import Path

import numpy as np

from scripts.chain_common import CACHE, ROOT, SOURCE, TASKS, TRIMER, read_json, require, sha256, write
from scripts.ph_stability_eval import SPLITS
from src.training.split_protocol import SPLIT_NAMES, resolve_fold, split_indices


ELECTRONIC = ROOT / 'results/ua3d_response_20261212/r1/electronic'
GEOMETRY = TRIMER / 'fit/inputs/manifest.json'
SCHEMA = 'add-response-features-v1'
WIDTHS = (200, 512, 10, 31, 11)
OFFSETS = np.cumsum((0,) + WIDTHS)
ARMS = ('G0', 'K0', 'GD', 'KD', 'KS')
CENTERS = np.array([1.25, 1.5, 2.4, 3.2, 4.5, 6., 9., 14.])
RADIAL_WIDTHS = np.array([.12, .16, .3, .45, .65, .9, 1.5, 2.5])
ELEMENT_PAIRS = {(6, 6): 0, (6, 7): 1, (6, 8): 2, (7, 7): 4, (7, 8): 5, (8, 8): 6}


def md200(smi, generator):
    from rdkit import Chem
    from src.dataset.graph_data import _get_dummy_atoms_and_neighbors

    mol = Chem.MolFromSmiles(smi)
    require(mol is not None, 'frozen normalized SMILES no longer parses')
    dummies, neighbors, _ = _get_dummy_atoms_and_neighbors(mol)
    require(len(dummies) == 2, 'MD200 requires two repeat-unit attachments')
    editable = Chem.RWMol(mol)
    for site, opposite in zip(dummies, reversed(neighbors)):
        editable.ReplaceAtom(site, Chem.Atom(mol.GetAtomWithIdx(opposite).GetAtomicNum()))
    star_sub = editable.GetMol()
    try:
        Chem.SanitizeMol(star_sub)
    except Chem.MolSanitizeException:
        return np.zeros(200), False
    result = generator.process(Chem.MolToSmiles(star_sub, canonical=True))
    if result is None or not result[0]:
        return np.zeros(200), False
    values = np.asarray(result[1:], dtype=np.float64)
    require(values.shape == (200,), 'MD200 implementation does not provide 200 columns')
    if not np.isfinite(values).all():
        return np.zeros(200), False
    return values, True


def atom_pairs(numbers, offsets, edges, xyz):
    """512 radial features from physical C0 heavy pairs touching the center RU."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import shortest_path

    n = len(numbers)
    mid = np.flatnonzero(offsets == 0)
    require(n > 1 and len(mid) > 0 and xyz.shape == (n, 3) and np.isfinite(xyz).all(), 'C0 heavy atoms')
    graph = csr_matrix((np.ones(edges.shape[1]), edges), shape=(n, n))
    hops = shortest_path(graph, directed=False, indices=mid, unweighted=True)
    require(np.isfinite(hops).all(), 'disconnected C0 heavy atom graph')
    left, right = np.nonzero(hops)
    first = mid[left]
    cross = offsets[right] != 0
    keep = cross | (first < right)
    first, right, cross = first[keep], right[keep], cross[keep]
    hop_bin = np.searchsorted([1, 2, 4], hops[left[keep], right])
    groups = [ELEMENT_PAIRS.get(tuple(sorted((a, b))), 3 if 6 in (a, b) else 7)
              for a, b in zip(numbers[first], numbers[right], strict=True)]
    bucket = (np.asarray(groups) * 2 + cross) * 4 + hop_bin
    distance = np.linalg.norm(xyz[first] - xyz[right], axis=1)
    radial = np.exp(-.5 * ((distance[:, None] - CENTERS) / RADIAL_WIDTHS)**2)
    vector = np.stack([np.bincount(bucket, weights, minlength=64) for weights in radial.T], axis=1).ravel()
    norm = np.linalg.norm(vector)
    require(np.isfinite(norm) and norm > 0., 'empty or nonfinite C0 atom-pair descriptor')
    return vector / norm


def c0_pairs(frozen, item):
    """Verify the same full coordinates as CHAIN C0, then exclude all H and caps."""
    require(frozen.normalized_smiles == item['smiles'], 'C0 structure identity')
    require((frozen.final_geometry_status == 'PASS') == item['C0'], 'C0 availability')
    if not item['C0']:
        return np.zeros(512)
    trimer = frozen.trimer
    xyz = trimer.trimer_pos.numpy()
    require(hashlib.sha256(xyz.tobytes()).hexdigest() == item['c0_sha256'], 'C0 coordinate checksum')
    numbers = trimer.trimer_atomic_number.numpy().reshape(-1)
    offsets = trimer.trimer_ru_offset.numpy().reshape(-1)
    heavy = numbers > 1
    require(np.isin(offsets[heavy], (-1, 0, 1)).all(), 'C0 heavy atom repeat-unit mapping')
    full_edges = trimer.trimer_edge_index.numpy()
    edge_mask = heavy[full_edges].all(axis=0)
    index = np.cumsum(heavy) - 1
    return atom_pairs(numbers[heavy], offsets[heavy], index[full_edges[:, edge_mask]], xyz[heavy].astype(np.float64))


def electronic_features(path, keys):
    with np.load(path, allow_pickle=False) as data:
        require(np.array_equal(data['keys'], keys), f'{path.name}: electronic feature row identity')
        fields = (('homo', 'lumo', 'gap', 'frontier'), ('charge',), ('response', 'tensor'))
        arrays = [np.concatenate([data[field] for field in group], axis=1) for group in fields]
        available = np.stack([data['ground'], data['ground'], data['valid']], axis=1)
    require(available.dtype == np.bool_ and not np.any(available[:, 2] & ~available[:, 0]),
            f'{path.name}: electronic mask schema')
    for index, (array, width) in enumerate(zip(arrays, WIDTHS[2:], strict=True)):
        require(array.shape == (len(keys), width) and np.isfinite(array).all()
                and not np.any(array[~available[:, index]]), f'{path.name}: electronic payload schema')
    return np.concatenate(arrays, axis=1), available


def shuffled_donors(keys, electronic_available, roles):
    """Rotate sorted unique keys jointly within each role and validity pattern."""
    donors = np.arange(len(keys), dtype=np.int64)
    singletons = []
    for role, indices in roles.items():
        patterns = defaultdict(lambda: defaultdict(list))
        for index in indices:
            pattern = tuple(electronic_available[index])
            if any(pattern):
                patterns[pattern][str(keys[index])].append(index)
        for pattern, rows in patterns.items():
            order = sorted(rows)
            if len(order) == 1:
                singletons.append(dict(role=role, key=order[0], rows=len(rows[order[0]]),
                                       available=[bool(flag) for flag in pattern]))
                continue
            for key, donor in zip(order, order[1:] + order[:1], strict=True):
                donors[rows[key]] = rows[donor][0]
    return donors, singletons


def train_scaler(values, available, train):
    mean = np.zeros(sum(WIDTHS), dtype=np.float64)
    scale = np.ones_like(mean)
    for i, (lo, hi) in enumerate(zip(OFFSETS[:-1], OFFSETS[1:], strict=True)):
        rows = train[available[train, i]]
        if len(rows):
            block = values[rows, lo:hi]
            mean[lo:hi] = block.mean(axis=0)
            spread = block.std(axis=0)
            scale[lo:hi] = np.where(spread > 1.e-10, spread, 1.)
    return mean, scale


def fold_arrays(values, available, keys, task, splits):
    stats, scales, donors, singletons = [], [], [], {}
    require([fold['fold'] for fold in splits['folds']] == list(range(5)), f'{task}: fold inventory')
    for fold, entry in enumerate(splits['folds']):
        train, _, _ = resolve_fold(splits, task, fold, cohort_rows=len(keys))
        roles = {role: split_indices(entry, role, len(keys)) for role in SPLIT_NAMES}
        donor, singleton = shuffled_donors(keys, available[:, 2:], roles)
        mean, scale = train_scaler(values, available, np.asarray(train))
        stats.append(mean)
        scales.append(scale)
        donors.append(donor)
        if singleton:
            singletons[str(fold)] = singleton
    return dict(mean=np.stack(stats), scale=np.stack(scales), donors=np.stack(donors)), singletons


def prepare(out):
    import torch
    from rdkit import rdBase
    from src.dataset.ua3d_ph_r2 import StructureReader

    try:
        from descriptastorus.descriptors.rdNormalizedDescriptors import RDKit2DNormalized
    except ModuleNotFoundError as error:
        if error.name == 'descriptastorus':
            raise RuntimeError('MD200 requires the descriptastorus RDKit2DNormalized dependency') from error
        raise

    torch.set_num_threads(1)
    out = out.resolve()
    require(not out.is_relative_to(ROOT / 'data') and not out.exists(), 'choose a new feature directory outside data/')
    pending = out.with_name(out.name + '.pending')
    pending.mkdir(parents=True)
    row_index = CACHE / 'rows.json'
    electronic_index = ELECTRONIC / 'manifest.json'
    rows = read_json(row_index)
    structures = read_json(GEOMETRY)['structures']
    electronic_hashes = read_json(electronic_index)['outputs']
    source = StructureReader(ROOT / SOURCE)
    generator = RDKit2DNormalized()
    inputs = {str(path.relative_to(ROOT)): sha256(path) for path in
              (row_index, electronic_index, GEOMETRY, ROOT / SOURCE / 'direct_source.json')}
    outputs, coverage, singletons, memo = {}, {}, {}, {}
    try:
        for task in TASKS:
            keys, md, geometry, md_valid, c0_valid = [], [], [], [], []
            for i, row in enumerate(rows[task]):
                key = row['key']
                item = structures[key]
                require((row['task'], row['row'], row['smiles'], row['available'])
                        == (task, i, item['smiles'], item['C0']), f'{task}/{i}: source identity')
                if key not in memo:
                    descriptor, valid = md200(item['smiles'], generator)
                    memo[key] = descriptor, valid, c0_pairs(source.get(key), item)
                descriptor, valid, pairs = memo[key]
                keys.append(key)
                md.append(descriptor)
                md_valid.append(valid)
                geometry.append(pairs)
                c0_valid.append(item['C0'])
            descriptor_path = ELECTRONIC / f'{task}.npz'
            require(sha256(descriptor_path) == electronic_hashes[descriptor_path.name], f'{task}: electronic checksum')
            inputs[str(descriptor_path.relative_to(ROOT))] = electronic_hashes[descriptor_path.name]
            electronics, e_mask = electronic_features(descriptor_path, keys)
            require(np.array_equal(e_mask[:, 0], c0_valid), f'{task}: electronic ground and C0 coverage differ')
            values = np.column_stack((md, geometry, electronics))
            available = np.column_stack((md_valid, c0_valid, e_mask))
            split_path = ROOT / SPLITS / f'{task}.json'
            inputs[str(split_path.relative_to(ROOT))] = sha256(split_path)
            folds, exceptions = fold_arrays(values, available, keys, task, read_json(split_path))
            path = pending / f'{task}.npz'
            np.savez(path, keys=keys, values=values, available=available, **folds)
            outputs[path.name] = sha256(path)
            coverage[task] = dict(rows=len(keys), available=available.sum(axis=0).tolist())
            if exceptions:
                singletons[task] = exceptions
            print(task, coverage[task], flush=True)
    finally:
        source.close()
    require(sum(group['rows'] for group in coverage.values()) == 5875 and len(memo) == 3654,
            'descriptor cohort mismatch')
    write(pending / 'manifest.json', dict(schema=SCHEMA, inputs=inputs, outputs=outputs, coverage=coverage,
          code=sha256(Path(__file__)), rdkit=rdBase.rdkitVersion,
          descriptastorus=importlib.metadata.version('descriptastorus'), widths=WIDTHS,
          md='RDKit2DNormalized of canonical star_sub', ap='C0 physical heavy atom pairs touching center RU',
          scaler='eligible training rows, population SD, threshold 1e-10, clip to [-5, 5]',
          ks='cyclic next unique key within role and exact validity pattern', ks_singletons=singletons))
    pending.rename(out)


def load_features(folder, task, fold, arm, device):
    import torch

    require(task in TASKS and fold in range(5) and arm in ARMS, 'unknown descriptor task, fold or arm')
    folder = Path(folder)
    manifest = read_json(folder / 'manifest.json')
    path = folder / f'{task}.npz'
    require(manifest['schema'] == SCHEMA and tuple(manifest['widths']) == WIDTHS
            and sha256(path) == manifest['outputs'][path.name], 'descriptor cache schema or checksum')
    with np.load(path, allow_pickle=False) as data:
        values = data['values']
        available = data['available']
        mean, scale = data['mean'][fold], data['scale'][fold]
        if arm == 'KS':
            values[:, OFFSETS[2]:] = values[data['donors'][fold], OFFSETS[2]:]
    if arm in ('G0', 'K0'):
        available[:, 2:] = False
    normalized = np.clip((values - mean) / scale, -5., 5.)
    normalized[~np.repeat(available, WIDTHS, axis=1)] = 0.
    return torch.as_tensor(normalized, dtype=torch.float32, device=device), torch.as_tensor(available, device=device)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    prepare(parser.parse_args().out)
