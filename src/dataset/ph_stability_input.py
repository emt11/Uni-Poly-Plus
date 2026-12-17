"""Read-only PI1M presentations and paper5_outer inputs for PH-STABILITY."""

from dataclasses import dataclass, fields
import json
from pathlib import Path

import lmdb
import numpy as np
import torch
from torch_geometric.data import Data as GraphData

from scripts.opt_prepare_pt import RUN as SHARED_PT
from scripts.path_degree_fold import CACHE, DOWN, SPLITS
from src.dataset import ua3m_paperfuse as native
from src.dataset.ua2d_fast_pretrain import decode_template
from src.dataset.ua2d_p10k_nofp_align import (
    apply_atom_corruption,
    collate_arm_samples,
    prepare_arm_sample,
    split_sample_generators,
)
from src.dataset.ua3d_base_ptstable_r1 import TemplateLRU
from src.dataset.ua3d_base_scratch3_r1 import Data as FullFoldData
from src.modules.ua2d_p10k_nofp_align import arm_config
from src.training.glt_dual_runtime import OrderedSampleStream


TEMPLATES = SHARED_PT / "pt_templates"
PT_ROWS = 910756
PT_STEPS = 10000
MICRO_BATCH = 168
ACCUMULATION = 6
MICRO_STEPS = PT_STEPS * ACCUMULATION
FT_BATCH = 24


@dataclass
class PeriodicBatch:
    mips_x: torch.Tensor
    mips_backbone_mask: torch.Tensor
    edge_index: torch.Tensor
    bond_features: torch.Tensor
    incoming: torch.Tensor
    atom_batch: torch.Tensor
    atom_counts: torch.Tensor
    y: torch.Tensor | None

    def to(self, device, non_blocking=False):
        return PeriodicBatch(*(value.to(device, non_blocking=non_blocking) if value is not None else None
                               for value in (getattr(self, field.name) for field in fields(self))))

    def pin_memory(self):
        return PeriodicBatch(*(value.pin_memory() if value is not None else None
                               for value in (getattr(self, field.name) for field in fields(self))))


def chemistry(graph):
    """Retain direct lifted bonds, including seam edges with coincident RU indices."""
    direct = graph.lga_spd == 1
    mask = graph.bond_path_mask[direct]
    bonds = graph.bond_path_features[direct, 0]
    if (not graph.graph_available or len(graph.mips_x) == 0 or
            not mask[:, 0].all() or mask[:, 1].any() or not torch.isfinite(bonds).all()):
        raise ValueError("invalid periodic atom or direct bond cache record")
    # Bond descriptors encode type, conjugation, ring membership and stereo.
    # The edge carrier contains no clean atom types or physical Trimer attributes.
    return GraphData(mips_x=graph.mips_x.clone(),
                     mips_backbone_mask=graph.mips_backbone_mask.clone(),
                     edge_index=graph.lga_edge_index[:, direct], bond_features=bonds)


def collate_periodic(samples):
    graphs = [sample["two_d"] for sample in samples]
    counts = [len(graph.mips_x) for graph in graphs]
    offsets = np.cumsum([0, *counts[:-1]])
    edge_index = torch.cat([graph.edge_index + int(offset) for graph, offset in zip(graphs, offsets)], dim=1)
    atom_counts = torch.tensor(counts, dtype=torch.long)
    incoming = torch.bincount(edge_index[1], minlength=sum(counts)).clamp_min(1).float().unsqueeze(1)
    return PeriodicBatch(
        torch.cat([graph.mips_x for graph in graphs]),
        torch.cat([graph.mips_backbone_mask for graph in graphs]), edge_index,
        torch.cat([graph.bond_features for graph in graphs]), incoming,
        torch.repeat_interleave(torch.arange(len(graphs)), atom_counts), atom_counts.float().unsqueeze(1),
        torch.stack([sample["y"] for sample in samples]) if "y" in samples[0] else None,
    )


@dataclass
class PTPacket:
    data: object
    labels: dict
    rows: list
    slots: list
    micro: int

    def pin_memory(self):
        labels = {key: value.pin_memory() if torch.is_tensor(value) else value for key, value in self.labels.items()}
        return PTPacket(self.data.pin_memory(), labels, self.rows, self.slots, self.micro)


class PretrainData(torch.utils.data.Dataset):
    def __init__(self, arm, seed, prepared, root=TEMPLATES):
        self.root = Path(root)
        meta = json.loads((self.root / "metadata.json").read_text())
        if (meta.get("status"), meta.get("records"), meta.get("physical_keys_verified"),
                meta.get("geometry_missing"), meta.get("labels_cached"), meta.get("new_coordinates")) != (
                "COMPLETE", PT_ROWS, PT_ROWS, 0, False, 0):
            raise ValueError("PI1M template provenance or inventory mismatch")
        self.arm = arm
        self.seed = seed
        self.prepared = prepared
        self.env = None
        self.read_micros = 0

    def __len__(self):
        return MICRO_STEPS

    def _open(self):
        self.env = lmdb.open(str(self.root / "templates.lmdb"), readonly=True, create=False,
                             lock=False, readahead=False, max_readers=128)
        if self.env.stat()["entries"] != PT_ROWS:
            self.env.close()
            self.env = None
            raise ValueError("PI1M LMDB record count mismatch")

    def _prepare(self):
        self.keys = np.load(self.root / "keys.npy", mmap_mode="r", allow_pickle=False)
        self.rows = np.load(self.root / "source_rows.npy", mmap_mode="r", allow_pickle=False)
        if (self.keys.shape, self.keys.dtype, self.rows.shape, self.rows.dtype) != (
                (PT_ROWS,), np.dtype("V32"), (PT_ROWS,), np.dtype("int64")):
            raise ValueError("PI1M key and source row schema mismatch")
        self.stream = OrderedSampleStream(PT_ROWS, self.seed)
        self.lru = TemplateLRU()
        self.config = arm_config("D_A020")
        self._open()

    def __getitem__(self, micro):
        if not 0 <= micro < MICRO_STEPS:
            raise IndexError(micro)
        if self.env is None:
            self._prepare()
        elif self.read_micros % 64 == 0:
            self.close()
            self._open()
        samples, fps, slots, rows, atom_labels = [], [], [], [], []
        with self.env.begin(buffers=False) as txn:
            for position in range(micro * MICRO_BATCH, (micro + 1) * MICRO_BATCH):
                slot = self.stream.index_at(position)
                key = self.keys[slot].tobytes()
                row = int(self.rows[slot])
                with self.prepared.get_lock():
                    self.prepared.value += 1
                template = self.lru.get(key)
                if template is None:
                    payload = txn.get(key)
                    if payload is None:
                        raise ValueError("PI1M template missing")
                    template = decode_template(payload)
                    self.lru.put(key, template)
                if template["sample_key"] != key or template["source_row"] != row or not template["clean"].geometry_valid:
                    raise ValueError("PI1M template identity or original geometry mismatch")
                if self.arm == "A":
                    samples.append(prepare_arm_sample(template, config=self.config, seed=self.seed, position=position))
                    fps.append(native.unpack_fp(template["fp_bits"]))
                else:
                    graph = chemistry(template["clean"])
                    mask_rng, _ = split_sample_generators(self.seed, position)
                    selected = apply_atom_corruption(graph, mask_rng, self.config.mask_ratio)
                    atom_labels.append((selected, template["atom_label"]))
                    samples.append(dict(two_d=graph))
                slots.append(slot)
                rows.append(row)
        self.read_micros += 1
        if self.arm == "A":
            data, labels = collate_arm_samples(samples)
            data.morgan_fp = torch.stack(fps)
        else:
            data = collate_periodic(samples)
            chosen, original = zip(*atom_labels)
            labels = dict(atom_selected=torch.cat(chosen), atom_label=torch.cat(original))
        return PTPacket(data, labels, rows, slots, micro)

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None


class ChemicalFoldData(FullFoldData):
    """Load the exact same rows as BASE, returning only periodic chemistry."""

    def __init__(self, task, fold, formal):
        super().__init__(task, fold, formal, DOWN, SPLITS, CACHE)
        self.chemical = {}

    def __getitem__(self, index):
        row = self.indices[index]
        if row not in self.chemical:
            entry = self.cache.mapping[self.task][row]
            with self.cache.env.begin() as txn:
                payload = txn.get(entry["cache_key"].encode())
            if payload is None:
                raise ValueError("paper5_outer chemical cache record missing")
            item = decode_template(payload)
            observed = (item["schema"], item["task"], item["row"], item["sample_key"], item["smiles"],
                        item["available"], item["geometry"] is not None)
            expected = (native.CACHE_SCHEMA, self.task, row, self.keys[index], self.smiles[index],
                        entry["available"], entry["available"])
            if observed != expected:
                raise ValueError("paper5_outer chemical cache identity mismatch")
            self.chemical[row] = chemistry(item["clean"])
        return dict(two_d=self.chemical[row], y=torch.tensor(self.targets[index], dtype=torch.float32))


def fold_data(arm, task, fold, formal=False):
    if arm == "A":
        return FullFoldData(task, fold, formal, DOWN, SPLITS, CACHE)
    return ChemicalFoldData(task, fold, formal)


def fold_loader(arm, dataset, indices, *, shuffle=False, seed=42):
    if arm == "A":
        return native.loader(dataset, indices, shuffle, seed)
    return torch.utils.data.DataLoader(
        torch.utils.data.Subset(dataset, indices), batch_size=FT_BATCH, shuffle=shuffle,
        num_workers=0, collate_fn=collate_periodic,
        generator=torch.Generator().manual_seed(seed) if shuffle else None,
    )
