"""Identity-bound, label-free features for the periodic readout pilot."""
from pathlib import Path

import numpy as np
import torch

from scripts.periodic_readout import features
from scripts.ph_stability_eval import TASKS, read_json, sha256
from src.dataset.ua3d_pcgr_recovery_r1 import InputCache
from src.dataset.ua3m_paperfuse import collate
from src.modules import ua3d_base_opt_r6 as base
from src.modules.compact_attention import CompactFT
from src.modules.ph_stability import BASE_PT
from src.training.split_protocol import resolve_fold

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "results/ua3d_path_degree_20261124/r1/inputs"
PH = ROOT / "results/ua3d_ph_stability_20261210"
ORIGINAL = ROOT / "results/ua3d_optimization_20261124/26/r1"
SERIAL = ROOT / "results/ua3d_add256_scratch_20261208/r1-gpu2"
# PH r3 inherited two successful r1 jobs. The original item 26 PT freeze
# omitted SHA, so bind its digest from the subsequent 35-fold pair audit.
ENDPOINTS = {
    "BASE42": (PH / "r1/pt/A/pt42/attempt-01/output/deploy.pt",
               "f1cc0c721745091e87bf13ce1c53f139a66284bc623e23455e1c201d4261435e"),
    "BASE142": (PH / "r1/pt/A/pt142/attempt-01/output/deploy.pt",
                "8d34e38f874bb3d758069ae755aa6cdd952f4be3dc5566f9463f756945692f09"),
    "BASE242": (PH / "r3/pt/A/pt242/attempt-01/output/deploy.pt",
                "281d26b3f8cfdda30bdd12a9117b14b5de5c1c6834e4ef28671d359ddf9b06b2"),
    "ADD_original": (ORIGINAL / "pretrain/ADD256/attempt1/step10000.pt",
                     "a6e5233d9a77ffdc5d9005f091955e88913454bb0e5312d1786e34e8789212db"),
    "ADD_serial": (SERIAL / "pretrain/ADD256/attempt1/step10000.pt",
                   "654cd4029dc286e59c254c7381fb4d31cfa29e47992b055c1654cf2c42c06d57"),
}


class FrozenEncoder:
    """Only expose the frozen z2, z3 and zFP blocks, bypassing the FT gate and head."""

    def __init__(self, name, device="cpu"):
        path, digest = ENDPOINTS[name]
        if sha256(path) != digest:
            raise ValueError(f"PT digest mismatch for {name}")
        pack = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        identity = (pack["plan"], pack["schema"], pack["arm"], pack["step"])
        with torch.random.fork_rng(devices=[]):
            if name.startswith("BASE"):
                if (identity != ("UA3D-PH-STABILITY-20261210/r1", "ua3d-ph-stability-worker-r1", "A", 10000)
                        or pack["pt_seed"] != int(name[4:]) or pack["recipe"] != "F_PD_N1_F0"
                        or pack["pt_config"] != BASE_PT or pack["config"] != base.CONFIG):
                    raise ValueError("BASE identity mismatch")
                model = base.BaseOptFuse(False)
            else:
                if (identity != ("UA3D-OPT-26-20261124", "ua3d-opt-26-native-pt-r1", "ADD256", 10000)
                        or pack["seed"] != 42):
                    raise ValueError("ADD256 identity mismatch")
                model = CompactFT("ADD256")
        base.ft_state(pack, model)
        self.name, self.device = name, device
        self._model = model.requires_grad_(False).eval().to(device)

    @torch.inference_mode()
    def encode(self, batch):
        if self._model.training:
            raise ValueError("frozen encoder in training mode")
        z, _, _ = self._model.encode_modalities(batch.to(self.device))
        return torch.stack(z, dim=1).cpu().numpy()


def training_rows(task, fold):
    """Return the original train order, with neither held-out split attached."""
    if task not in TASKS:
        raise ValueError("unknown task")
    manifest = read_json(ROOT / f"data/splits/mips_paper5_outer/{task}.json")
    inputs = read_json(CACHE / "rows.json")[task]
    indices, _, _ = resolve_fold(manifest, task, fold, cohort_rows=len(inputs))
    rows = [inputs[i] for i in indices]
    if any((row["task"], row["row"]) != (task, i) for row, i in zip(rows, indices, strict=True)):
        raise ValueError("cache identity mismatch")
    return rows


def extract(rows, encoder=None):
    """Extract a single ordered block from the existing structure cache, without labels."""
    smiles = [r["smiles"] for r in rows]
    if encoder is None:
        return features(smiles)
    cache = InputCache(CACHE)
    outputs, masks = [], []
    try:
        for start in range(0, len(rows), 24):
            group = rows[start:start + 24]
            samples = []
            for row in group:
                sample = cache.get(row["task"], row["row"], row["key"], row["smiles"])
                if sample["available"] != row["available"]:
                    raise ValueError("3D availability mismatch")
                # Native collate expects a scalar. Never pass a label to the encoder.
                samples.append(dict(sample, y=torch.zeros(())))
            batch = collate(samples)
            batch.y = None
            if batch.identity != smiles[start:start + 24]:
                raise ValueError("feature order mismatch")
            masks.append(batch.availability.numpy())
            outputs.append(encoder.encode(batch))
    finally:
        cache.close()
    return features(smiles, endpoint=encoder.name, z=np.concatenate(outputs),
                    available=np.concatenate(masks))
