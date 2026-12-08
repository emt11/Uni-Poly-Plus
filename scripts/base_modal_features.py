"""Read frozen MID50 modal embeddings for one complete train or formal split."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from src.dataset import ua3d_base_scratch3_r1 as data
from src.modules import ua3d_base_ptmid_r1 as base
from src.modules.ua3d_stability import configure
from src.training.ua2d_a020_fp_fusion import scaler_validate, transform
from src.training.ua3d_base_ptmid_r1 import gpu_contract


ROOT = Path(__file__).resolve().parents[1]
INPUTS = json.loads((ROOT / "configs/ua3d_base_fpres_r1_gpu0.json").read_text())


@lru_cache(maxsize=1)
def initialize():
    """Configure the FPRES deterministic inference policy before first CUDA use."""
    numerical = configure("DET")
    gpu_contract()
    return numerical


@lru_cache(maxsize=1)
def _parent_units():
    path = ROOT / INPUTS["parent"] / "selection/final_frozen.json"
    return json.loads(path.read_text())["units"]


def _load_mid50(task, fold, unit):
    if unit != _parent_units()[f"MID50/{task}/{fold}"]:
        raise ValueError("MID50 unit differs from the parent freeze")
    pack = torch.load(unit["path"], map_location="cpu", weights_only=False, mmap=True)
    if ((pack["schema"], pack["plan"], pack["run"]) != (base.FT_SCHEMA, base.PLAN, "MID50")
            or any(pack[k] != unit[k] for k in ("config", "scaler", "epoch"))
            or (pack["config"]["task"], pack["config"]["fold"]) != (task, fold)):
        raise ValueError("Frozen MID50 checkpoint identity mismatch")
    model = base.ft_model("MID50")
    base.native.strict_module_state(model, pack["state_dict"])
    model.stage = "joint"
    return model.eval().to("cuda:0")


def extract(task, fold, indices, formal, unit, *, role=None):
    """Return row-aligned CPU arrays. The caller must freeze before formal extraction.

    The first argument specifying rows uses original dataset indices, in train
    split order or sorted formal TEST order. z has axes [row, modality, 256].
    """
    if role is None:
        role = "test" if formal else "train"
    if role not in ("train", "validation", "test") or (role == "test") != formal:
        raise ValueError("Feature extraction role inconsistent with dataset scope")
    split_root = ROOT / INPUTS["source_split"]
    split = json.loads((split_root / f"{task}.json").read_text())["folds"][fold]
    train, validation, test = (split[f"{role}_indices"] for role in ("train", "validation", "test"))
    expected = sorted(test) if formal else split[f"{role}_indices"]
    indices = np.asarray(indices)
    if (indices.ndim != 1 or indices.dtype.kind not in "iu" or indices.tolist() != expected
            or len(set(expected)) != len(expected) or set(train) & (set(validation) | set(test))
            or set(validation) & set(test)):
        raise ValueError("Requested rows or split membership mismatch")

    initialize()
    model = _load_mid50(task, fold, unit)
    ds = data.Data(task, fold, formal, ROOT / INPUTS["source_downstream"], split_root,
                   ROOT / INPUTS["readonly_downstream_cache"])
    try:
        positions = ds.train if role == "train" else ds.validation
        if [ds.indices[j] for j in positions] != expected:
            raise ValueError("Dataset row order differs from the split")
        keys = ds.keys[positions]
        smiles = np.asarray(ds.smiles)[positions]
        raw_y = ds.raw_targets[positions]
        if not np.isfinite(raw_y).all() or raw_y.shape != indices.shape:
            raise ValueError("Invalid original-unit targets")
        if formal:
            if expected != unit["test_indices"] or keys.tolist() != unit["test_keys"]:
                raise ValueError("Formal rows differ from the checkpoint manifest")
        else:
            scaler_validate(ds.raw_targets, ds.train, unit["scaler"])
        ds.targets = transform(ds.raw_targets, unit["scaler"])

        availability = np.asarray([[True, ds.cache.mapping[task][row]["available"], True]
                                   for row in expected], dtype=bool)
        values, weights, features = [], [], []
        offset = 0
        with torch.inference_mode():
            for batch in data.loader(ds, positions):
                size = len(batch.identity)
                rows = slice(offset, offset + size)
                if (batch.identity != smiles[rows].tolist()
                        or not np.array_equal(batch.availability.numpy(), availability[rows])):
                    raise ValueError("MID50 batch identity or availability mismatch")
                prediction, w, z = model.predict(batch.to("cuda:0"))
                predictions = prediction.cpu().numpy()
                gates = w.cpu().numpy()
                embeddings = torch.stack(z, dim=1).cpu().numpy()
                if (predictions.shape != (size,) or gates.shape != (size, 3)
                        or embeddings.shape != (size, 3, 256)
                        or any(x.dtype != np.float32 or not np.isfinite(x).all()
                               for x in (predictions, gates, embeddings))):
                    raise ValueError("MID50 output schema or finiteness mismatch")
                if (np.any(embeddings[~availability[rows]]) or np.any(gates[~availability[rows]])
                        or np.any(gates < 0) or not np.allclose(gates.sum(axis=1), 1., rtol=0., atol=1e-6)):
                    raise ValueError("Invalid MID50 gate or missing modality representation")
                values.append(predictions)
                weights.append(gates)
                features.append(embeddings)
                offset += size
        if offset != len(indices):
            raise ValueError("Incomplete MID50 split traversal")
        return dict(z=np.concatenate(features), weights=np.concatenate(weights), availability=availability,
                    y_pred_std=np.concatenate(values), keys=keys, smiles=smiles, raw_y=raw_y,
                    indices=indices.copy())
    finally:
        ds.close()
