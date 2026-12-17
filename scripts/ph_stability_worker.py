"""Run one registered PH-STABILITY PT, FT, or frozen TEST job on physical GPU 2."""

import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import re
import signal
import sys
import time
import traceback

import numpy as np
from sklearn.preprocessing import StandardScaler
import torch

from scripts.run_ua3d_base_ptmid_r1 import write
from src.dataset import ph_stability_input as data
from src.dataset import ua3m_paperfuse as native_data
from src.dataset.ua3d_base_scratch3_r1 import pt_initializer
from src.modules import ph_stability as model_api
from src.modules import ua3d_base_opt_r6 as r6
from src.modules.ua3d_stability import configure
from src.training import seed_policy
from src.training.glt_dual_runtime import require_tmux, save_checkpoint
from src.training.ua2d_a020_fp_fusion import scaler_validate, transform
from src.training.ua2d_p10k_nofp_align import metrics, pt_learning_rate
from src.training.ua3m_paperfuse import seed_all, window_objective


PLAN = "UA3D-PH-STABILITY-20261210/r1"
SCHEMA = "ua3d-ph-stability-worker-r1"
ARMS = ("A", "B", "C", "D", "E")
GPU_UUID = "GPU-31456dd5-a421-142b-644b-7a80f482dfb9"
DEVICE = "cuda:0"
FT_STAGES = (("head", 10), ("joint", 60))
TASKS = r6.TASKS
BASELINE_RECIPE = "F_PD_N1_F0"
ROOT = Path(__file__).resolve().parents[1]


def _absolute_path(job, key):
    value = job.get(key)
    if not isinstance(value, str) or not Path(value).is_absolute():
        raise ValueError(f"{key} requires an absolute path")
    return Path(value)


def _digest_field(job, key):
    value = job.get(key)
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"{key} requires a controller-recorded SHA-256")
    return value


def validate_job(job):
    if not isinstance(job, dict) or job.get("stage") not in ("pt", "ft", "test") or job.get("arm") not in ARMS:
        raise ValueError("invalid PH-STABILITY worker job schema")
    if type(job.get("pt_seed")) is not int or not 0 <= job["pt_seed"] < 2**32:
        raise ValueError("invalid PT seed")
    job = dict(job)
    output = _absolute_path(job, "output").resolve()
    immutable = (data.SPLITS.parent.parent.resolve(), data.TEMPLATES.resolve(), data.CACHE.resolve())
    if any(output.is_relative_to(path) for path in immutable):
        raise ValueError("job output would write into a read-only source")
    job["output"] = str(output)
    job.setdefault("workers", 4 if job["stage"] == "pt" else 0)
    if type(job["workers"]) is not int or not 0 <= job["workers"] <= (4 if job["stage"] == "pt" else 0):
        raise ValueError("invalid loader worker count")
    deadline = job.get("deadline_unix")
    if deadline is not None and (type(deadline) not in (int, float) or not math.isfinite(deadline)):
        raise ValueError("invalid worker deadline")
    if job["stage"] == "pt":
        if job["arm"] in ("C", "D", "E"):
            _absolute_path(job, "cache_dir")
            _digest_field(job, "cache_manifest_sha256")
        return job
    if job.get("task") not in TASKS or type(job.get("fold")) is not int or job["fold"] not in range(5):
        raise ValueError("invalid paper5_outer task or fold")
    if type(job.get("ft_root")) is not int or not 0 <= job["ft_root"] + job["fold"] < 2**32:
        raise ValueError("invalid FT seed root")
    if type(job.get("dropout")) not in (int, float) or not 0 <= job["dropout"] < 1:
        raise ValueError("invalid FT head dropout")
    _absolute_path(job, "parent")
    _digest_field(job, "parent_sha256")
    return job


def gpu_contract():
    if (os.environ.get("CUDA_VISIBLE_DEVICES") not in ("2", GPU_UUID)
            or os.environ.get("WORLD_SIZE", "1") != "1"
            or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID"):
        raise RuntimeError("PH-STABILITY requires only physical GPU 2 visible with world size 1")
    if seed_policy.ordinary():
        raise RuntimeError("PH-STABILITY requires the preregistered BASE isolated initialization streams")
    numerical = configure("DET")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("visible CUDA device count differs from the physical GPU 2 contract")
    actual = str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")
    if "GPU-" + actual != GPU_UUID:
        raise RuntimeError("logical cuda:0 does not map to the registered physical GPU 2 UUID")
    return numerical


def _expired(job):
    if job.get("deadline_unix") is not None and time.time() >= job["deadline_unix"]:
        raise TimeoutError("PH-STABILITY worker deadline reached")


def _file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_parent(job):
    path = Path(job["parent"])
    if _file_digest(path) != job["parent_sha256"]:
        raise ValueError("registered parent SHA-256 mismatch")
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def _fit_identity(job):
    return {key: job[key] for key in ("arm", "pt_seed", "task", "fold", "ft_root", "dropout")}


def _move(value, device):
    if torch.is_tensor(value):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {key: _move(item, device) for key, item in value.items()}
    return value


def new_pt_model(arm, seed, widths=None):
    if arm == "A":
        return model_api.base_pretrain(seed)
    return model_api.PeriodicPretrain(arm, widths)


def _pt_batch(arm, graph, labels):
    return native_data.pt_batch(graph, labels) if arm == "A" else graph


def _collect_pt_window(iterator, job, model, cache, ledger, sample_order):
    weights = model.weights()
    totals = {key: torch.zeros(()) for key in weights}
    packets = []
    for _ in range(data.ACCUMULATION):
        expected = ledger["microbatches"]
        packet = next(iterator)
        if (packet.micro, len(packet.rows), len(packet.slots)) != (expected, data.MICRO_BATCH, data.MICRO_BATCH):
            raise ValueError("PI1M presentation order or batch size mismatch")
        ledger["microbatches"] += 1
        ledger["presentations"] += len(packet.rows)
        sample_order.update(np.asarray(packet.rows, dtype="<i8").tobytes())
        if job["arm"] in ("C", "D", "E"):
            values, masks = cache.lookup(packet.slots)
            packet.labels.update(target_values=values, target_masks=masks)
        batch = _pt_batch(job["arm"], packet.data, packet.labels)
        counts = model.target_counts(batch, packet.labels)
        if counts.keys() != totals.keys():
            raise ValueError("PT objective inventory mismatch")
        for key, count in counts.items():
            totals[key] += count
        packets.append(packet)
    return packets, _move(totals, DEVICE)


def pt_backward(model, arm, packets, totals, device):
    """Accumulate one fixed optimizer window without taking an optimizer step."""
    weights = model.weights()
    observed = {key: torch.zeros((), device=device) for key in weights}
    sums = {key: torch.zeros((), device=device) for key in weights}
    for packet in packets:
        graph = packet.data.to(device, non_blocking=True)
        labels = _move(packet.labels, device)
        batch = _pt_batch(arm, graph, labels)
        with torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=torch.device(device).type == "cuda"):
            result = model.pretrain_result(batch, labels)
        loss = window_objective(result, weights, totals)
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite PH-STABILITY PT objective")
        loss.backward()
        for key in weights:
            observed[key] += result["counts"][key].detach()
            sums[key] += result["sums"][key].detach().float()
    if not all(torch.equal(observed[key], totals[key]) for key in weights):
        raise ValueError("PT train-window target counts differ from the ordered data")
    return {key: float(value) for key, value in sums.items()}


def train_pt(job, output, ledger, record):
    arm, seed = job["arm"], job["pt_seed"]
    cache = None
    widths = None
    if arm != "A":
        from src.dataset.ph_stability_targets import WIDTHS

        widths = dict(WIDTHS)
    if arm in ("C", "D", "E"):
        from src.dataset.ph_stability_cache import TargetCache

        if _file_digest(Path(job["cache_dir"]) / "manifest.json") != job["cache_manifest_sha256"]:
            raise ValueError("registered PT geometry cache manifest SHA-256 mismatch")
        cache = TargetCache(job["cache_dir"])
        if cache.widths != widths:
            raise ValueError("PT geometry cache width differs from the registered target schema")
        ledger["cache_manifest_sha256"] = job["cache_manifest_sha256"]
    seed_all(seed)
    model = new_pt_model(arm, seed, widths).to(DEVICE)
    if widths is not None:
        ledger["auxiliary_target_widths"] = widths
    ledger["parameters"] = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0., betas=(.9, .999), eps=1e-8)
    seed_all(seed)
    context = mp.get_context("spawn")
    prepared = context.Value("q", 0)
    dataset = data.PretrainData(arm, seed, prepared)
    loader_options = (dict(multiprocessing_context=context, prefetch_factor=1, worker_init_fn=pt_initializer)
                      if job["workers"] else {})
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=None, num_workers=job["workers"], pin_memory=True,
        generator=torch.Generator().manual_seed(seed), **loader_options,
    )
    sample_order = hashlib.sha256()
    iterator = None
    try:
        _expired(job)
        record()
        iterator = iter(loader)
        with (output / "history.jsonl").open("x", buffering=1) as history:
            for update in range(data.PT_STEPS):
                _expired(job)
                ledger["attempted_updates"] += 1
                ledger["prepared_presentations"] = prepared.value
                record()
                packets, totals = _collect_pt_window(iterator, job, model, cache, ledger, sample_order)
                lr = pt_learning_rate(update)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                sums = pt_backward(model, arm, packets, totals, DEVICE)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                ledger["completed_updates"] += 1
                model.completed_updates = update + 1
                history.write(json.dumps(dict(step=update + 1, lr=lr, grad_norm=float(grad_norm), sums=sums,
                              counts={key: int(value) for key, value in totals.items()}), allow_nan=False) + "\n")
                ledger["prepared_presentations"] = prepared.value
                record()
                del packets, totals
        expected_rows = data.MICRO_STEPS * data.MICRO_BATCH
        if next(iterator, None) is not None or (ledger["completed_updates"], ledger["microbatches"],
                ledger["presentations"], prepared.value) != (data.PT_STEPS, data.MICRO_STEPS, expected_rows, expected_rows):
            raise ValueError("incomplete PT update or presentation inventory")
        ledger["sample_order_sha256"] = sample_order.hexdigest()
        endpoint = dict(schema=SCHEMA, plan=PLAN, arm=arm, pt_seed=seed, step=data.PT_STEPS,
                        sample_order_sha256=ledger["sample_order_sha256"], state_dict=model.state_dict())
        if arm == "A":
            endpoint.update(recipe=BASELINE_RECIPE, config=r6.CONFIG, pt_config=model.pt, stream=model.stream_state())
            if endpoint["stream"]["counters"] != [data.MICRO_STEPS] * 3:
                raise ValueError("BASE PT modal RNG counters mismatch")
        else:
            endpoint.update(auxiliary_target_widths=widths)
            if cache is not None:
                endpoint.update(cache_manifest_sha256=job["cache_manifest_sha256"])
        save_checkpoint(output / "deploy.pt", endpoint)
    finally:
        if job["workers"] and iterator is not None:
            iterator._shutdown_workers()
        dataset.close()
        ledger["prepared_presentations"] = prepared.value


def new_fold_model(job, package, *, formal=False):
    identity = _fit_identity(job)
    if package.get("schema") != SCHEMA or package.get("plan") != PLAN:
        raise ValueError("PH-STABILITY checkpoint schema mismatch")
    arm = job["arm"]
    arguments = (job["dropout"], job["task"], job["fold"], job["ft_root"])
    model = model_api.base_regressor(*arguments) if arm == "A" else model_api.PeriodicRegressor(*arguments)
    if formal:
        if (package.get("identity") != identity or package.get("estimator") != "BEST"
                or type(package.get("epoch")) is not int or not 1 <= package["epoch"] <= 70):
            raise ValueError("frozen BEST identity mismatch")
        r6.strict_module_state(model, package["state_dict"])
        return model
    if (package.get("arm"), package.get("pt_seed"), package.get("step")) != (arm, job["pt_seed"], data.PT_STEPS):
        raise ValueError("PT deployment endpoint identity mismatch")
    if arm == "A":
        if (package.get("recipe"), package.get("config"), package.get("pt_config")) != (
                BASELINE_RECIPE, r6.CONFIG, model_api.BASE_PT) or package.get("stream", {}).get("counters") != [data.MICRO_STEPS] * 3:
            raise ValueError("original BASE PT architecture or stream mismatch")
        r6.ft_state(package, model)
    else:
        source = package["state_dict"]
        permitted = ("encoder.", "atom_head.", "auxiliary.geometry.", "auxiliary.ph1.", "auxiliary.ph2.")
        if not all(any(key.startswith(prefix) for key in source) for prefix in permitted) or any(
                not key.startswith(permitted) for key in source):
            raise ValueError("periodic PT checkpoint module inventory mismatch")
        r6.strict_module_state(model.encoder, {key.removeprefix("encoder."): value for key, value in source.items()
                                               if key.startswith("encoder.")})
    return model


def evaluate(model, job, dataset, loader, scaler, ledger, kind, device=DEVICE, record=None):
    model.eval()
    normalized = []
    with torch.inference_mode():
        for batch in loader:
            _expired(job)
            ledger[kind + "_rows"] += len(batch.y)
            if record is not None:
                record()
            prediction = model(batch.to(device))
            if not torch.isfinite(prediction).all():
                raise FloatingPointError(f"nonfinite {kind} prediction")
            normalized.append(prediction.cpu().numpy())
    truth = dataset.raw_targets[dataset.validation]
    pred = transform(np.concatenate(normalized), scaler, inverse=True)
    scores = metrics(truth, pred)
    if not all(math.isfinite(value) for value in scores.values()):
        raise FloatingPointError(f"nonfinite {kind} score")
    return truth, pred, scores


def fit_fold(job, output, ledger, record):
    seed = job["ft_root"] + job["fold"]
    seed_all(seed)
    model = new_fold_model(job, load_parent(job)).to(DEVICE)
    dataset = data.fold_data(job["arm"], job["task"], job["fold"])
    try:
        fitted = StandardScaler().fit(dataset.raw_targets[dataset.train].reshape(-1, 1))
        scaler = dict(mean=fitted.mean_.tolist(), scale=fitted.scale_.tolist(), fit="train", transform="standard")
        scaler_validate(dataset.raw_targets, dataset.train, scaler)
        dataset.targets = transform(dataset.raw_targets, scaler)
        write(output / "scaler.json", scaler)
        train = data.fold_loader(job["arm"], dataset, dataset.train, shuffle=True, seed=seed)
        validation = data.fold_loader(job["arm"], dataset, dataset.validation)
        seed_all(seed)
        best_rmse = math.inf
        epochs = sum(count for _, count in FT_STAGES)
        with (output / "history.jsonl").open("x", buffering=1) as history:
            for stage, count in FT_STAGES:
                optimizer, groups = model_api.optimizer_for_ft(model, stage)
                scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10, eta_min=3e-5)
                             if stage == "head" else torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                                 optimizer, T_0=10, T_mult=1, eta_min=1e-6))
                for _ in range(count):
                    ledger["fit_stage"] = stage
                    model.train()
                    rates = scheduler.get_last_lr()
                    iterator = iter(train)
                    losses = []
                    for _ in range(len(train)):
                        _expired(job)
                        ledger["attempted_updates"] += 1
                        record()
                        batch = next(iterator).to(DEVICE)
                        ledger["train_rows"] += len(batch.y)
                        optimizer.zero_grad(set_to_none=True)
                        loss, _ = model.training_loss(batch)
                        if not torch.isfinite(loss):
                            raise FloatingPointError("nonfinite PH-STABILITY FT loss")
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                        optimizer.step()
                        ledger["completed_updates"] += 1
                        losses.append(float(loss.detach()))
                        record()
                    scheduler.step()
                    _, _, scores = evaluate(model, job, dataset, validation, scaler, ledger, "validation")
                    ledger["epochs"] += 1
                    epoch = ledger["epochs"]
                    if scores["rmse"] < best_rmse:
                        best_rmse = scores["rmse"]
                        entry = dict(schema=SCHEMA, plan=PLAN, identity=_fit_identity(job), seed=seed,
                                     epoch=epoch, stage=stage, scaler=scaler, validation=scores,
                                     estimator="BEST", parent_sha256=job["parent_sha256"])
                        save_checkpoint(output / "best.pt", dict(entry, state_dict=model.state_dict()))
                        write(output / "best.json", entry)
                    history.write(json.dumps(dict(epoch=epoch, stage=stage, rates=rates, groups=groups,
                                                   train_loss=float(np.mean(losses)), validation=scores), allow_nan=False) + "\n")
                    record()
        expected = (epochs, epochs * len(train), epochs * len(train), epochs * len(dataset.train),
                    epochs * len(dataset.validation))
        if tuple(ledger[key] for key in ("epochs", "attempted_updates", "completed_updates", "train_rows", "validation_rows")) != expected:
            raise ValueError("incomplete FT update or row inventory")
    finally:
        dataset.close()


def test_fold(job, output, ledger, record):
    seed_all(job["ft_root"] + job["fold"])
    package = load_parent(job)
    model = new_fold_model(job, package, formal=True).to(DEVICE)
    scaler = package["scaler"]
    if (scaler.get("fit"), scaler.get("transform")) != ("train", "standard") or not (
            len(scaler["mean"]) == len(scaler["scale"]) == 1 and all(map(math.isfinite, (*scaler["mean"], *scaler["scale"])))
            and scaler["scale"][0] > 0):
        raise ValueError("invalid frozen training-only scaler")
    dataset = data.fold_data(job["arm"], job["task"], job["fold"], formal=True)
    try:
        dataset.targets = transform(dataset.raw_targets, scaler)
        loader = data.fold_loader(job["arm"], dataset, dataset.validation)
        truth, prediction, scores = evaluate(model, job, dataset, loader, scaler, ledger, "test", record=record)
        if ledger["test_rows"] != len(dataset.indices):
            raise ValueError("incomplete formal TEST rows")
        mapping = dataset.cache.mapping[job["task"]]
        pending = output / "predictions.csv.tmp"
        with pending.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("row", "y_true", "y_pred", "sample_key", "geometry_available"))
            for row, actual, pred, key in zip(dataset.indices, truth, prediction, dataset.keys, strict=True):
                writer.writerow((row, float(actual), float(pred), key, int(mapping[row]["available"])))
        os.replace(pending, output / "predictions.csv")
        write(output / "metrics.json", dict(best_epoch=package["epoch"], **scores))
    finally:
        dataset.close()


def runtime_source_paths():
    sources = set()
    for module in tuple(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if isinstance(filename, str) and filename.endswith(".py"):
            path = Path(filename).resolve()
            if path.is_relative_to(ROOT):
                relative = path.relative_to(ROOT)
                if relative.parts[0] in ("scripts", "src"):
                    sources.add(relative.as_posix())
    return sorted(sources)


def run(job):
    job = validate_job(job)
    output = Path(job["output"])
    output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    ledger = dict(schema=SCHEMA, plan=PLAN, stage=job["stage"], arm=job["arm"], status="RUNNING",
                  pid=os.getpid(), started=started, started_unix=started, physical_gpu=2, gpu_uuid=GPU_UUID,
                  attempted_updates=0, completed_updates=0, microbatches=0, presentations=0,
                  prepared_presentations=0, epochs=0, train_rows=0, validation_rows=0, test_rows=0)

    def record():
        ledger["timestamp"] = time.time()
        write(output / "consumption.json", ledger)

    def interrupted(signum, _frame):
        raise InterruptedError(f"worker interrupted by signal {signum}")

    record()
    write(output / "config.json", job)
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        _expired(job)
        require_tmux()
        ledger["numerical"] = gpu_contract()
        if job["stage"] == "pt":
            train_pt(job, output, ledger, record)
        elif job["stage"] == "ft":
            fit_fold(job, output, ledger, record)
        else:
            test_fold(job, output, ledger, record)
        ledger["status"] = "COMPLETE"
    except BaseException:
        ledger.update(status="FAILED", error=traceback.format_exc())
        raise
    finally:
        ended = time.time()
        ledger.update(ended=ended, ended_unix=ended, runtime_source_paths=runtime_source_paths())
        if torch.cuda.is_initialized():
            ledger["peak_cuda_bytes"] = torch.cuda.max_memory_allocated()
        record()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-json", required=True, type=Path)
    args = parser.parse_args()
    run(json.loads(args.job_json.read_text()))


if __name__ == "__main__":
    main()
