"""Device assignments for optimization pretraining and independent folds."""
import os
import subprocess

SELECTOR = "UNI_OPT_PHYSICAL_GPU"
UUIDS = {
    "0": "GPU-d57d4b9e-0c37-7854-f08b-7bf43759717c",
    "1": "GPU-c5a42592-e8f2-78f6-c1f9-e3da2a0ea4ec",
    "2": "GPU-31456dd5-a421-142b-644b-7a80f482dfb9",
    "3": "GPU-665c4372-2ad2-31f1-7b34-8ec763ef6b38",
}
_selection = os.environ.get(SELECTOR, "2")
if _selection not in UUIDS:
    raise RuntimeError(f"{SELECTOR} must name a registered physical GPU (0, 1, 2 or 3)")
PHYSICAL = int(_selection)
UUID = UUIDS[_selection]
RESOURCE_KEY = f"gpu{PHYSICAL}"
PARALLEL_SELECTOR = "UNI_OPT_MODEL_PARALLEL"
PT_GPU_SELECTOR = "UNI_OPT_PT_GPUS"
_parallel = os.environ.get(PARALLEL_SELECTOR, "0")
DATA_PARALLEL = os.environ.get("UNI_OPT_DATA_PARALLEL", "0") == "1"
if DATA_PARALLEL and (_parallel != "0" or PHYSICAL != 0):
    raise ValueError("four full replicas require primary 0 and module partitioning disabled")
if _parallel not in ("0", "1") or (_parallel == "1" and PHYSICAL != 0):
    raise RuntimeError(f"{PARALLEL_SELECTOR}=1 requires physical GPU 0 as the primary device")


def pt_gpus():
    selected = os.environ.get(PT_GPU_SELECTOR, "0,3")
    if selected not in ("0,3", "0,1,2,3"):
        raise ValueError(f"{PT_GPU_SELECTOR} must be 0,3 or 0,1,2,3 in the registered order")
    return tuple(int(index) for index in selected.split(","))


PHYSICAL_GPUS = (0, 1, 2, 3) if DATA_PARALLEL else pt_gpus() if _parallel == "1" else (PHYSICAL,)
VISIBLE = ",".join(map(str, PHYSICAL_GPUS))
ENCODER_3D_DEVICE = f"cuda:{PHYSICAL_GPUS.index(3)}" if _parallel == "1" else "cuda:0"
FP_ENCODER_DEVICE = "cuda:1" if len(PHYSICAL_GPUS) == 4 else "cuda:0"
LINE_HEAD_DEVICE = "cuda:2" if len(PHYSICAL_GPUS) == 4 else "cuda:0"


def fold_slots_per_gpu():
    slots = int(os.environ.get("UNI_OPT_FOLDS_PER_GPU", "2"))
    if not 1 <= slots <= 3:
        raise ValueError("UNI_OPT_FOLDS_PER_GPU must be between 1 and 3")
    return slots


def monitored_gpus():
    selected = os.environ.get("UNI_OPT_MONITORED_GPUS", VISIBLE).split(",")
    if (str(PHYSICAL) not in selected or not set(selected) <= UUIDS.keys()
            or len(selected) != len(set(selected))):
        raise ValueError("UNI_OPT_MONITORED_GPUS must identify distinct registered GPUs including the primary GPU")
    configured = tuple(int(index) for index in selected)
    return tuple(dict.fromkeys((*PHYSICAL_GPUS, *configured))) if _parallel == "1" else configured


def attempt_gpu(job):
    # The optimization dispatcher before the migration used physical GPU 2 only.
    physical = job.get("physical_gpu", 2)
    if type(physical) is not int or str(physical) not in UUIDS:
        raise ValueError("unknown physical GPU in the attempt record")
    if "gpu_uuid" in job and job["gpu_uuid"] != UUIDS[str(physical)]:
        raise ValueError("physical GPU and UUID differ in the attempt record")
    return physical


def gpu(physical=PHYSICAL):
    expected = UUIDS[str(physical)]
    row = subprocess.check_output(
        ["nvidia-smi", "-i", str(physical), "--query-gpu=uuid,memory.total,memory.used,memory.free",
         "--format=csv,noheader,nounits"], text=True, timeout=10).strip().split(", ")
    if row[0] != expected:
        raise RuntimeError(f"physical GPU {physical} UUID mismatch")
    return dict(uuid=expected, total=int(row[1])*2**20, used=int(row[2])*2**20, free=int(row[3])*2**20)


def environment(cuda, physical=PHYSICAL):
    if str(physical) not in UUIDS:
        raise ValueError("unregistered physical GPU")
    if _parallel == "1" and physical != PHYSICAL:
        raise ValueError(f"model-parallel workers require physical GPUs {VISIBLE} together")
    from scripts.run_ua3d_base_ptmid_r1 import environment as base_environment
    env = base_environment(False)
    env[SELECTOR] = str(physical)
    env[PARALLEL_SELECTOR] = _parallel
    if _parallel == "1":
        env[PT_GPU_SELECTOR] = VISIBLE
    env["CUDA_VISIBLE_DEVICES"] = (VISIBLE if physical == PHYSICAL else str(physical)) if cuda else ""
    return env


def _require_visibility():
    if (os.environ.get("CUDA_VISIBLE_DEVICES") != VISIBLE or
            os.environ.get("WORLD_SIZE") != "1" or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID"):
        raise RuntimeError(f"expected only physical GPU device(s) {VISIBLE} visible")


def _require_uuid():
    import torch
    if torch.cuda.device_count() != len(PHYSICAL_GPUS):
        raise RuntimeError("visible CUDA device count differs from the registered mapping")
    for logical, physical in enumerate(PHYSICAL_GPUS):
        ident = str(torch.cuda.get_device_properties(logical).uuid).removeprefix("GPU-")
        if "GPU-" + ident != UUIDS[str(physical)]:
            raise RuntimeError(f"cuda:{logical} does not map to the registered physical GPU {physical}")


def require_cuda():
    _require_visibility()
    _require_uuid()


def metadata():
    if DATA_PARALLEL:
        return dict(physical_gpu=PHYSICAL, uuid=UUID, device="cuda:0", parallelism="data_parallel",
                    physical_gpus=list(PHYSICAL_GPUS), gpu_uuids=[UUIDS[str(card)] for card in PHYSICAL_GPUS],
                    module_devices={"full_model_replicas": list(VISIBLE.split(","))})
    return dict(physical_gpu=PHYSICAL, uuid=UUID, device="cuda:0",
                physical_gpus=list(PHYSICAL_GPUS), gpu_uuids=[UUIDS[str(card)] for card in PHYSICAL_GPUS],
                module_devices=dict(o8="cuda:0", encoder3d=ENCODER_3D_DEVICE,
                                    fp_encoder=FP_ENCODER_DEVICE, line_head=LINE_HEAD_DEVICE))


def initialize():
    from src.modules.ua3d_stability import configure
    _require_visibility()
    policy = configure("DET")
    _require_uuid()
    return dict(numerical=policy, **metadata())


def place_model(model):
    if DATA_PARALLEL:
        raise RuntimeError("data parallelism requires full-model replicas on all four cards")
    model.to("cuda:0")
    if _parallel == "1":
        model.encoder3d.to(ENCODER_3D_DEVICE)
    if len(PHYSICAL_GPUS) == 4:
        model.fp_encoder.to(FP_ENCODER_DEVICE)
        model.line_head.to(LINE_HEAD_DEVICE)
    return model
