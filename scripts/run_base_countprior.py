"""Serial CPU controller for the registered CountPrior experiment revisions."""
import argparse
from datetime import datetime, timedelta, timezone
import fcntl
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_ua3d_base_ptmid_r1 import environment, process_tree, read, write

CAMPAIGN = "ua3d_base_countprior_20261121"
ENTRY = Path(__file__).resolve()
EVALUATOR = ROOT / "scripts/base_countprior_eval.py"
PHASES = ("fit", "freeze", "test", "audit")
LIMITS = {"fit": (35, 18786), "test": (35, 5875)}


def stamp():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def budget(out, jobs):
    counts = {}
    for phase, (units, rows) in LIMITS.items():
        path = out / f"{phase}_progress.json"
        result = read(path) if path.is_file() else {"completed": 0, "rows": 0}
        done, seen = result["completed"], result["rows"]
        if not 0 <= done <= units or not 0 <= seen <= rows:
            raise ValueError(f"{phase} exceeds registered budget")
        counts[phase] = {"completed": done, "rows": seen, "unit_limit": units, "row_limit": rows}
    write(out / "budget.json", dict(**counts, pt_updates=0, gradient_updates=0, gpu_seconds=0,
                                     phase_starts=[j["kind"] for j in jobs], loader_workers=0, cpu_threads=1))
    return counts


def sample(out, phase):
    pss = 0
    for pid in process_tree(os.getpid()):
        try:
            lines = Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines()
        except (FileNotFoundError, ProcessLookupError):
            continue
        pss += sum(int(line.split()[1]) * 1024 for line in lines if line.startswith(("Pss:", "SwapPss:")))
    available = next(int(s.split()[1]) * 1024 for s in Path("/proc/meminfo").read_text().splitlines()
                     if s.startswith("MemAvailable:"))
    disk = shutil.disk_usage(ROOT).free
    with (out / "resources.jsonl").open("a") as stream:
        stream.write(json.dumps(dict(time_unix=time.time(), phase=phase, pss_swap_pss=pss,
                                     mem_available=available, disk_free=disk)) + "\n")
    if pss > 64 * 2**30 or available < 32 * 2**30 or disk < 256 * 2**30:
        raise RuntimeError("RAM or disk resource guard")


def run_phase(phase, rev, out, log, jobs):
    sample(out, phase)
    logpath = log / f"{phase}.log"
    command = [sys.executable, str(EVALUATOR), phase, rev]
    env = environment(False)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH"))))
    env["PYTHONUNBUFFERED"] = "1"
    started = time.time()
    with logpath.open("x") as stream:
        proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                start_new_session=True)
        job = dict(kind=phase, revision=rev, command=command, cwd=str(ROOT), log=str(logpath),
                   pid=proc.pid, started_unix=started, exit=None, physical_gpu=None)
        jobs.append(job)
        try:
            write(out / "jobs.json", jobs)
            while True:
                progress = budget(out, jobs)
                write(out / "status.json", dict(status="RUNNING", updated=stamp(), phase=phase, **progress))
                try:
                    proc.wait(timeout=2)
                    break
                except subprocess.TimeoutExpired:
                    sample(out, phase)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
            job.update(exit=proc.returncode, ended_unix=time.time())
            write(out / "jobs.json", jobs)
            counts = budget(out, jobs)
    if proc.returncode:
        raise RuntimeError(f"{phase} exited {proc.returncode}, see {logpath}")
    if phase in LIMITS and (counts[phase]["completed"], counts[phase]["rows"]) != LIMITS[phase]:
        raise ValueError(f"Incomplete {phase} evidence")


def controller(rev, out, log, window):
    pane = os.environ["TMUX_PANE"]
    identity = subprocess.check_output(["tmux", "display-message", "-pt", pane, "#S:#W"], text=True).strip()
    if identity != f"Uni-Poly:{window}" or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Dedicated CPU-only tmux window required")
    if out.exists() or log.exists():
        raise FileExistsError(f"Output or log root already exists for {rev}")
    out.mkdir(parents=True, exist_ok=False)
    log.mkdir(parents=True, exist_ok=False)
    jobs = []
    phase = "prepare"
    with (out / "writer.lock").open("x") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock.write(f"{os.getpid()}\n")
        lock.flush()
        try:
            write(out / "clock.json", dict(launch=stamp(), launch_unix=time.time(), cwd=str(ROOT),
                                           pane=pane, pid=os.getpid(), argv=sys.argv))
            write(out / "jobs.json", jobs)
            snapshot = out / "source_snapshot"
            snapshot.mkdir()
            sources = [ROOT / "CURRENT_PLAN.md", ENTRY, EVALUATOR, ROOT / "scripts/base_count_kernel.py"]
            if rev == "r2":
                sources.append(ROOT / "scripts/base_periodic_kernel.py")
            for source in sources:
                shutil.copy2(source, snapshot / source.name)
            for phase in PHASES:
                run_phase(phase, rev, out, log, jobs)
            write(out / "status.json", dict(status="COMPLETE_PENDING_REVIEW", updated=stamp(), phase="delivery",
                                             independent_review="PENDING", **budget(out, jobs)))
        except BaseException:
            write(out / "failure.json", dict(phase=phase, error=traceback.format_exc(), time=stamp()))
            write(out / "status.json", dict(status="STOPPED", phase=phase, updated=stamp()))
            raise


def launch(rev, out, log, window):
    if out.exists() or log.exists():
        raise FileExistsError(f"Output or log root already exists for {rev}")
    names = subprocess.check_output(["tmux", "list-windows", "-t", "Uni-Poly", "-F", "#W"], text=True)
    if window in names.splitlines():
        raise RuntimeError(f"tmux window {window} already exists")
    # The pane starts only after tmux has installed the hook that records its OS exit.
    channel = "countprior-" + uuid.uuid4().hex
    command = shlex.join(["env", "CUDA_VISIBLE_DEVICES=", "OMP_NUM_THREADS=1", "MKL_NUM_THREADS=1",
                          "OPENBLAS_NUM_THREADS=1", "NUMEXPR_NUM_THREADS=1", "PYTHONDONTWRITEBYTECODE=1",
                          sys.executable, str(ENTRY), "controller", rev])
    shell = shlex.join(["tmux", "wait-for", channel]) + " && exec " + command
    pane = subprocess.check_output(["tmux", "new-window", "-dP", "-F", "#{pane_id}", "-t", "Uni-Poly",
                                    "-n", window, "-c", str(ROOT), shell], text=True).strip()
    subprocess.run(["tmux", "set-option", "-w", "-t", pane, "remain-on-exit", "on"], check=True)
    observer = shlex.join([sys.executable, str(ENTRY), "observe", rev, pane])
    subprocess.run(["tmux", "set-hook", "-w", "-t", pane, "pane-died",
                    "run-shell " + shlex.quote(observer)], check=True)
    subprocess.run(["tmux", "wait-for", "-S", channel], check=True)
    print(f"Uni-Poly:{window} ({pane})", flush=True)


def observe(pane, out, window):
    fmt = "#S|#W|#{pane_id}|#{pane_pid}|#{pane_dead}|#{pane_dead_status}|#{pane_dead_signal}"
    fields = subprocess.check_output(["tmux", "display-message", "-pt", pane, fmt], text=True).strip().split("|")
    if fields[:3] != ["Uni-Poly", window, pane] or fields[4] != "1":
        raise ValueError("Dead pane identity mismatch")
    clock = read(out / "clock.json")
    if clock["pid"] != int(fields[3]) or clock["pane"] != pane:
        raise ValueError("Recorded controller identity mismatch")
    code = int(fields[5]) if fields[5] else -int(fields[6])
    with (out / "pane_exit.json").open("x") as stream:
        json.dump(dict(pane=pane, pid=clock["pid"], exit=code, observed_unix=time.time()), stream, indent=2)
        stream.write("\n")


def interrupted(signum, frame):
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("launch", "controller", "observe"))
    parser.add_argument("revision", choices=("r1", "r2"))
    parser.add_argument("pane", nargs="?")
    args = parser.parse_args()
    output = ROOT / "results" / CAMPAIGN / args.revision
    logs = ROOT / "logs" / CAMPAIGN / args.revision
    name = "COUNTPRIOR-" + args.revision
    if args.action == "launch":
        launch(args.revision, output, logs, name)
    elif args.action == "controller":
        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGHUP, interrupted)
        controller(args.revision, output, logs, name)
    else:
        observe(args.pane, output, name)
