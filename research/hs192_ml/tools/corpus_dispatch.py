"""Claim native corpus draws from one durable queue using idle GPUs on either host."""

import argparse
import csv
from contextlib import ExitStack
import ctypes
from datetime import datetime, timezone
import errno
import fcntl
import json
import os
from pathlib import Path
import select
import shutil
import socket
import subprocess
import sys
import tempfile
import time

import numpy as np
import pynvml as nv

SUITE = Path(__file__).resolve().parents[2] / "hs192"
sys.path.insert(0, str(SUITE / "tools"))
from qualification_audit import read_run
from score_probe import fresh_clocks, read_json

PROGRESS = ("queued", "running", "finished")
GIB = 2**30


def put_json(path, record):
    temporary = path.with_name("." + path.name + ".partial")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def archive_case(scratch, final, row, reserve_bytes):
    size = sum(p.stat().st_size for p in scratch.rglob("*") if p.is_file())
    row["scratch_bytes"] = size
    free = shutil.disk_usage(final.parent).free
    if free < size + reserve_bytes:
        row.update(status="platter_budget_exhausted", free_bytes=free)
        return
    before = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=f".{final.name}-", dir=final.parent) as folder:
        incoming = Path(folder) / "product"
        shutil.copytree(scratch, incoming)
        row["archive_s"] = time.monotonic() - before
        put_json(incoming / "record.json", row)
        if final.exists():
            raise FileExistsError(final)
        incoming.rename(final)


def recover(root):
    """Reconcile abandoned claims after the coordinator has joined its workers."""
    queue = root / "queue"
    for request in sorted((queue / "running").glob("*.json")):
        finished = queue / "finished" / request.name
        final = root / "cases" / request.stem
        if final.is_dir():
            row = read_json(final / "record.json")
            if row.get("draw_id") != int(request.stem):
                raise ValueError(f"Invalid durable archive for {request.stem}")
            put_json(finished, row)
            request.unlink()
        elif finished.is_file():
            request.unlink()
        else:
            request.rename(queue / "queued" / request.name)
        print(f"Reconciled abandoned claim {request.stem}", flush=True)


def enqueue(root, cohort):
    population = root / "population"
    register = read_json(population / "registered-draws.json")
    cases = {row["draw_id"]: row for row in map(json.loads, (population / "attempts.jsonl").open())}
    for state in PROGRESS:
        (root / "queue" / state).mkdir(parents=True, exist_ok=True)
    queued = {int(p.stem) for state in ("queued", "running") for p in (root / "queue" / state).glob("*.json")}
    finished = {int(p.stem): read_json(p) for p in (root / "queue/finished").glob("*.json")}
    existing = set(finished) | queued
    if cohort == "pilot":
        selected = [i for i in register["pilot"] if i not in existing]
    else:
        selected = []
        for split, spec in register["cohorts"].items():
            quota = spec["target"] if cohort == "nominal" else {"train": 24, "validation": 8, "test": 0}[split]
            held = sum(row["split"] == split and row["status"] == "native_held" for row in finished.values())
            pending = sum(cases[key]["split"] == split for key in queued)
            remaining = max(0, quota - held - pending)
            available = [i for i in spec["nominal"] + spec["reserve"] if i not in existing]
            selected.extend(available[:remaining])
    for draw in selected:
        row = cases[draw]
        assert row["status"] == "accepted"
        put_json(root / "queue" / "queued" / f"{draw}.json", row)
    print(f"{cohort} added {len(selected)} draws", flush=True)


def running_on(device):
    return {p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(device)} | {
        p.pid for p in nv.nvmlDeviceGetGraphicsRunningProcesses(device)
    }


def pidfd(pid):
    if hasattr(os, "pidfd_open"):
        return os.pidfd_open(pid)
    if os.uname().machine not in ("aarch64", "x86_64"):
        return None
    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.syscall(ctypes.c_long(434), ctypes.c_int(pid), ctypes.c_uint(0))
    if fd >= 0:
        return fd
    failure = ctypes.get_errno()
    if failure in (errno.ESRCH, errno.EPERM, errno.ENOSYS):
        return None
    raise OSError(failure, os.strerror(failure))


def idle(device, queue=None):
    while users := running_on(device):
        if queue is not None and not any((queue / "queued").glob("*.json")):
            return False
        with ExitStack() as stack:
            poller = select.poll()
            for pid in users:
                try:
                    fd = pidfd(pid)
                except (ProcessLookupError, PermissionError):
                    continue
                if fd is None:
                    continue
                stack.callback(os.close, fd)
                poller.register(fd, select.POLLIN)
            # Recheck NVML after process exits and bound the wait for persistent or inaccessible PIDs.
            poller.poll(15_000)
    return True


def claim(queue):
    for item in sorted((queue / "queued").glob("*.json")):
        claimed = queue / "running" / item.name
        try:
            item.rename(claimed)
        except FileNotFoundError:
            continue
        return claimed
    return None


def native_product(args, request, scratch):
    raw = scratch / "geometry"
    raw.mkdir()
    np.savetxt(raw / "particles.csv",
               np.column_stack((request["xyz_nm"], np.array(request["proposed_diameter_nm"]) / 2)),
               delimiter=",", header="x_nm,y_nm,z_nm,radius_nm", comments="", fmt="%.10f")
    case = f"HS192-{request['draw_id']}"
    fixture, run = scratch / "fixture", scratch / "solve"
    env = os.environ | {"MATILDA_DIRECT_DEVICE_HOST": "1", "OPENBLAS_NUM_THREADS": "1",
                        "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    subprocess.run([sys.executable, str(SUITE / "tools/make_case.py"), str(raw), str(fixture),
                    "--grid", "192", "--box-nm", str(request["side_nm"]),
                    "--label", case, "--dose-nm", "1.5", "--seed", "interface"], env=env, check=True)
    put_json(fixture / "draw.json", request)
    command = [sys.executable, str(SUITE / "tools/run_case.py"), str(fixture), str(run),
               "--source", str(args.source), "--binary", str(args.binary),
               "--gpu", args.gpu, "--gpu-model", args.model,
               "--recipe", "HS192", "--budget", "480", "--export-margin", "18",
               "--set", "HSML_CAPTURE", "1"]
    if request["draw_id"] in args.detailed:
        command.extend(("--set", "HSML_CAPTURE_REJECTED", "1"))
    with (scratch / "launcher.log").open("w") as log:
        result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        log = (scratch / "launcher.log").read_text()
        inner = run / "run/solver.log"
        inner_log = inner.read_text()[-1024:] if inner.is_file() else ""
        if "is busy" in log or "is occupied" in inner_log or read_json(run / "run/vram.json").get("other_gpu_processes"):
            return {"status": "interrupted_by_other_gpu_process", "launcher_rc": result.returncode}
        return {"status": "solver_error", "launcher_rc": result.returncode, "end_log": log[-1024:] + inner_log}
    clock = fresh_clocks(run, 180)
    endpoints = [candidate for candidate in clock["candidates"] if candidate["hold_confirmed"]]
    stages = run / "run/stages.csv"
    native_start = read_json(run / "outer-clock.json")["native_start_offset_s"]
    with stages.open() as stream:
        checks = [row for row in csv.DictReader(stream) if row["phase"].endswith("_check")]
    before_180 = [row for row in checks if float(row["seconds"]) + native_start <= 180]
    observer_by_update = {}
    for file in ("observer.csv", "diagnostic-observer.csv"):
        path = run / "run" / file
        if path.is_file():
            with path.open() as stream:
                observer_by_update.update((row["updates"], row) for row in csv.DictReader(stream))
    last = before_180[-1] if before_180 else {}
    snapshots = [read_json(path) for path in sorted((run / "run/native-training-states").glob("*/state.json"))]
    config = read_json(fixture / "case.json")
    row = dict(status="censored", case=case, clock=clock, phase_states=snapshots,
               check_at_180={**last, **observer_by_update.get(last.get("updates"), {})},
               pmma_pore_fraction=config["polymer_fraction_of_accessible_volume"]["PMMA"],
               vram=read_json(run / "run/vram.json"), native=read_json(run / "manifest.json"),
               independently_audited=False)
    if endpoints:
        audit = read_run(fixture, run)
        row["status"] = "native_held" if audit["exact_gates"] else "audit_failed"
        row["endpoint_audit"] = {key: {k: v for k, v in audit[key].items() if k != "path"}
                                 for key in ("candidate", "hold")}
        if not {"seed", "candidate", "hold"}.issubset({state["phase"] for state in snapshots}):
            row["status"] = "capture_incomplete"
    return row


def collect(args):
    nv.nvmlInit()
    try:
        device = nv.nvmlDeviceGetHandleByUUID(args.gpu)
        assert nv.nvmlDeviceGetName(device) == args.model
        queue = args.root / "queue"
        (args.root / "cases").mkdir(exist_ok=True)
        lock = Path("/tmp") / f"hsml-{args.gpu}.lock"
        with lock.open("a") as reservation:
            fcntl.flock(reservation, fcntl.LOCK_EX)
            while any((queue / "queued").glob("*.json")):
                if not idle(device, queue):
                    break
                draw = claim(queue)
                if draw is None:
                    break
                request = read_json(draw)
                final = args.root / "cases" / draw.stem
                started = time.monotonic()
                identity = dict(draw_id=request["draw_id"], split=request["split"],
                                parent=request["parent_seed"], host=socket.gethostname(),
                                gpu=args.gpu, gpu_model=args.model,
                                start_utc=datetime.now(timezone.utc).isoformat())
                try:
                    with tempfile.TemporaryDirectory(prefix=f"hsml-{draw.stem}-", dir="/tmp") as folder:
                        scratch = Path(folder)
                        result = native_product(args, request, scratch)
                        if result["status"] == "interrupted_by_other_gpu_process":
                            draw.rename(queue / "queued" / draw.name)
                            print(json.dumps(identity | result), flush=True)
                            continue
                        identity.update(result, run_and_audit_s=time.monotonic() - started)
                        archive_case(scratch, final, identity, args.reserve_gib * GIB)
                except Exception as error:
                    identity.update(status="producer_error", error=str(error))
                put_json(queue / "finished" / draw.name, identity)
                draw.unlink()
                print(json.dumps({k: identity.get(k) for k in ("draw_id", "gpu", "status", "scratch_bytes")}), flush=True)
                if identity["status"] == "platter_budget_exhausted":
                    return 2
    finally:
        nv.nvmlShutdown()
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="task", required=True)
    init = sub.add_parser("enqueue")
    init.add_argument("root", type=Path)
    init.add_argument("cohort", choices=("pilot", "tranche32", "nominal"))
    recovery = sub.add_parser("recover-after-workers-exit")
    recovery.add_argument("root", type=Path)
    worker = sub.add_parser("worker")
    worker.add_argument("root", type=Path)
    worker.add_argument("--gpu", required=True)
    worker.add_argument("--model", required=True)
    worker.add_argument("--source", type=Path, required=True)
    worker.add_argument("--binary", type=Path, required=True)
    worker.add_argument("--reserve-gib", type=float, default=16)
    worker.add_argument("--detailed", type=int, nargs="*", default=[19210000, 19220000])
    args = parser.parse_args()
    if args.task == "enqueue":
        enqueue(args.root, args.cohort)
        return 0
    elif args.task == "recover-after-workers-exit":
        recover(args.root)
        return 0
    return collect(args)


if __name__ == "__main__":
    raise SystemExit(main())
