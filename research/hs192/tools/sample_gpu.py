"""Collect per-process GPU memory and host peak RSS on a dedicated Linux GPU."""
import argparse
import csv
import json
import os
import resource
import subprocess
from pathlib import Path
from time import monotonic


def sample(args):
    import pynvml as nv

    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    nv.nvmlInit()
    try:
        device = nv.nvmlDeviceGetHandleByUUID(args.gpu)
        if nv.nvmlDeviceGetComputeRunningProcesses(device) or nv.nvmlDeviceGetGraphicsRunningProcesses(device):
            raise RuntimeError(f"Assigned GPU {args.gpu} is occupied")
        start = monotonic()
        baseline = nv.nvmlDeviceGetMemoryInfo(device).used
        peak, board_peak, valid = 0, baseline, 0
        foreign = set()
        separate_namespace = os.uname().nodename.split(".")[0] == "glados" and not os.getenv("MATILDA_DIRECT_DEVICE_HOST")
        with (args.out / "vram-samples.csv").open("x", newline="", buffering=1) as f:
            writer = csv.writer(f)
            writer.writerow(("elapsed_s", "resident_bytes", "device_used_bytes", "elapsed_from_monotonic_s", "rss_bytes"))
            with subprocess.Popen(command) as child:
                native_pid = None if separate_namespace else child.pid
                status = Path(f"/proc/{child.pid}/status")
                while True:
                    now = monotonic()
                    procs = nv.nvmlDeviceGetComputeRunningProcesses(device)
                    graphics = nv.nvmlDeviceGetGraphicsRunningProcesses(device)
                    if native_pid is None and len(procs) == 1:
                        native_pid = procs[0].pid
                    foreign.update(p.pid for p in procs if p.pid != native_pid)
                    foreign.update(p.pid for p in graphics if p.pid != native_pid)
                    if foreign and child.poll() is None:
                        child.terminate()
                    used = next((p.usedGpuMemory for p in procs if p.pid == native_pid), None)
                    if isinstance(used, int) and 0 < used < 2**63:
                        valid += 1
                        peak = max(peak, used)
                    else:
                        used = None
                    board = nv.nvmlDeviceGetMemoryInfo(device).used
                    board_peak = max(board_peak, board)
                    try:
                        rss = next((int(line.split()[1])*1024 for line in status.read_text().splitlines()
                                    if line.startswith("VmRSS:")), None)
                    except FileNotFoundError:
                        rss = None
                    writer.writerow((now-start, used, board, now, rss))
                    try:
                        code = child.wait(timeout=.020)
                        break
                    except subprocess.TimeoutExpired:
                        continue
        result = dict(method="NVML exclusive-device process residency" if separate_namespace else "NVML process residency",
                      pid=child.pid, nvml_pid=native_pid, interval_ms=20, valid_samples=valid,
                      peak_bytes=peak, board_baseline_bytes=baseline, board_peak_bytes=board_peak,
                      peak_rss_bytes=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss*1024,
                      other_gpu_processes=sorted(foreign), returncode=code,
                      complete=bool(valid and not foreign and code==0))
        (args.out/"vram.json").write_text(json.dumps(result, indent=2)+"\n")
        return code or (0 if result["complete"] else 2)
    finally:
        nv.nvmlShutdown()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("command", nargs=argparse.REMAINDER)
    raise SystemExit(sample(cli.parse_args()))
