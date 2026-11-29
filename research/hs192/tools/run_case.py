"""Run a registered SCFT fixture with one outer Linux process-group deadline."""

import time
LAUNCH_START = time.monotonic()

import argparse
from hashlib import file_digest, new as digest
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys


PACKET = Path(__file__).resolve().parents[1]
INPUTS = ("case.json", "empc4.in", "particles.csv", "particles.matilda")
RECIPES = {"F1": "tmid128-winner.env", "HS192": "hs192-winner.env", "reference": "reference128-fp64.env"}


def wait_for_baseline_window(output):
    if output.name.startswith(("HS02-", "HS03-", "HS04-", "HS05-", "HS06-")):
        pause = PACKET / "logs/HS01-extension.active"
        waited = time.monotonic()
        while pause.is_file():
            time.sleep(2)
        return time.monotonic() - waited
    return 0.0


def registration(path):
    case = json.loads((path / "case.json").read_text())
    deck = (path / "empc4.in").read_text()
    lines = [line.split() for line in deck.splitlines() if line.strip()]
    chains = [tokens for tokens in lines if tokens[:2] == ["molecule", "linear"]]
    assert len(chains) == 2
    for tokens, declared, name in zip(chains, case["linear_molecules"], ("PS", "PMMA"), strict=True):
        assert tokens[2] == "phi" and abs(float(tokens[3]) - declared["fraction"]) < 1e-13
        assert int(tokens[4]) == len(declared["blocks"])
        blocks = [[tokens[i + 1], int(tokens[i])] for i in range(5, len(tokens), 2)]
        assert blocks == declared["blocks"] and declared["name"] == name
        assert abs(declared["fraction"] - case["polymer_fraction_of_accessible_volume"][name]) < 1e-13
    assert abs(sum(float(tokens[3]) for tokens in chains) - 1) < 1e-13
    grid = next(tokens for tokens in lines if tokens[0] == "grid")
    assert [int(n) for n in grid[:0:-1]] == case["shape_zyx"]
    lengths = next(tokens for tokens in lines if tokens[0] == "boxLengths")
    assert all(math.isclose(float(length) * case["Rg_ref_nm"], physical, rel_tol=1e-12)
               for length, physical in zip(lengths[1:], case["box_lengths_nm"], strict=True))
    assert all(physical > 0 and math.isclose(physical / n, case["pitch_nm"], rel_tol=1e-12)
               for n, physical in zip(case["shape_zyx"][::-1], case["box_lengths_nm"], strict=True))
    particles = [tokens for tokens in lines if tokens[:2] == ["molecule", "HParticle"]]
    assert len(particles) == bool(case["n_particles"])
    if particles:
        assert int(particles[0][3]) == case["n_particles"] and lines.index(particles[0]) < lines.index(chains[0])
    return case, deck


def checked_gpu(uuid, expected_model="Quadro RTX 8000"):
    args = ["nvidia-smi", "-i", uuid]
    identity = subprocess.check_output(args + ["--query-gpu=uuid,name,driver_version,memory.total,clocks.current.sm,clocks.current.memory,pstate",
                                               "--format=csv"], text=True)
    observed, name, *_ = identity.splitlines()[1].split(", ")
    if (uuid, expected_model) != (observed, name):
        raise ValueError(f"Expected {uuid} to be {expected_model}, found {identity}")
    procs = subprocess.check_output(args + ["--query-compute-apps=pid", "--format=csv,noheader"], text=True)
    if procs.strip():
        raise RuntimeError(f"GPU {uuid} is busy")
    return identity


def launch(args, cold_start):
    case, deck = registration(args.case_dir)
    hardware = checked_gpu(args.gpu, args.gpu_model)
    devices = args.gpu
    root = args.output.resolve()
    binary = args.binary.resolve(strict=True)
    revision = subprocess.check_output(["git", "-C", str(args.source.resolve(strict=True)), "rev-parse", "HEAD"], text=True).strip()
    work, run = root / "work", root / "run"
    work.mkdir()
    for filename in INPUTS:
        src = args.case_dir / filename
        if src.exists():
            shutil.copyfile(src, work / filename)
    if args.steps is not None:
        deck, changed = re.subn(r"^run vt \d+$", f"run vt {args.steps}", deck, flags=re.MULTILINE)
        assert changed == 1
        (work / "empc4.in").write_text(deck)
    (root / "hardware.csv").write_text(hardware)
    settings = dict(line.split("=", 1) for line in (PACKET / "evidence" / RECIPES[args.recipe]).read_text().splitlines()
                    if line and not line.startswith("#"))
    depth = str(args.depth) if args.depth is not None else settings["SCFT_MATILDA_ANDERSON"]
    for name in args.unset:
        settings.pop("SCFT_MATILDA_" + name, None)
    settings.update(dict(("SCFT_MATILDA_" + key, value) for key, value in args.set))
    settings.setdefault("SCFT_MATILDA_SAVE_HOLD_FIELDS", "1")
    settings.update(SCFT_MATILDA_MODE=args.mode, SCFT_MATILDA_RUN_ID=root.name,
                    SCFT_MATILDA_ANDERSON=depth)
    if args.precision is not None:
        settings["SCFT_MATILDA_FP32_BOND"] = args.precision
    if args.mode != "observe" or "SCFT_MATILDA_PREPARE_STAGE" in settings:
        settings.pop("SCFT_MATILDA_STABLE_ENDPOINT", None)
    settings.pop("SCFT_MATILDA_STOP_ON_CLOSURE", None)
    if args.coordinates == "full":
        settings.pop("SCFT_MATILDA_FIELD_COORDS", None)
    else:
        settings["SCFT_MATILDA_FIELD_COORDS"] = args.coordinates
    if not args.fixed:
        seed = (args.seed or (args.case_dir / "initial_aux")).resolve(strict=True)
        settings["SCFT_MATILDA_AUX_INPUT"] = str(seed)
        for name in ("w_pressure.raw", "w_flory_plus.raw", "w_flory_minus.raw"):
            if (seed / name).stat().st_size != 16 * math.prod(case["shape_zyx"]):
                raise ValueError(f"Wrong size for {seed / name}")
    if args.fixed:
        fixed = args.fixed.resolve(strict=True)
        settings.update(SCFT_MATILDA_FIXED_DIR=str(fixed), SCFT_MATILDA_FIXED_COMPLEX="1")
        for name in ("w_ps.raw", "w_pmma.raw"):
            if (fixed / name).stat().st_size != 16 * math.prod(case["shape_zyx"]):
                raise ValueError(f"Wrong size for {fixed / name}")
    if args.checkpoint_at or args.checkpoint_after or args.restore:
        # Bind restarts to the registered geometry, seed declaration, and numerical settings.
        key = digest("sha256")
        for name in INPUTS:
            key.update((args.case_dir / name).read_bytes())
        checkpoint_settings = {k: v for k, v in settings.items() if k != "SCFT_MATILDA_RUN_ID"}
        key.update(json.dumps(checkpoint_settings, sort_keys=True).encode())
        key.update(revision.encode())
        settings["SCFT_MATILDA_CHECKPOINT_KEY"] = key.hexdigest()
    if args.checkpoint_at:
        settings["SCFT_MATILDA_CHECKPOINT_AT"] = str(args.checkpoint_at)
    if args.checkpoint_at or args.checkpoint_after:
        settings["SCFT_MATILDA_CHECKPOINT_SAVE"] = str(run / "state.checkpoint")
    if args.restore:
        settings["SCFT_MATILDA_CHECKPOINT_RESTORE"] = str(args.restore.resolve(strict=True))
    stop_rules = {"observe": "two full-grid FP64 native checks, or work/time cap",
                  "fixed": "fixed-state density replay", "force-probe": "single fixed-state force evaluation",
                  "mask": "immutable particle-rendering oracle", "pressure-probe": "frozen uniform pressure action"}
    if "SCFT_MATILDA_STABLE_ENDPOINT" in settings:
        stop_rules["observe"] = "export the first G01 candidate, verify at +100/+200, or censor at budget"
    with binary.open("rb") as stream:
        executable_sha256 = file_digest(stream, "sha256").hexdigest()
    context = {"revision": revision, "binary": str(binary), "binary_sha256": executable_sha256,
               "gpu": args.gpu, "case": case["case"],
               "recipe": args.recipe, "stop_rule": stop_rules[args.mode],
               "export_margin_s": args.export_margin, "checkpoint_requested_outer_s": args.checkpoint_after}
    (root / "manifest.json").write_text(json.dumps(context, indent=2) + "\n")
    dispatch = time.monotonic()
    preflight = dispatch - cold_start
    if args.mode == "observe":
        remaining = math.floor(args.budget - args.export_margin - preflight)
        if remaining < 1:
            raise RuntimeError("Preflight exhausted the outer solve window")
        settings["SCFT_MATILDA_OBSERVE_BUDGET_S"] = str(remaining)
    if args.checkpoint_after:
        remaining = math.floor(args.checkpoint_after - preflight)
        settings["SCFT_MATILDA_CHECKPOINT_SECONDS"] = str(max(1, remaining))
    settings_text = "\n".join(f"{key}={value}" for key, value in sorted(settings.items()))
    (root / "settings.txt").write_text(settings_text + "\n")
    env = {key: value for key, value in os.environ.items() if not key.startswith("SCFT_")}
    env.update(settings, CUDA_VISIBLE_DEVICES=devices, SCFT_RUN_DIR=str(run))
    env["LD_LIBRARY_PATH"] = ":".join(filter(None, ("/usr/local/cuda/lib64", env.get("LD_LIBRARY_PATH"))))
    host = os.uname().nodename.split(".")[0]
    sampler = Path(__file__).with_name("sample_gpu.py")
    application = [str(binary), "-device", "0", "-in", "empc4.in"]
    print(f"{root.name} on {host} {args.gpu}. {context['stop_rule']}", flush=True)
    cmd = [sys.executable, str(sampler), "--gpu", args.gpu, "--out", str(run), "--", *application]
    (root / "preflight-seconds.txt").write_text(f"{preflight}\n")
    run.mkdir()
    with (run / "solver.log").open("w") as log:
        result = subprocess.run(cmd, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
    if result.returncode == 0:
        required = {"observe": "solver.json", "force-probe": "force.json", "mask": "np_fraction.npy", "fixed": "fixed.json",
                    "pressure-probe": "pressure-events.csv"}
        if not (run / required[args.mode]).is_file():
            raise RuntimeError(f"Native {args.mode} did not produce {required[args.mode]}; see {run / 'solver.log'}")
    return result.returncode


def supervise(args, cold_start):
    root = args.output.resolve()
    deadline = cold_start + args.budget
    root.mkdir(parents=True)
    argv = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--worker-start", repr(cold_start)]
    worker = subprocess.Popen(argv, start_new_session=True)
    stop = None
    try:
        status = worker.wait(timeout=max(0, deadline - time.monotonic()))
    except (subprocess.TimeoutExpired, KeyboardInterrupt) as error:
        stop = time.monotonic()
        try:
            os.killpg(worker.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        worker.wait()
        status = 75 if isinstance(error, subprocess.TimeoutExpired) else 130
    finish = time.monotonic()
    value = lambda file: float(file.read_text()) if file.is_file() and file.stat().st_size else None
    native = value(root / "run/native-clock.txt")
    clock = {"outer_start_monotonic_s": cold_start, "deadline_monotonic_s": deadline,
             "launcher_elapsed_s": finish - cold_start, "hard_stop_s": None if stop is None else stop - cold_start,
             "preflight_s": value(root / "preflight-seconds.txt"), "native_start_monotonic_s": native,
             "native_start_offset_s": None if native is None else native - cold_start,
             "exit_code": status, "worker_pid": worker.pid}
    temporary = root / "outer-clock.json.tmp"
    temporary.write_text(json.dumps(clock, indent=2) + "\n")
    temporary.replace(root / "outer-clock.json")
    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--gpu-model", choices=("Quadro RTX 8000", "NVIDIA RTX A6000"), default="Quadro RTX 8000")
    parser.add_argument("--source",type=Path,required=True,help="Git source checkout used to build this binary")
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--recipe", choices=RECIPES, default="F1")
    parser.add_argument("--budget", type=int, default=180)
    parser.add_argument("--export-margin", type=int, default=8)
    parser.add_argument("--steps", type=int, help="limit the number of accepted updates")
    parser.add_argument("--mode", choices=("observe", "force-probe", "mask", "fixed", "pressure-probe"), default="observe")
    parser.add_argument("--coordinates", choices=("full", "projected", "reduced"), default="full")
    parser.add_argument("--precision", choices=("0", "1", "polish"))
    parser.add_argument("--depth", type=int, help="override the recipe's Anderson history depth")
    parser.add_argument("--seed", type=Path)
    parser.add_argument("--fixed", type=Path, help="paired native complex w_ps.raw and w_pmma.raw")
    checkpoint = parser.add_mutually_exclusive_group()
    checkpoint.add_argument("--checkpoint-at", type=int, help="save at an accepted update")
    checkpoint.add_argument("--checkpoint-after", type=int, help="save at the next check after this many seconds")
    parser.add_argument("--restore", type=Path)
    parser.add_argument("--worker-start", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--unset", action="append", default=[], metavar="NAME")
    parser.add_argument("--set", action="append", default=[], nargs=2, metavar=("NAME", "VALUE"))
    start = LAUNCH_START
    args = parser.parse_args()
    if args.budget <= args.export_margin or args.export_margin < 1:
        parser.error("The run budget must exceed the positive output reserve")
    if args.steps is not None and args.steps < 1:
        parser.error("A fixed-work run needs at least one update")
    if args.checkpoint_after is not None and not 0 < args.checkpoint_after < args.budget - args.export_margin:
        parser.error("The checkpoint time must precede the export window")
    if bool(args.fixed) != (args.mode == "fixed"):
        parser.error("A fixed-mode run requires exactly one frozen-input directory")
    if args.worker_start is not None:
        raise SystemExit(launch(args, args.worker_start))
    start += wait_for_baseline_window(args.output)
    raise SystemExit(supervise(args, start))
