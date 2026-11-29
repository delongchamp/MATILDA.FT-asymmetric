"""Run a cold HS192 experimental arm, including any seed and fallback cost."""

import time

COLD = time.monotonic()

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from corpus_dispatch import put_json

SUITE = Path(__file__).resolve().parents[2] / "hs192/tools"
SEEDER = Path(__file__).with_name("infer_seed.py")
sys.path.insert(0, str(SUITE))
from qualification_audit import read_run
from score_probe import fresh_clocks


def setting(name, value):
    return ["--set", name, str(value)]


def limits(fixture):
    cfg = json.loads((fixture / "case.json").read_text())
    return {"pmma": cfg["polymer_fraction_of_accessible_volume"]["PMMA"],
            "pitch": cfg["pitch_nm"], "chiN": cfg["chiN"]}


def in_domain(values, domain):
    return all(domain[name][0] <= value <= domain[name][1] for name, value in values.items())


def policy_file(args, value):
    return str((args.policy.parent / value).resolve())


def native_residual(run):
    force = run / "run"
    meta = json.loads((force / "force.json").read_text())
    if not meta["fp64"]:
        raise ValueError("Seed residual guard requires a native FP64 evaluation")
    metrics = {}
    for label, name in (("pressure", "force_pressure"), ("exchange", "force_minus")):
        values = np.load(force / (name + ".npy"), mmap_mode="r", allow_pickle=False)
        metrics[label] = float(np.sqrt(np.mean(np.abs(values)**2)) / meta["C"])
    if not all(np.isfinite(value) for value in metrics.values()):
        raise ValueError("Nonfinite native initial force")
    return metrics


def launcher(args, output, budget, extra, *, research=False):
    source = args.research_source if research else args.native_source
    binary = source / "matilda.ft" if research else args.native_binary
    command = [sys.executable, "-u", str(SUITE / "run_case.py"), str(args.fixture), str(output),
               "--source", str(source), "--binary", str(binary), "--gpu", args.gpu,
               "--recipe", "reference" if args.arm == "R" else "HS192",
               "--budget", str(budget), "--export-margin", "16", *extra]
    env = os.environ.copy()
    if research:
        candidates = list(args.ml_python.parent.parent.glob("lib/python*/site-packages/torch/lib"))
        if len(candidates) != 1:
            raise ValueError("The experiment needs one local PyTorch runtime directory")
        env["LD_LIBRARY_PATH"] = ":".join(filter(None, (str(candidates[0]), env.get("LD_LIBRARY_PATH"))))
    subprocess.run(command, check=True, timeout=budget + 10, env=env)


def prepare_seed(args, policy):
    output = args.output
    pred_name = args.seed_kind or policy["seed"]["method"]
    if pred_name == "interface":
        return [], {"mode": "interface"}
    seed = output / "predicted-seed"
    model = policy["seed"].get("table" if pred_name == "table" else "weights")
    if (pred_name != "zero" and not args.transfer_probe and "domain" in policy["seed"]
            and not in_domain(limits(args.fixture), policy["seed"]["domain"])):
        return [], {"mode": "interface", "fallback": "outside validation envelope"}
    command = [str(args.ml_python), str(SEEDER), "predict", str(args.fixture), str(seed),
               "--mode", pred_name, "--dtype", policy["seed"].get("dtype", "fp32"),
               "--gain", str(policy["seed"].get("gain", 1))]
    if pred_name != "zero":
        command.extend(("--weights", policy_file(args, model)))
    try:
        if pred_name == "network":
            memory = output / "seed-memory"
            memory.mkdir()
            command = [sys.executable, str(SUITE / "sample_gpu.py"), "--gpu", args.gpu,
                       "--out", str(memory), "--", *command]
        with (output / "seed.log").open("w") as stream:
            subprocess.run(command, check=True, timeout=75, stdout=stream, stderr=subprocess.STDOUT)
        options = ["--seed", str(seed)]
        if "guard" in policy["seed"] or args.initial_only:
            launcher(args, output / "seed-probe", 70, ["--mode", "force-probe", "--precision", "0", *options])
            initial = native_residual(output / "seed-probe")
            if any(initial[key] > value for key, value in policy["seed"].get("guard", {}).items()):
                return [], {"mode": "interface", "fallback": "native initial force guard", "predicted_initial": initial}
            return options, {"mode": pred_name, "predicted_initial": initial}
        return options, {"mode": pred_name}
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        return [], {"mode": "interface", "fallback": str(error)}


def clocks(result, offset):
    scored = fresh_clocks(result, 180)
    outer = json.loads((result / "outer-clock.json").read_text())
    solver = json.loads((result / "run/solver.json").read_text())
    completed = next((row for row in scored["candidates"] if row["hold_confirmed"]), None)
    extra = {}
    if completed:
        held = max(completed["plus200_s"], outer["native_start_offset_s"] + solver["time_to_export_s"])
        extra = {"candidate_fields_s": offset + completed["fields_s"], "held_fields_s": offset + held}
    return {"pre_solve_s": offset, "launcher_s": outer["launcher_elapsed_s"],
            "cold_exit_s": offset + outer["launcher_elapsed_s"], "timing": scored, **extra}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixture", "output", "policy"):
        parser.add_argument(name, type=Path)
    for name in ("native-source", "native-binary", "research-source", "ml-python"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--arm", choices=("A", "B", "C", "D", "R"), required=True)
    parser.add_argument("--budget", type=int, default=480)
    parser.add_argument("--seed-kind", choices=("interface", "zero", "table", "network"))
    parser.add_argument("--seed-gain", type=float)
    parser.add_argument("--cadence", type=int, choices=(1, 2, 4, 8))
    parser.add_argument("--initial-only", action="store_true")
    parser.add_argument("--shadow", action="store_true")
    parser.add_argument("--transfer-probe", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    os.environ.update(CUDA_VISIBLE_DEVICES=args.gpu, MATILDA_DIRECT_DEVICE_HOST="1")
    policy = json.loads(args.policy.read_text())
    if args.seed_gain is not None:
        policy["seed"]["gain"] = args.seed_gain
    record = {"arm": args.arm, "gpu": args.gpu, "status": "failed", "policy": str(args.policy)}
    try:
        extra = []
        if args.arm in ("B", "D") or args.seed_kind:
            extra, record["seed"] = prepare_seed(args, policy)
        if args.initial_only:
            probe = args.output / "seed-probe"
            if not probe.exists():
                launcher(args, probe, 70, ["--mode", "force-probe", "--precision", "0", *extra])
            record.update(status="initial-only", initial=native_residual(probe))
            return
        if args.transfer_probe:
            extra += ["--steps", "20", "--unset", "STABLE_ENDPOINT"] + setting("DIAGNOSTIC_FP64_AT", 10)
        seed_extra = list(extra)
        live = args.arm in ("C", "D")
        if args.arm == "R":
            extra.extend(("--precision", "0"))
        if live:
            hybrid = policy["hybrid"]
            extra += setting("HSML_PLUGIN", policy_file(args, hybrid["plugin"]))
            extra += setting("HSML_WEIGHTS", policy_file(args, hybrid["weights"]))
            if hybrid["dtype"] == "fp16":
                extra += setting("HSML_HALF", 1)
            if args.shadow:
                extra += setting("HSML_SHADOW", 1)
            else:
                extra += setting("HSML_EARLY_UPDATES", args.cadence or hybrid["cadence"])
                extra += setting("HSML_MAX_FORCE_ERROR", hybrid["max_force_error"])
        output = args.output / "solve"
        offset = time.monotonic() - COLD
        try:
            if args.budget - offset <= 20:
                raise ValueError("The preflight consumed the cold budget")
            launcher(args, output, int(args.budget - offset), extra, research=live)
        except subprocess.SubprocessError as error:
            offset = time.monotonic() - COLD
            if not live or args.budget - offset <= 20:
                raise
            record["native_process_restart"] = str(error)
            output = args.output / "native-recovery"
            launcher(args, output, int(args.budget - offset), seed_extra)
        record["active_solve"] = output.name
        record.update(clocks(output, offset))
        if args.transfer_probe:
            with (output / "run/stages.csv").open() as stream:
                record["observed_fp64_handover"] = any(row["phase"] == "fp64_density_done" for row in csv.DictReader(stream))
            record["probe_peak"] = json.loads((output / "run/vram.json").read_text())
        trace = args.output / "solve/run/hsml-evaluations.csv"
        if trace.is_file():
            with trace.open() as stream:
                record["evaluator_events"] = dict(Counter(row["event"] for row in csv.DictReader(stream)))
        if any(row["hold_confirmed"] for row in record["timing"]["candidates"]):
            gates = read_run(args.fixture, output)
            record.update(status="native_held" if gates["exact_gates"] else "audit_failed",
                          peak=gates["peak"])
        elif args.transfer_probe:
            record["status"] = "transfer-probe" if record["observed_fp64_handover"] else "transfer-incomplete"
        else:
            record["status"] = "censored"
    finally:
        record["elapsed_s"] = time.monotonic() - COLD
        put_json(args.output / "arm.json", record)


if __name__ == "__main__":
    main()
