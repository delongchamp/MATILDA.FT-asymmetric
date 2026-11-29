"""Check staged fields and summarize throughput before extending a native corpus."""

import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import shutil
import time

import numpy as np


def read(path):
    return json.loads(path.read_text())


def audit_case(case):
    record = read(case / "record.json")
    fixture, run = case / "fixture", case / "solve/run"
    summary = read(run / "solver.json")
    settings = read(fixture / "case.json")
    assert summary["stable_verified"] and summary["updates"] == summary["stable_candidate_update"] + 200
    shape = tuple(settings["shape_zyx"])
    result = {}
    for phase, endpoint in (("candidate", run / f"candidate-u{summary['stable_candidate_update']}"), ("hold", run)):
        state_dir = run / "native-training-states" / phase
        state = read(state_dir / "state.json")
        native = read(state_dir / "force.json")
        assert state["fp64"] and state["evaluator"] == "native" and state["status"] == "accepted"
        assert native["fp64"] and state["evaluation"] == native["density_evals"]
        result[phase] = dict(update=state["update"], evaluation=state["evaluation"], max_abs={})
        for field in ("ps", "pmma"):
            def load(folder, filename):
                return np.load(folder / filename, mmap_mode="r", allow_pickle=False)
            raw = load(state_dir, f"density_{field}.npy")
            fraction = load(endpoint, f"phi_{field}.npy")
            assert raw.dtype == np.dtype("<c16") and raw.shape == fraction.shape == shape
            error = np.max(np.abs(raw.real * state["polymer_fraction_from_raw_density"] - fraction))
            assert error <= 1e-12, (phase, field, error)
            result[phase]["max_abs"][field] = float(error)
            assert np.array_equal(load(state_dir, f"w_{field}.npy"), load(endpoint, f"w_{field}.npy"))
        for label in ("w_pressure", "w_flory_plus", "w_flory_minus"):
            assert np.array_equal(load(state_dir, f"{label}.npy"), load(endpoint / "auxiliary", f"{label}.npy"))
    return dict(draw=record["draw_id"], probe=result, input_device=record["gpu"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--level", choices=("pilot", "tranche32", "nominal"), required=True)
    args = cli.parse_args()
    ledger = [read(path) for path in sorted((args.root / "queue/finished").glob("*.json"))]
    if args.level == "pilot":
        register = read(args.root / "population/registered-draws.json")
        issued = set(register["pilot"])
        ledger = [row for row in ledger if row["draw_id"] in issued]
        assert {row["draw_id"] for row in ledger} == issued
    held = [row for row in ledger if row["status"] == "native_held"]
    counts = Counter(row["split"] for row in held)
    if not counts["train"] or not counts["validation"]:
        raise RuntimeError(f"Held training and validation pilot cases are required, observed {counts}")
    cases = args.root / "cases"
    sampled = [(next(row for row in held if row["split"] == split)["draw_id"])
               for split in ("train", "validation")]
    start = time.monotonic()
    readback = [audit_case(cases / str(draw)) for draw in sampled]
    durable_samples = time.monotonic() - start
    sizes = [row["scratch_bytes"] for row in held]
    projections = 100 * max(sizes)
    free_bytes = shutil.disk_usage(args.root).free
    if free_bytes < projections:
        raise RuntimeError(f"Platter has {free_bytes} bytes for an observed conservative projection of {projections}")
    starts = [datetime.fromisoformat(row["start_utc"]).timestamp() for row in held]
    finishes = [start + row["run_and_audit_s"] + row["archive_s"] for start, row in zip(starts, held, strict=True)]
    throughput = 3600 * len(held) / (max(finishes) - min(starts))
    record = dict(level=args.level, draws_attempted=len(ledger), by_status=dict(Counter(row["status"] for row in ledger)),
                  held_by_split=dict(counts), gpu_models=dict(Counter(row["gpu_model"] for row in held)),
                  independently_audited=sum(row["independently_audited"] for row in held), read_back=readback,
                  read_back_s=durable_samples, bytes=sum(sizes), largest_case_bytes=max(sizes),
                  max_case_projection_100_bytes=projections, free_bytes=free_bytes,
                  sample_throughput_held_per_h=throughput,
                  projected_compute_and_archive_h_for_100=100 / throughput,
                  mean_archive_s=float(np.mean([row["archive_s"] for row in held])),
                  mean_pmma_pore_fraction=float(np.mean([row["pmma_pore_fraction"] for row in held])),
                  counted_state_phases=dict(Counter(s["phase"] for row in held for s in row["phase_states"])),
                  held_draws=[row["draw_id"] for row in held])
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({key: record[key] for key in ("by_status", "held_by_split", "bytes", "read_back_s")}))


if __name__ == "__main__":
    main()
