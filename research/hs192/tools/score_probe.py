"""Read clocks from one fresh target of the site run_case.py harness."""
import argparse
import csv
import json
import math
from pathlib import Path


def read_json(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def fresh_clocks(target, deadline):
    run = target / "run"
    settings = target / "settings.txt"
    if not settings.is_file():
        raise ValueError("Missing target settings. A fresh run cannot be established.")
    if any(line.startswith("SCFT_MATILDA_CHECKPOINT_RESTORE=") for line in settings.read_text().splitlines()):
        raise ValueError("Resumed target. Use the cumulative checkpoint ledger for this trajectory.")
    clock = read_json(target / "outer-clock.json")
    outer = read_json(target.parent / "outer.json") if target.name == "target" else {}
    offset = outer.get("target_native_offset_s", clock.get("native_start_offset_s"))
    if offset is None or not math.isfinite(offset) or offset < 0:
        raise ValueError("Missing finite preflight-to-native offset. Supply the actual cold clock.")
    solver = read_json(run / "solver.json")
    path = run / "stability-events.csv"
    events = []
    if path.is_file():
        with path.open() as f:
            events = list(csv.DictReader(f))
    def stamp(row):
        return offset + float(row["native_seconds"])
    updates = sorted({int(row["candidate_update"]) for row in events if row["event"] == "candidate_exported"})
    candidates = []
    for u in updates:
        rows = [row for row in events if int(row["candidate_update"]) == u]
        times = {row["event"]: stamp(row) for row in rows}
        product = read_json(run / f"candidate-u{u}" / "solver.json")
        ready = product.get("time_to_export_s")
        if ready is not None:
            ready = offset + float(ready)
        if ready is not None and (not math.isfinite(ready) or ready < 0):
            raise ValueError("Invalid candidate export clock")
        # The publication event follows the directory rename on atomic exporters.
        available = None if ready is None else max(ready, times["candidate_exported"])
        confirmed = (solver.get("stable_verified") is True and solver.get("stable_candidate_update") == u
                     and "plus100" in times and "plus200" in times and available is not None)
        candidates.append(dict(update=u, candidate_s=times.get("candidate"), exported_event_s=times["candidate_exported"],
                               fields_s=available, metadata_export_s=ready, plus100_s=times.get("plus100"),
                               plus200_s=times.get("plus200"), hold_confirmed=confirmed,
                               within_probe_s=None if available is None else available <= deadline))
    return dict(target=str(target), deadline_s=deadline,
                event_file_present=path.is_file(), solver_summary_present=bool(solver),
                first_native_s=next((stamp(r) for r in events if r["event"] == "native_pair"), None),
                launcher_elapsed_s=outer.get("total_launcher_s", clock.get("launcher_elapsed_s")),
                last_update=solver.get("updates"), last_closure=solver.get("closure_rms"),
                last_exchange=solver.get("exchange_rms"), candidates=candidates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path, help="Target with settings.txt, outer-clock.json and run/")
    parser.add_argument("--deadline", type=float, default=180)
    args = parser.parse_args()
    if not math.isfinite(args.deadline) or args.deadline <= 0:
        parser.error("Expected positive finite seconds")
    print(json.dumps(fresh_clocks(args.target, args.deadline), indent=2, allow_nan=False))
