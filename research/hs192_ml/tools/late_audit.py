"""Compare native rebuilds along matched exploratory FP64 continuations."""

import argparse
from collections import Counter
import csv
from pathlib import Path

import numpy as np

from corpus_dispatch import put_json, read_json
from replay_case import array


def rms(values):
    return float(np.sqrt(np.mean(np.abs(values)**2)))


def metric(native, hybrid, name, scale, wall, pore):
    a, b = (array(path, name) * scale for path in (native, hybrid))
    delta = b - a
    return {"difference_rms": rms(delta), "difference_max": float(np.max(np.abs(delta))),
            "real_bias": float(delta.real.mean()), "imag_bias": float(delta.imag.mean()),
            "pore_rms": rms(delta[pore]), "wall_rms": rms(delta[wall]),
            "worst_face_rms": max(rms(np.take(delta, selection, axis=axis))
                                  for axis in range(3) for selection in (range(4), range(-4, 0))),
            "native_rms": rms(a), "relative_to_native_rms": rms(delta) / max(rms(a), 1e-6)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("native", type=Path)
    cli.add_argument("hybrid", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    phases = {}
    for u in (10, 50, 100, 200):
        native, hybrid = [root / f"run/exploratory-fp64-rebuilds/u{u}" for root in (args.native, args.hybrid)]
        if not (native / "force.json").is_file() or not (hybrid / "force.json").is_file():
            continue
        meta = read_json(native / "force.json")
        if not all(read_json(path / "force.json")["fp64"] for path in (native, hybrid)):
            raise ValueError("An exploratory checkpoint was exported without native FP64")
        mask = array(native, "density_np").real / (meta["C"] * meta["Nr"])
        wall = (mask > .1) & (mask < .9)
        pore = mask <= .1
        names = ("density_ps", "density_pmma", "force_pressure", "force_plus", "force_minus")
        scales = [1 / (meta["C"] * meta["Nr"])] * 2 + [1 / meta["C"]] * 3
        phases[u] = {key: metric(native, hybrid, key, scale, wall, pore)
                     for key, scale in zip(names, scales, strict=True)}
    trace = args.hybrid / "run/hsml-evaluations.csv"
    events = []
    if trace.is_file():
        with trace.open() as stream:
            events = list(csv.DictReader(stream))
    clocks = {name: read_json(path / "outer-clock.json").get("launcher_elapsed_s")
              for name, path in (("native", args.native), ("hybrid", args.hybrid))}
    put_json(args.output, {"kind": "exploratory matched FP64 restart", "physical_qualification": False,
                           "evaluator_counts": dict(Counter(row["event"] for row in events)),
                           "events": events, "outer_seconds": clocks, "native_rebuild_pair": phases})


if __name__ == "__main__":
    main()
