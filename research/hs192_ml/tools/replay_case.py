"""Export native auxiliary seeds and audit immutable native field replays."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from corpus_dispatch import put_json, read_json
from infer_seed import NAMES


def array(folder, name):
    return np.load(folder / (name + ".npy"), mmap_mode="r", allow_pickle=False)


def seed(state, output):
    output.mkdir(parents=True, exist_ok=False)
    for field in NAMES:
        values = array(state, field)
        if values.dtype != np.dtype("<c16") or values.ndim != 3 or not np.isfinite(values).all():
            raise ValueError(f"Invalid native field {state / field}")
        values.tofile(output / (field + ".raw"))


def perturb(state, output, draw):
    seed(state, output)
    info = read_json(state / "force.json")
    aux = array(state, "w_flory_minus")
    force = array(state, "force_minus")
    amplitude = info["timesteps"][2] * float(np.sqrt(np.mean(np.abs(force)**2)))
    smooth = gaussian_filter(np.random.default_rng(draw).standard_normal(aux.shape), 4, mode="wrap")
    smooth -= smooth.mean()
    smooth *= amplitude / np.sqrt(np.mean(smooth**2))
    np.asarray(aux + smooth, dtype="<c16").tofile(output / "w_flory_minus.raw")
    put_json(output / "perturbation.json", {"draw_id": draw, "component": "real w_flory_minus",
             "amplitude_rms": amplitude, "amplitude_model": "native raw force RMS times exchange timestep",
             "smoothing_sigma_voxels": 4, "mean": float(smooth.mean())})


def compare(saved, restored, fixed, tol):
    meta = read_json(saved / "force.json")
    if meta["fp64"] != read_json(restored / "force.json")["fp64"]:
        raise ValueError("A strict force replay requires matching native precision")
    files = [path.stem for path in sorted(saved.glob("*.npy")) if (restored / path.name).is_file()]
    diffs = {}
    for name in files:
        first, other = array(saved, name), array(restored, name)
        error = first - other
        diffs[name] = {"max": float(np.max(np.abs(error))), "rms": float(np.sqrt(np.mean(np.abs(error)**2)))}
    for name in ("ps", "pmma"):
        error = array(restored, f"density_{name}").real / (meta["C"] * meta["Nr"]) - array(fixed, f"phi_{name}")
        diffs[f"fixed_fraction_{name}"] = {"max": float(np.max(np.abs(error))), "rms": float(np.sqrt(np.mean(error**2)))}
    with (saved / "partition.csv").open() as old, (restored / "partition.csv").open() as new:
        first, other = (list(csv.reader(stream)) for stream in (old, new))
    if first[0] != other[0] or len(first) != len(other):
        raise ValueError("Molecular partition layout changed")
    out = {index: float(abs(complex(*map(float, a[-2:])) - complex(*map(float, b[-2:]))))
           for index, (a, b) in enumerate(zip(first[1:], other[1:], strict=True))}
    passed = bool(diffs and max([row["max"] for row in diffs.values()] + list(out.values())) <= tol)
    return {"fp64": meta["fp64"], "tolerance": tol, "passed": passed,
            "field_difference": diffs, "partition_max_difference": out}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    extract = sub.add_parser("seed")
    extract.add_argument("input", type=Path)
    extract.add_argument("output", type=Path)
    probe = sub.add_parser("perturb")
    probe.add_argument("input", type=Path)
    probe.add_argument("output", type=Path)
    probe.add_argument("--draw", required=True, type=int)
    check = sub.add_parser("compare")
    for key in ("saved", "restored", "fixed", "output"):
        check.add_argument(key, type=Path)
    check.add_argument("--tolerance", type=float, default=1e-10)
    args = parser.parse_args()
    if args.stage == "seed":
        seed(args.input, args.output)
    elif args.stage == "perturb":
        perturb(args.input, args.output, args.draw)
    else:
        report = compare(args.saved, args.restored, args.fixed, args.tolerance)
        put_json(args.output, report)
        raise SystemExit(0 if report["passed"] else 2)


if __name__ == "__main__":
    main()
