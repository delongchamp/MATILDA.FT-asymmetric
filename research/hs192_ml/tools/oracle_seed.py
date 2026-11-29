"""Prepare privileged exact and perturbed native seeds from a held same-case endpoint."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

FIELDS = ("w_pressure", "w_flory_plus", "w_flory_minus")


def prepare(held_run, destination, seed):
    results = json.loads((held_run / "solver.json").read_text())
    if not results["stable_verified"]:
        raise ValueError(f"Privileged source is missing its verified hold: {held_run}")
    for arm in ("exact", "perturbed"):
        (destination / arm).mkdir(parents=True)
    for name in FIELDS:
        native = np.load(held_run / "auxiliary" / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        assert native.ndim == 3 and native.dtype == np.dtype("<c16") and np.isfinite(native).all()
        native.tofile(destination / "exact" / f"{name}.raw")
        if name == "w_flory_minus":
            component_rms = np.sqrt(np.mean(np.abs(native - native.mean())**2))
            smooth = gaussian_filter(np.random.default_rng(seed).standard_normal(native.shape),
                                     sigma=4, mode="wrap")
            smooth -= smooth.mean()
            scale = 0.01 * component_rms
            smooth *= scale / np.sqrt(np.mean(smooth**2))
            native = native + smooth
        native.tofile(destination / "perturbed" / f"{name}.raw")
    metadata = dict(source=str(held_run), source_update=results["updates"], rng_seed=seed,
                    perturbed_component="real w_flory_minus", rms_fraction=0.01,
                    spatial_rms=float(component_rms), perturbation_rms=float(scale),
                    perturbation_mean=float(smooth.mean()), filter_sigma_voxels=4,
                    gauge="source native gauge with zero-mean additive perturbation",
                    axis_order="ZYX", dtype="<c16")
    (destination / "seed.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("held_run", type=Path)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--seed", type=int, required=True)
    args = cli.parse_args()
    prepare(args.held_run, args.destination, args.seed)
