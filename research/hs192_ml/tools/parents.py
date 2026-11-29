"""Rebuild the bundled additive hard-sphere parent library with fixed diameters."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy.special import ndtr, ndtri

ROOT = Path(__file__).resolve().parents[1]
MU, SIGMA = 35.7, 3.38
SEEDS = (11731, 22573, 35419, 47843)


def diameters(uniform):
    """Inverse CDF of the number-normal distribution conditioned on |z| <= 2."""
    return MU + SIGMA * ndtri(ndtr(-2) + (ndtr(2) - ndtr(-2)) * uniform)


def build(exe, dest, seed, phi, side, sweeps):
    target = dest / f"parent_{seed}.npz"
    if target.exists():
        raise FileExistsError(target)
    var = SIGMA**2 * (1 - 4*np.exp(-2)/np.sqrt(2*np.pi)/(ndtr(2)-ndtr(-2)))
    mean_volume = np.pi / 6 * (MU**3 + 3*MU*var)
    count = round(side**3 * phi / mean_volume)
    ds = diameters((np.arange(count) + 0.5)/count)
    with tempfile.TemporaryDirectory() as work:
        directory = Path(work)
        np.savetxt(directory/"diam.dat", ds, fmt="%.12f")
        result = subprocess.run([str(exe), str(directory/"diam.dat"), str(side), str(seed),
                                 str(sweeps), str(directory/"out.csv")],
                                check=True, text=True, capture_output=True)
        table = np.loadtxt(directory/"out.csv", delimiter=",", skiprows=1)
    np.savez_compressed(target, xyz=table[:, :3], diameter=table[:, 3],
                        L=side, seed=seed, phi=phi)
    data = dict(seed=seed, N=count, L_nm=side, target_phi=phi,
                actual_phi=float(np.pi*np.sum(ds**3)/(6*side**3)), sweeps=sweeps,
                initialization_and_move_log=result.stderr.strip())
    target.with_suffix(".json").write_text(json.dumps(data, indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("executable", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--phi", type=float, default=.50)
    p.add_argument("--side", type=float, default=307.2)
    p.add_argument("--sweeps", type=int, default=1800)
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    for seed in args.seeds:
        build(args.executable.resolve(), args.output, seed, args.phi, args.side, args.sweeps)
