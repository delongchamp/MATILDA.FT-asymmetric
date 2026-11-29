"""Export research corrections through MATILDA's native complex128 seed interface."""

import time

COLD = time.monotonic()

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "hs192/tools"))
from make_case import RG, XI, fields, particle_table

NAMES = ("w_pressure", "w_flory_plus", "w_flory_minus")
EDGES = np.hstack(([-100], np.linspace(-5, 20, 126), [100]))


def load_config(fixture):
    return json.loads((fixture / "case.json").read_text())


def feature_maps(fixture, cfg):
    particles = np.asarray(particle_table(fixture / "particles.csv") / RG, dtype=np.float32).astype(np.float64) * RG
    box = float(np.float32(cfg["box_lengths_nm"][0] / RG)) * RG
    width = float(np.float32(XI / RG)) * RG
    mask, distance = fields(particles, cfg["shape_zyx"][0], box, width)
    analytic = np.memmap(fixture / "initial_aux/w_flory_minus.raw", mode="r", dtype="<c16",
                        shape=tuple(cfg["shape_zyx"]))
    assert abs(mask.mean() - cfg["native_diffuse_silica_fraction"]) < 1e-8
    return mask, distance, analytic


def fit_table(corpus, draws, output):
    training = np.zeros((len(EDGES) - 1, 3), dtype=np.complex128)
    counts = np.zeros(len(EDGES) - 1)
    for draw in draws:
        case = corpus / "cases" / str(draw)
        row = json.loads((case / "record.json").read_text())
        if row["split"] != "train" or row["status"] != "native_held":
            raise ValueError("The wall table accepts held training parents only")
        fixture = case / "fixture"
        config = load_config(fixture)
        _, distance, analytic = feature_maps(fixture, config)
        indices = np.clip(np.searchsorted(EDGES, distance.ravel(), side="right") - 1, 0, len(counts) - 1)
        counts += np.bincount(indices, minlength=len(counts))
        for i, name in enumerate(NAMES):
            values = np.load(case / "solve/run/auxiliary" / f"{name}.npy", mmap_mode="r", allow_pickle=False)
            if name == "w_flory_minus":
                values = values - analytic
            training[:, i] += (np.bincount(indices, values.real.ravel(), minlength=len(counts)) +
                                1j * np.bincount(indices, values.imag.ravel(), minlength=len(counts)))
    populated = counts > 0
    table = training[populated] / counts[populated, None]
    centers = ((EDGES[1:] + EDGES[:-1]) / 2)[populated]
    out = dict(draws=draws, distance_nm=centers.tolist(), real=table.real.tolist(),
               imag=table.imag.tolist(), counts=counts[populated].tolist())
    output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


def predict_network(fixture, cfg, weights, dtype):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("The learned seed requires CUDA")
    torch.set_num_threads(2)
    mask, _, analytic = feature_maps(fixture, cfg)
    channels = (mask, analytic.real, cfg["polymer_fraction_of_accessible_volume"]["PMMA"],
                cfg["chiN"] / 10, cfg["pitch_nm"])
    values = np.stack([np.broadcast_to(entry, mask.shape) for entry in channels], dtype=np.float32)
    precision = torch.float16 if dtype == "fp16" else torch.float32
    torch.cuda.reset_peak_memory_stats()
    model = torch.jit.load(str(weights), map_location="cpu").to(device="cuda", dtype=precision).eval()
    start = time.monotonic()
    with torch.inference_mode():
        result = model(torch.tensor(values, device="cuda", dtype=precision).unsqueeze(0))
        corrections = result.float().squeeze(0).cpu().numpy().astype(np.float64)
    return [a + 1j * b for a, b in zip(corrections[::2], corrections[1::2], strict=True)], {
        "forward_and_transfer_s": time.monotonic() - start,
        "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved()
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest="task", required=True)
    fit = subs.add_parser("fit-table")
    fit.add_argument("corpus", type=Path)
    fit.add_argument("output", type=Path)
    fit.add_argument("draws", type=int, nargs="+")
    deploy = subs.add_parser("predict")
    deploy.add_argument("fixture", type=Path)
    deploy.add_argument("output", type=Path)
    deploy.add_argument("--mode", choices=("zero", "table", "network"), required=True)
    deploy.add_argument("--weights", type=Path)
    deploy.add_argument("--dtype", choices=("fp32", "fp16"), default="fp32")
    deploy.add_argument("--gain", type=float, default=1.0)
    args = cli.parse_args()
    if args.task == "fit-table":
        fit_table(args.corpus, args.draws, args.output)
        return
    cfg = load_config(args.fixture)
    mode = args.mode
    shape = tuple(cfg["shape_zyx"])
    result = []
    detail = {}
    if mode != "zero":
        if args.weights is None:
            cli.error("The chosen seed method requires weights")
        if mode == "network":
            result, detail = predict_network(args.fixture, cfg, args.weights, args.dtype)
        else:
            _, distance, _ = feature_maps(args.fixture, cfg)
            table = json.loads(args.weights.read_text())
            xs = table["distance_nm"]
            real, imag = np.array(table["real"]).T, np.array(table["imag"]).T
            result = [np.interp(distance, xs, a) + 1j * np.interp(distance, xs, b)
                      for a, b in zip(real, imag, strict=True)]
        if any(field.shape != shape or not np.isfinite(field).all() for field in result):
            raise ValueError("The predicted seed contains invalid values")
    args.output.mkdir(parents=True)
    for index, name in enumerate(NAMES):
        original = args.fixture / "initial_aux" / (name + ".raw")
        corrected = args.output / (name + ".raw")
        if mode == "zero":
            shutil.copyfile(original, corrected)
        else:
            native = np.memmap(original, mode="r", dtype="<c16", shape=shape)
            np.asarray(native + args.gain * result[index], dtype="<c16").tofile(corrected)
    detail.update(mode=mode, gain=args.gain, dtype=args.dtype, weights=str(args.weights),
                  python_to_seed_s=time.monotonic() - COLD)
    (args.output / "prediction.json").write_text(json.dumps(detail, indent=2) + "\n")


if __name__ == "__main__":
    main()
