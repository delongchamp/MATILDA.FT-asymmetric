"""Score predictions on the exact frozen potentials of native validation cases."""

import argparse
from pathlib import Path
import json
import time

import numpy as np
import torch

from model import enforce_mobile_inventory
from train_model import DENSITIES, POTENTIALS, array, load_json, records

PHASES = ("seed", "transition-before", "transition-after", "native-pair", "first-eligible", "candidate", "hold")


def load_case(corpus, row):
    case = corpus / "cases" / str(row["draw_id"])
    cfg = load_json(case / "fixture/case.json")
    run = case / "solve/run"
    mask = array(run, "np_fraction")
    mean_available = 1 - mask.mean()
    fraction = cfg["polymer_fraction_of_accessible_volume"]
    totals = tuple(mean_available * fraction[key] for key in ("PS", "PMMA"))
    return cfg, run / "native-training-states", mask, totals


def fit_local(corpus, train, rng):
    features, density = [], []
    for row in train:
        _, states, mask, totals = load_case(corpus, row)
        for name in ("seed", "transition-before", "first-eligible", "hold"):
            phase = states / name
            if not phase.is_dir():
                continue
            where = rng.integers(0, mask.size, 16384)
            potentials = [array(phase, field).ravel()[where] for field in POTENTIALS]
            physical = load_json(phase / "state.json")["polymer_fraction_from_raw_density"]
            densities = [array(phase, field).ravel()[where] * physical for field in DENSITIES]
            inputs = np.stack([part for field in potentials for part in (field.real, field.imag)] +
                              [mask.ravel()[where], np.full(len(where), totals[0]), np.full(len(where), totals[1])], 1)
            features.append(np.column_stack((np.ones(len(where)), inputs)))
            density.append(np.stack([part for field in densities for part in (field.real, field.imag)], 1))
    x = np.concatenate(features)
    y = np.concatenate(density)
    return np.linalg.solve(x.T @ x + np.eye(x.shape[1]) * 1e-7, x.T @ y)


def field_scores(raw, selector=None):
    field = raw if selector is None else raw[selector]
    if not field.size:
        return None
    magnitude = np.abs(field)
    return dict(rms=float(np.sqrt(np.mean(magnitude**2))), max=float(magnitude.max()),
                p95=float(np.quantile(magnitude, 0.95)),
                real_bias=float(field.real.mean()), imag_bias=float(field.imag.mean()))


def residual(a, b, wa, wb, mask, cfg):
    pressure = a.real + b.real + mask - 1
    nr, chi = cfg["reference_sites"], cfg["chiN"]
    coefficient = nr * (cfg["chi_PS_NP"] - cfg["chi_PMMA_NP"])
    exchange = nr * (wa.real - wb.real) - chi * (b.real - a.real) - coefficient * mask
    weight = np.clip(1 - mask, 0, 1)
    weight[weight < 0.1] = 0
    return dict(closure=float(np.sqrt(np.mean(pressure**2))),
                exchange=float(np.sqrt(np.sum(weight * exchange**2) / np.sum(weight)) / max(1, abs(chi))))


def verdict(values):
    return values["closure"] <= .002 and values["exchange"] <= .002


def score(cfg, native, predicted, potentials, mask, totals):
    labels = ("PS", "PMMA")
    difference = [p - n for p, n in zip(predicted, native, strict=True)]
    native_residual = residual(*native, *potentials, mask, cfg)
    approximate_residual = residual(*predicted, *potentials, mask, cfg)
    # At fixed fields the native W-dependent terms cancel. Report force differences in units of C.
    a, b = difference
    force = (1j * (a + b), 1j * (a + b), b - a)
    names = ("pressure", "flory_plus", "flory_minus")
    wall = (mask >= .1) & (mask <= .9)
    pore = mask < .1
    return dict(field={k: field_scores(value) for k, value in zip(labels, difference, strict=True)},
                force_over_C={name: field_scores(value) for name, value in zip(names, force, strict=True)},
                wall_force_over_C={name: field_scores(value, wall) for name, value in zip(names, force, strict=True)},
                pore_force_over_C={name: field_scores(value, pore) for name, value in zip(names, force, strict=True)},
                loading_error=[float(abs(field.mean() - desired)) for field, desired in zip(predicted, totals, strict=True)],
                native=native_residual, predicted=approximate_residual,
                false_pass=bool(verdict(approximate_residual) and not verdict(native_residual)),
                false_failure=bool(verdict(native_residual) and not verdict(approximate_residual)))


def predictions(model, dtype, features, totals, coefficients):
    x = torch.as_tensor(features, device="cuda")
    inventory = torch.tensor([totals], device="cuda", dtype=torch.float32)
    torch.cuda.synchronize()
    start = time.monotonic()
    y = model(x.unsqueeze(0).to(dtype))
    packed = enforce_mobile_inventory(y, inventory)
    torch.cuda.synchronize()
    delay = time.monotonic() - start
    local = torch.einsum("azxy,ab->bzxy", x, coefficients[1:]) + coefficients[0, :, None, None, None]
    cheap = enforce_mobile_inventory(local.unsqueeze(0), inventory)
    def as_complex(result):
        a, b, c, d = result.cpu().numpy()[0]
        return (a + 1j * b, c + 1j * d)
    return as_complex(packed), as_complex(cheap), delay


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("corpus", type=Path)
    cli.add_argument("training", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--dtype", choices=("fp16", "fp32"), default="fp32")
    cli.add_argument("--parents-limit", type=int, default=3)
    args = cli.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Frozen GPU inference requires CUDA")
    training = load_json(args.training / "train.json")
    wanted = set(training["training_draws"])
    sampled = [row for row in records(args.corpus, "train") if row["draw_id"] in wanted]
    validation = {}
    roster = set(training["validation_draws"])
    for row in records(args.corpus, "validation"):
        if row["draw_id"] in roster:
            validation.setdefault(row["parent"], row)
    device = torch.device("cuda")
    dtype = torch.float16 if args.dtype == "fp16" else torch.float32
    model = torch.jit.load(str(args.training / "model.pt"), map_location=device).to(dtype=dtype).eval()
    coefficients = torch.tensor(fit_local(args.corpus, sampled, np.random.default_rng(192)),
                                device=device, dtype=torch.float32)
    output = []
    torch.cuda.reset_peak_memory_stats()
    for row in list(validation.values())[:args.parents_limit]:
        cfg, states, mask, totals = load_case(args.corpus, row)
        for name in PHASES:
            state = states / name
            if not state.is_dir():
                continue
            provenance = load_json(state / "state.json")
            potentials = [array(state, field) for field in POTENTIALS]
            physical = provenance["polymer_fraction_from_raw_density"]
            native = [array(state, field) * physical for field in DENSITIES]
            input_data = np.stack([part for field in potentials for part in (field.real, field.imag)] +
                                  [mask, *[np.broadcast_to(amount, mask.shape) for amount in totals]], dtype=np.float32)
            with torch.inference_mode():
                neural, local, latency = predictions(model, dtype, input_data, totals, coefficients)
            result = dict(draw=row["draw_id"], parent=row["parent"], phase=name, fp64=provenance["fp64"],
                          update=provenance["update"], inference_s=latency,
                          network=score(cfg, native, neural, potentials, mask, totals),
                          local=score(cfg, native, local, potentials, mask, totals))
            output.append(result)
            print(json.dumps({"draw": result["draw"], "phase": name, "inference_s": latency,
                              "pressure_rms": result["network"]["force_over_C"]["pressure"]["rms"]}), flush=True)
    metadata = dict(dtype=args.dtype, validated=output, torch_reserved_peak=torch.cuda.max_memory_reserved(),
                    local_coefficients=coefficients.cpu().tolist())
    args.output.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
