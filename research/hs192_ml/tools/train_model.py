"""Train initial HS192 seed and density models with parent-exclusive native labels."""

import argparse
from collections import defaultdict, OrderedDict
from itertools import zip_longest
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from model import PeriodicUNet, SharedDensity

SEEDS = ("w_pressure", "w_flory_plus", "w_flory_minus")
POTENTIALS = ("w_ps", "w_pmma")
DENSITIES = ("density_ps", "density_pmma")


def load_json(path):
    return json.loads(path.read_text())


def records(root, split):
    rows = [load_json(path) for path in sorted((root / "queue/finished").glob("*.json"))]
    return [row for row in rows if row["split"] == split and row["status"] == "native_held"]


def by_parent(rows):
    parents = defaultdict(list)
    for row in rows:
        parents[row["parent"]].append(row)
    return [row for group in zip_longest(*parents.values()) for row in group if row is not None]


def array(directory, name):
    return np.load(directory / (name + ".npy"), allow_pickle=False, mmap_mode="r")


def periodic_patch(values, selection):
    if values.ndim == 0:
        return np.full(tuple(map(len, selection)), values, dtype=np.float32)
    return values[np.ix_(*selection)]


def channels(fields, selection):
    values = []
    for field in fields:
        patch = periodic_patch(np.asarray(field), selection)
        values.append(patch.real)
        if np.iscomplexobj(field):
            values.append(patch.imag)
    return np.stack(values).astype(np.float32, copy=False)


class Patches:
    def __init__(self, root, mode, cases, core, seed, extra_pairs=None):
        self.root, self.mode, self.core = root, mode, core
        self.halo = PeriodicUNet.halo
        self.rng = np.random.default_rng(seed)
        self.data = OrderedDict()
        self.examples = []
        self.extra = []
        for row in cases:
            case = root / "cases" / str(row["draw_id"])
            if mode == "seed":
                self.examples.append((case, "hold"))
            else:
                phases = {state["phase"] for state in row["phase_states"] if state["status"] == "accepted"}
                self.examples.extend((case, phase) for phase in sorted(phases))
        if extra_pairs:
            known = {row["draw_id"] for row in cases}
            for entry in load_json(extra_pairs):
                if entry["draw_id"] not in known:
                    raise ValueError("An extra density pair is outside the selected training cases")
                case = root / "cases" / str(entry["draw_id"])
                self.extra.append((case, extra_pairs.parent / entry["state"]))

    def lookup(self, case, phase):
        key = (case, phase)
        if key in self.data:
            self.data.move_to_end(key)
            return self.data[key]
        fixture, run = case / "fixture", case / "solve/run"
        cfg = load_json(fixture / "case.json")
        shape = tuple(cfg["shape_zyx"])
        mask = array(run, "np_fraction")
        fraction = cfg["polymer_fraction_of_accessible_volume"]["PMMA"]
        inventory = (1 - mask.mean()) * np.array([1 - fraction, fraction], dtype=np.float32)
        if self.mode == "seed":
            analytic = np.memmap(fixture / "initial_aux/w_flory_minus.raw", mode="r", dtype="<c16", shape=shape)
            inputs = (mask, analytic.real, fraction, cfg["chiN"] / 10, cfg["pitch_nm"])
            targets = tuple(array(run / "auxiliary", name) for name in SEEDS)
            scale = 1
        else:
            state = phase if isinstance(phase, Path) else run / "native-training-states" / phase
            inputs = (*[array(state, field) for field in POTENTIALS], mask, inventory[0], inventory[1])
            targets = tuple(array(state, field) for field in DENSITIES)
            scale = load_json(state / "state.json")["polymer_fraction_from_raw_density"]
        payload = (shape, inputs, targets, scale, mask)
        self.data[key] = payload
        if len(self.data) > 16:
            self.data.popitem(last=False)
        return payload

    def sample(self, index=None):
        if index is None and self.extra and self.rng.random() < .2:
            sample = self.extra[self.rng.integers(len(self.extra))]
        else:
            sample = self.examples[self.rng.integers(len(self.examples)) if index is None else index]
        shape, fields, references, scale, mask = self.lookup(*sample)
        start = (self.rng.integers(np.array(shape) // 4) * 4).tolist()
        expanded = [np.arange(i - self.halo, i + self.core + self.halo) % n for i, n in zip(start, shape, strict=True)]
        center = [np.arange(i, i + self.core) % n for i, n in zip(start, shape, strict=True)]
        x = channels(fields, expanded)
        y = channels(references, center) * scale
        if self.mode == "seed":
            y[4] -= periodic_patch(fields[1], center)
        silica = periodic_patch(mask, center).astype(np.float32, copy=False)
        return x, y, silica


class Deployment(nn.Module):
    def __init__(self, model, xmean, xstd, ymean, ystd):
        super().__init__()
        self.network = model
        for name, value in (("xmean", xmean), ("xstd", xstd), ("ymean", ymean), ("ystd", ystd)):
            self.register_buffer(name, torch.as_tensor(value).reshape(1, -1, 1, 1, 1))

    def forward(self, values):
        return self.network((values - self.xmean) / self.xstd) * self.ystd + self.ymean


def moments(patches):
    sides = ([], [])
    for repeat in range(16):
        x, y, _ = patches.sample(repeat % len(patches.examples))
        for data, rows in zip((x, y), sides, strict=True):
            axes = (1, 2, 3)
            rows.append(np.stack((data.mean(axis=axes), np.square(data).mean(axis=axes))))
    return [value for rows, floor in zip(sides, (1e-3, 1e-6), strict=True)
            for mean, mean_square in [np.mean(rows, axis=0)]
            for value in (mean, np.sqrt(np.maximum(mean_square - np.square(mean), floor**2)))]


def trial(model, patches, mode, device, optimizer=None):
    x, y, silica = patches.sample()
    x, y, silica = (torch.from_numpy(values).unsqueeze(0).to(device) for values in (x, y, silica))
    h, size = patches.halo, patches.core
    fitted = model(x)[..., h:h + size, h:h + size, h:h + size]
    error = fitted - y
    wall_weight = 1 + 4 * silica * (1 - silica)
    normal = model.ystd.float()
    normalized = (error / normal).square()
    loss = (normalized * wall_weight).mean()
    if mode == "density":
        a, b = error[:, :2], error[:, 2:]
        ref = max(float(normal[0, 2, 0, 0, 0]), 1e-3)
        loss = loss + 0.10 * ((a + b).square() + (a - b).square()).mean() / ref**2
    if optimizer:
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10)
        optimizer.step()
    return float(loss.detach()), float(error.detach().square().mean().sqrt())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("corpus", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--mode", choices=("seed", "density"), required=True)
    cli.add_argument("--width", type=int, default=4)
    cli.add_argument("--train-cases", type=int, default=8)
    cli.add_argument("--steps", type=int, default=600)
    cli.add_argument("--core", type=int, default=16)
    cli.add_argument("--additive", action="store_true")
    cli.add_argument("--shared", action="store_true")
    cli.add_argument("--extra-pairs", type=Path, help="Index of exact off-trajectory evaluations from training cases")
    cli.add_argument("--nested-under", type=Path, help="Keep the smaller training set as the exact prefix")
    args = cli.parse_args()
    if args.core % 4:
        cli.error("A core aligned to four voxels is required")
    if args.shared and args.mode != "density":
        cli.error("The shared per-chain model is a density evaluator")
    if args.extra_pairs and args.mode != "density":
        cli.error("Off-trajectory pairs require density training")
    if not torch.cuda.is_available():
        raise RuntimeError("HS192 training requires CUDA")
    torch.set_num_threads(2)
    torch.manual_seed(192)
    device = torch.device("cuda")
    train_rows = by_parent(records(args.corpus, "train"))
    valid_rows = by_parent(records(args.corpus, "validation"))
    if args.nested_under:
        smaller = load_json(args.nested_under)
        lookup = {row["draw_id"]: row for row in train_rows}
        prefix = [lookup[draw] for draw in smaller["training_draws"]]
        train_rows = prefix + [row for row in train_rows if row not in prefix]
        validation = {row["draw_id"]: row for row in valid_rows}
        valid_rows = [validation[draw] for draw in smaller["validation_draws"]]
    train_rows = train_rows[:args.train_cases]
    if len(train_rows) < args.train_cases or not valid_rows:
        raise ValueError("Requested held training subset and a validation subset are required")
    assert not {r["parent"] for r in train_rows}.intersection(r["parent"] for r in valid_rows)
    train = Patches(args.corpus, args.mode, train_rows, args.core, 1, args.extra_pairs)
    valid = Patches(args.corpus, args.mode, valid_rows, args.core, 2)
    scales = moments(train)
    network = SharedDensity(args.width, args.additive) if args.shared else PeriodicUNet(
        len(scales[0]), len(scales[2]), args.width, args.additive)
    model = Deployment(network, *scales).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    args.output.mkdir(parents=True, exist_ok=False)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    best = float("inf")
    curves = []
    for step in range(1, args.steps + 1):
        model.train()
        loss, rms = trial(model, train, args.mode, device, optimizer)
        if step == 1 or step % 60 == 0 or step == args.steps:
            model.eval()
            # Fix validation crops across training checkpoints.
            valid.rng = np.random.default_rng(2)
            with torch.inference_mode():
                results = [trial(model, valid, args.mode, device) for _ in range(12)]
            validation, validation_rms = np.mean(results, axis=0).tolist()
            record = dict(step=step, train_loss=loss, train_rms=rms, validation_loss=validation,
                          validation_rms=validation_rms, elapsed_s=time.monotonic() - start)
            curves.append(record)
            print(json.dumps(record, allow_nan=False), flush=True)
            if validation < best:
                best = validation
                first = torch.zeros(1, len(scales[0]), 32, 32, 32, device=device)
                traced = torch.jit.trace(model, first)
                traced.save(str(args.output / "model.pt"))
    info = dict(mode=args.mode, width=args.width, additive=args.additive, shared=args.shared, core=args.core, halo=train.halo,
                training_draws=[r["draw_id"] for r in train_rows], validation_draws=[r["draw_id"] for r in valid_rows],
                validation_crop_source="Fixed seed 2", cutoffs="Architecture selection remains a validation pilot",
                extra_pairs=len(train.extra), train_s=time.monotonic() - start, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(), curve=curves)
    (args.output / "train.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
