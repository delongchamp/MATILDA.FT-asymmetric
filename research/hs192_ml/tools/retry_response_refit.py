"""Fit short normalized-absolute and exact-anchor differential HS192 models."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from corpus_dispatch import put_json, read_json
from model import PeriodicConv
from retry_response_screen import (EARLY_PAIRS, PHASES, differences, force_errors, infer, load_state,
                                   progress, rms)
from train_model import Patches, array, by_parent, channels, records


class Differential(nn.Module):
    def __init__(self, delta_scale, context_mean, context_scale, output_scale):
        super().__init__()
        self.spatial_response = PeriodicConv(4, 4, 3, bias=False)
        self.context_gate = nn.Conv3d(11, 4, 1)
        self.output = PeriodicConv(4, 4, 3, bias=False)
        for name, values in (('delta_scale', delta_scale), ('context_mean', context_mean),
                             ('context_scale', context_scale), ('output_scale', output_scale)):
            self.register_buffer(name, torch.as_tensor(values, dtype=torch.float32).reshape(1, -1, 1, 1, 1))

    def forward(self, x):
        response = self.spatial_response(x[:, :4] / self.delta_scale)
        gate = self.context_gate((x[:, 4:] - self.context_mean) / self.context_scale).sigmoid()
        return self.output(response * gate) * self.output_scale


def choose_core(rng, mask, core, pitch, particles, region):
    candidates = 4 * rng.integers(np.array(mask.shape) // 4, size=(128, 3))
    values = mask[tuple(candidates.T)]
    if region == 0:
        region_mask = (values >= .1) & (values <= .9)
    elif region == 1:
        delta = candidates[:, None, ::-1] * pitch - particles[None, :, :3]
        box = np.asarray(mask.shape[::-1]) * pitch
        delta -= box * np.rint(delta / box)
        gaps = np.linalg.norm(delta, axis=-1) - particles[:, 3]
        distance = np.partition(gaps, 1, axis=1)[:, :2]
        region_mask = (distance[:, 0] >= -.5) & (distance[:, 1] <= 4)
    else:
        region_mask = values < .01
    best = np.flatnonzero(region_mask)
    chosen = candidates[rng.choice(best) if len(best) else rng.integers(len(candidates))]
    return (chosen - 4 * (core // 8)) % mask.shape


class TrainingPatches:
    def __init__(self, corpus, rows, core, kind):
        self.corpus = corpus
        self.patches = Patches(corpus, 'density', rows, core, 37)
        self.core = core
        self.kind = kind
        self.halo = 24 if kind == 'absolute' else 2
        self.rng = np.random.default_rng(271)
        self.geometry = {}
        self.draws = [corpus / 'cases' / str(row['draw_id']) for row in rows]
        self.seen = set()

    def sample(self, index):
        case = self.draws[index % len(self.draws)]
        cycle = index // len(self.draws)
        phase_index = cycle + index + index // 4
        if case not in self.geometry:
            fixture = case / 'fixture'
            cfg = read_json(fixture / 'case.json')
            self.geometry[case] = (cfg['pitch_nm'], np.loadtxt(fixture / 'particles.csv', delimiter=',', skiprows=1))
        pitch, particles = self.geometry[case]
        if self.kind == 'absolute':
            phase = PHASES[phase_index % len(PHASES)]
        else:
            first_phase, phase = EARLY_PAIRS[phase_index % len(EARLY_PAIRS)]
        shape, fields, targets, scale, mask = self.patches.lookup(case, phase)
        start = choose_core(self.rng, mask, self.core, pitch, particles, index % 3)
        h = self.halo
        wide = [np.arange(a - h, a + self.core + h) % n for a, n in zip(start, shape, strict=True)]
        center = [np.arange(a, a + self.core) % n for a, n in zip(start, shape, strict=True)]
        y = channels(targets, center) * scale
        if self.kind == 'absolute':
            x = channels(fields, wide)
        else:
            _, opening, density, old_scale, _ = self.patches.lookup(case, first_phase)
            w0 = channels(opening[:2], wide)
            dw = channels(fields[:2], wide) - w0
            p0 = channels(density, wide) * old_scale
            x = np.concatenate((dw, w0, p0, channels(fields[2:], wide)))
            y -= channels(density, center) * old_scale
        self.seen.add((case.name, phase))
        return x, y, mask[np.ix_(*center)].astype(np.float32), phase


def statistics(loader, n):
    moments = [[], []]
    force_moments = {}
    for index in range(n):
        x, y, _, phase = loader.sample(index)
        force = np.concatenate((y[:2] + y[2:], y[2:] - y[:2]))
        force_moments.setdefault(phase, []).append(np.square(force, dtype=np.float64).mean(axis=(1, 2, 3)))
        for vector, data in zip(moments, (x, y), strict=True):
            v = data.astype(np.float64)
            vector.append((v.mean(axis=(1, 2, 3)), np.square(v).mean(axis=(1, 2, 3))))
    result = []
    for values, floor in zip(moments, (1e-4, 1e-5), strict=True):
        mean, square = np.mean(values, axis=0)
        result.append((mean, np.maximum((square - mean**2).clip(min=0)**.5, floor)))
    return (*result, {phase: np.maximum(np.mean(val, axis=0)**.5, 1e-4) for phase, val in force_moments.items()})


def force_loss(error, weight, scales):
    pressure = (error[:, :2] + error[:, 2:]) / scales[:, :2]
    exchange = (error[:, 2:] - error[:, :2]) / scales[:, 2:]
    return (weight * (.62 * pressure.square() + .38 * exchange.square())).mean()


def full_differential(model, first, next_state, mask, totals, dtype=torch.float32):
    torch.cuda.synchronize()
    pack_start = time.monotonic()
    dw = differences(next_state['w'], first['w'])
    fields = [part for field in (*dw, *first['w'], *first['phi']) for part in (field.real, field.imag)]
    values = torch.stack([*fields, mask, *[v.expand_as(mask) for v in totals]])[None].to(dtype)
    torch.cuda.synchronize()
    pack = time.monotonic() - pack_start
    start = time.monotonic()
    raw = model(values).float()[0]
    corrected = raw - raw.mean(dim=(1, 2, 3), keepdim=True)
    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    corrected = tuple(torch.complex(corrected[index], corrected[index + 1]) for index in (0, 2))
    predicted = tuple(a + delta for a, delta in zip(first['phi'], corrected, strict=True))
    return predicted, elapsed, pack, [float(value) for value in raw.mean(dim=(1, 2, 3))]


@torch.inference_mode()
def score(model, corpus, rows, kind, dtype, *, wide=False):
    report = []
    for row in rows:
        case = corpus / 'cases' / str(row['draw_id'])
        cfg = read_json(case / 'fixture/case.json')
        run = case / 'solve/run'
        states = run / 'native-training-states'
        mask = torch.as_tensor(np.asarray(array(run, 'np_fraction'), dtype=np.float32), device='cuda')
        totals = torch.tensor([cfg['expected_full_box_means'][key] for key in ('PS', 'PMMA')], device='cuda')
        wall = {'wall': (mask >= .1) & (mask <= .9), 'pore': mask < .1}
        state = None
        for phase in (PHASES if wide else ('seed', 'early', 'transition-before')):
            anchor, state = state, load_state(states, phase)
            if kind == 'absolute':
                predicted, timing = infer(model, dtype, state, mask, totals)
                state['prediction'] = predicted
                if anchor and anchor['meta']['fp64'] == state['meta']['fp64']:
                    anchored = tuple(old + step for old, step in zip(anchor['phi'],
                                     differences(predicted, anchor['prediction']), strict=True))
                    timing['anchored_force_over_C'] = force_errors(anchored, state['phi'], wall)
            else:
                if anchor is None or anchor['meta']['fp64'] != state['meta']['fp64']:
                    continue
                predicted, elapsed, pack, removed = full_differential(model, anchor, state, mask, totals, dtype)
                timing = {'forward_and_normalize_s': elapsed, 'packing_s': pack, 'zero_mode_removed': removed,
                          'frozen_force_over_C': force_errors(anchor['phi'], state['phi'], wall),
                          'mean_increment_abs': [float(x.mean().abs()) for x in differences(predicted, anchor['phi'])]}
            record = {'draw': row['draw_id'], 'parent': row['parent'], 'phase': phase, 'fp64': state['meta']['fp64'],
                      **progress(cfg, state['phi'], predicted, state['w'], mask, wall), **timing}
            report.append(record)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('corpus', 'weights', 'output'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--kind', choices=('absolute', 'differential'), required=True)
    parser.add_argument('--steps', type=int, default=192)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    torch.manual_seed(192)
    train = by_parent(records(args.corpus, 'train'))
    valid = by_parent(records(args.corpus, 'validation'))
    parents = {}
    for row in valid:
        parents.setdefault(row['parent'], row)
    if len(train) != 64 or len(parents) != 3:
        raise ValueError('Expected the installed parent-separated corpus')
    patches = TrainingPatches(args.corpus, train, 32, args.kind)
    (mean, scale), (_, target_scale), force_scale = statistics(patches, len(train))
    if args.kind == 'absolute':
        model = torch.jit.load(str(args.weights), map_location='cuda')
    else:
        model = Differential(scale[:4], mean[4:], scale[4:], target_scale).cuda()
        with torch.inference_mode():
            if model(torch.zeros((1, 15, 8, 8, 8), device='cuda')).count_nonzero():
                raise ValueError('A zero displacement must produce a zero increment')
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0005 if args.kind == 'absolute' else .002)
    scales = {phase: torch.as_tensor(scale, dtype=torch.float32, device='cuda').reshape((1, 4, 1, 1, 1))
              for phase, scale in force_scale.items()}
    best = float('inf')
    curve = []
    start = time.monotonic()
    checkpoint = args.output / 'model.pt'
    for index in range(args.steps):
        model.train()
        *values, phase = patches.sample(index)
        x, y, mask = (torch.as_tensor(value, device='cuda')[None] for value in values)
        h = patches.halo
        prediction = model(x)[..., h:-h, h:-h, h:-h]
        loss = force_loss(prediction - y, 1 + 4 * mask * (1 - mask), scales[phase])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10)
        optimizer.step()
        if (index + 1) % 64 == 0 or index + 1 == args.steps:
            model.eval()
            scores = score(model, args.corpus, list(parents.values()), args.kind, torch.float32)
            error = float(np.mean([row['force_over_C']['pressure']['rms'] + row['force_over_C']['exchange']['rms']
                                   for row in scores]))
            point = {'updates': index + 1, 'raw_crop_loss': float(loss.detach()), 'full_validation_score': error,
                     'whole_field_validation': scores,
                     'full_training_calibration': score(model, args.corpus, train[index // 64:index // 64 + 1],
                                                        args.kind, torch.float32),
                     'elapsed_s': time.monotonic() - start, 'states_seen': len(patches.seen)}
            curve.append(point)
            print('step', index + 1, 'normalized full-volume force score', error, flush=True)
            if error < best:
                best = error
                frozen = model if args.kind == 'absolute' else torch.jit.trace(
                    model, torch.zeros((1, 15, 8, 8, 8), device='cuda'))
                frozen.save(str(checkpoint))
    trained = torch.jit.load(str(checkpoint), map_location='cuda').eval()
    details = {'kind': args.kind, 'updates': args.steps, 'core': patches.core, 'halo': patches.halo,
               'training_draws': [row['draw_id'] for row in train], 'states_seen': sorted(patches.seen),
               'scored_voxels_per_update': patches.core**3, 'channel_feature_mean': mean.tolist(),
               'channel_feature_scale': scale.tolist(), 'target_scale': target_scale.tolist(),
               'force_scale_by_phase': {phase: scale.tolist() for phase, scale in force_scale.items()},
               'curve': curve, 'train_s': time.monotonic() - start,
               'score_convention': 'Physical raw crop training. Global inventory for absolute and global DC removal for response.',
               'validation': {}}
    for name, dtype in (('fp32', torch.float32), ('fp16', torch.float16)):
        trained.to(dtype=dtype)
        details['validation'][name] = score(trained, args.corpus, list(parents.values()), args.kind, dtype, wide=True)
        details['peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
        put_json(args.output / 'fit.json', details)


if __name__ == '__main__':
    main()
