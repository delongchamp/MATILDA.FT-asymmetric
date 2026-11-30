"""Screen anchored density response on whole native HS192 fields."""

import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch

from corpus_dispatch import put_json, read_json
from model import enforce_mobile_inventory
from train_model import DENSITIES, POTENTIALS, array, records


PHASES = ('seed', 'early', 'transition-before', 'transition-after', 'native-pair',
          'first-eligible', 'candidate', 'hold')
EARLY_PAIRS = (('seed', 'early'), ('early', 'transition-before'))
RADIAL_EDGES = (.15, .30, .60, 1.2, 2.4, 4.8, 7.2, 9.6)


def volumes(folder, names, scale=1.0):
    return tuple(torch.as_tensor(np.asarray(array(folder, name), dtype=np.complex64) * scale, device='cuda')
                 for name in names)


def load_state(states, phase):
    root = states / phase
    meta = read_json(root / 'state.json')
    return {'meta': meta, 'w': volumes(root, POTENTIALS),
            'phi': volumes(root, DENSITIES, meta['polymer_fraction_from_raw_density'])}


def differences(second, first):
    return tuple(a - b for a, b in zip(second, first, strict=True))


def rms(field):
    return float(field.abs().square().mean().sqrt())


def wavebands(shape, pitch):
    frequency = [2 * torch.pi * torch.fft.fftfreq(n, d=pitch, device='cuda') for n in shape]
    z, y, x = frequency
    magnitude = (z[:, None, None].square() + y[None, :, None].square() + x[None, None, :].square()).sqrt()
    edges = torch.tensor(RADIAL_EDGES, device='cuda')
    return torch.bucketize(magnitude.contiguous(), edges)


def fit_controls(train, corpus, bins):
    bands = len(RADIAL_EDGES) + 1
    local = torch.zeros((2, 2), device='cuda', dtype=torch.float64)
    spectral = torch.zeros((2, 2, bands), device='cuda', dtype=torch.float64)
    flat_bins = bins.reshape(-1)
    for row in train:
        states = corpus / 'cases' / str(row['draw_id']) / 'solve/run/native-training-states'
        first = load_state(states, EARLY_PAIRS[0][0])
        for _, phase in EARLY_PAIRS:
            next_state = load_state(states, phase)
            if first['meta']['fp64'] != next_state['meta']['fp64']:
                raise ValueError(f'Training response crosses precision on {row["draw_id"]}')
            for species, (dw, dp) in enumerate(zip(differences(next_state['w'], first['w']),
                                                    differences(next_state['phi'], first['phi']), strict=True)):
                dw = dw - dw.mean()
                dp = dp - dp.mean()
                local[0, species] += (dw.conj() * dp).real.sum(dtype=torch.float64)
                local[1, species] += dw.abs().square().sum(dtype=torch.float64)
                wq, pq = (torch.fft.fftn(field, norm='ortho').reshape(-1) for field in (dw, dp))
                numerator = (wq.conj() * pq).real
                denominator = wq.abs().square()
                for index, quantity in enumerate((numerator, denominator)):
                    spectral[index, species] += torch.bincount(flat_bins, weights=quantity.double(), minlength=bands)
            first = next_state
    return (local[0] / local[1].clamp_min(1e-12)).float(), (spectral[0] / spectral[1].clamp_min(1e-12)).float()


def infer(model, dtype, state, mask, totals):
    torch.cuda.synchronize()
    start = time.monotonic()
    channels = [part for field in state['w'] for part in (field.real, field.imag)]
    features = torch.stack([*channels, mask, *[number.expand_as(mask) for number in totals]])[None].to(dtype)
    torch.cuda.synchronize()
    packed_s = time.monotonic() - start
    start = time.monotonic()
    fields = enforce_mobile_inventory(model(features), totals[None])[0]
    torch.cuda.synchronize()
    forward_s = time.monotonic() - start
    result = tuple(torch.complex(fields[index], fields[index + 1]) for index in (0, 2))
    if not all(torch.isfinite(field).all() for field in result):
        raise ValueError('Density predictor returned a nonfinite field')
    return result, {'packing_s': packed_s, 'forward_and_normalize_s': forward_s}


def force_errors(predicted, native, selectors):
    err_a, err_b = differences(predicted, native)
    sums = {'pressure': 1j * (err_a + err_b), 'exchange': err_b - err_a}
    return {name: {'rms': rms(error), 'mean_real': float(error.real.mean()), 'mean_imag': float(error.imag.mean()),
                   **{f'{region}_rms': rms(error[where]) for region, where in selectors.items()}}
            for name, error in sums.items()}


def progress(cfg, native, approximate, features, mask, selectors):
    def residual(fields):
        ps, pmma = (x.real for x in fields)
        wa, wb = (x.real for x in features)
        chi, n = cfg['chiN'], cfg['reference_sites']
        exchange = n * (wa - wb) - chi * (pmma - ps) - n * (cfg['chi_PS_NP'] - cfg['chi_PMMA_NP']) * mask
        mass = (1 - mask).clamp(0, 1)
        mass = torch.where(mass >= .1, mass, 0.)
        return {'closure': rms(ps + pmma + mask - 1),
                'exchange': float(((mass * exchange.square()).sum() / mass.sum()).sqrt()) / max(1, abs(chi))}

    true, predicted = residual(native), residual(approximate)
    native_pass = max(true.values()) <= .002
    model_pass = max(predicted.values()) <= .002
    return {'force_over_C': force_errors(approximate, native, selectors), 'native_residual': true,
            'predicted_residual': predicted, 'false_pass': bool(model_pass and not native_pass),
            'false_failure': bool(native_pass and not model_pass)}


def response(name, previous, following, dw, local, radial, bins):
    first, second = previous['phi'], following['phi']
    if name == 'local':
        increment = tuple(k * (field - field.mean()) for k, field in zip(local, dw, strict=True))
    else:
        result = []
        for coefficients, field in zip(radial, dw, strict=True):
            kernel = torch.fft.fftn(field) * coefficients[bins]
            kernel[0, 0, 0] = 0
            result.append(torch.fft.ifftn(kernel))
        increment = tuple(result)
    return tuple(a + delta for a, delta in zip(first, increment, strict=True))


def score_response(predicted, old, target, cfg, state, mask, selectors):
    actual = differences(target, old)
    proposal = differences(predicted, old)
    errors = progress(cfg, target, predicted, state['w'], mask, selectors)
    errors['mean_increment_abs'] = [float(field.mean().abs()) for field in proposal]
    errors['relative_increment_error'] = [rms(err) / max(1e-12, rms(delta))
                                          for err, delta in zip(differences(proposal, actual), actual, strict=True)]
    errors['increment_alignment'] = [float((model.conj() * delta).real.mean()) /
                                     max(1e-12, rms(model) * rms(delta))
                                     for model, delta in zip(proposal, actual, strict=True)]
    return errors


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('corpus', 'weights', 'output'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--fit-per-parent', type=int, default=2)
    parser.add_argument('--draws', type=int, nargs='+', default=(19220000, 19220001, 19220004))
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    parents = defaultdict(list)
    for row in records(args.corpus, 'train'):
        parents[row['parent']].append(row)
    train = [row for parent in parents.values() for row in parent[:args.fit_per_parent]]
    validation = [row for row in records(args.corpus, 'validation') if row['draw_id'] in args.draws]
    if len(parents) != 4 or len({row['parent'] for row in validation}) < 2 or not train:
        raise ValueError('Response calibration needs all training parents and multiple validation parents')
    first = args.corpus / 'cases' / str(validation[0]['draw_id']) / 'fixture/case.json'
    geometry = read_json(first)
    bins = wavebands(geometry['shape_zyx'], geometry['pitch_nm'])
    local, radial = fit_controls(train, args.corpus, bins)
    print(f'Fit local and Fourier controls on {len(train)} training draws across {len(parents)} parents', flush=True)
    models = {}
    for precision, dtype in (('fp32', torch.float32), ('fp16', torch.float16)):
        start = time.monotonic()
        model = torch.jit.load(str(args.weights), map_location='cuda').to(dtype=dtype).eval()
        torch.cuda.synchronize()
        models[precision] = (model, dtype, time.monotonic() - start)
    report = {'training_draws': [row['draw_id'] for row in train], 'training_parents': list(parents),
              'training_pairs': EARLY_PAIRS, 'radial_edges_per_nm': RADIAL_EDGES, 'local_coefficients': local.tolist(),
              'radial_coefficients': radial.tolist(), 'model_load_s': {name: data[2] for name, data in models.items()},
              'source_weights': str(args.weights), 'validation': []}
    for row in validation:
        draw = row['draw_id']
        case = args.corpus / 'cases' / str(draw)
        cfg = read_json(case / 'fixture/case.json')
        run = case / 'solve/run'
        states = run / 'native-training-states'
        mask = torch.as_tensor(np.asarray(array(run, 'np_fraction'), dtype=np.float32), device='cuda')
        inventory = [cfg['expected_full_box_means'][name] for name in ('PS', 'PMMA')]
        totals = torch.tensor(inventory, device='cuda')
        selectors = {'wall': (mask >= .1) & (mask <= .9), 'pore': mask < .1}
        old = None
        for phase in PHASES:
            state = load_state(states, phase)
            native = state['phi']
            result = {'draw': draw, 'parent': row['parent'], 'provenance': state['meta'], 'absolute': {}}
            for name, (model, dtype, _) in models.items():
                result['absolute'][name] = {}
                prediction, timing = infer(model, dtype, state, mask, totals)
                state[name] = prediction
                result['absolute'][name].update(progress(cfg, native, prediction, state['w'], mask, selectors), **timing)
            if old is not None:
                dw = differences(state['w'], old['w'])
                separation = [rms(field) for field in dw]
                result['potential_delta_rms'] = separation
                result['anchor'] = old['meta']
                if max(separation) > 0 and old['meta']['fp64'] == state['meta']['fp64']:
                    control = {'frozen': old['phi']}
                    control_times = {}
                    for name in ('local', 'radial'):
                        torch.cuda.synchronize()
                        start = time.monotonic()
                        control[name] = response(name, old, state, dw, local, radial, bins)
                        torch.cuda.synchronize()
                        control_times[name] = time.monotonic() - start
                    for name in models:
                        delta = differences(state[name], old[name])
                        control[f'anchored_{name}'] = tuple(a + d for a, d in zip(old['phi'], delta, strict=True))
                    result['response'] = {name: score_response(values, old['phi'], native, cfg, state, mask, selectors)
                                          for name, values in control.items()}
                    result['control_compute_s'] = control_times
                else:
                    result['precision_only'] = old['meta']['fp64'] != state['meta']['fp64']
            old = state
            report['validation'].append(result)
            report['torch_reserved_peak_bytes'] = torch.cuda.max_memory_reserved()
            put_json(args.output / 'screen.json', report)
            print(draw, phase, result['absolute']['fp32']['force_over_C']['pressure']['rms'], flush=True)


if __name__ == '__main__':
    main()
