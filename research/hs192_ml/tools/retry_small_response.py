"""Score genuine u20 to u24 native progress before repeated learned work."""

import argparse
from pathlib import Path
from statistics import median
import time

import numpy as np
import torch

from corpus_dispatch import put_json, read_json
from retry_response_refit import full_differential
from retry_response_screen import differences, infer, response, score_response, volumes, wavebands
from train_model import DENSITIES, POTENTIALS, array


DRAWS = (19220000, 19220001, 19220004)


def state(directory):
    raw = directory / 'raw-force'
    force = read_json(raw / 'force.json')
    if force['fp64']:
        raise ValueError('The early gate must compare matched mixed-bond labels')
    return {'w': volumes(raw, POTENTIALS), 'phi': volumes(raw, DENSITIES, 1 / (force['C'] * force['Nr']))}


def gate(benchmarks, controls):
    margin = {}
    for name in controls:
        matched = []
        costs = []
        for row in benchmarks.values():
            current = row['arms'][name]
            matched.append({key: min(row['arms'][baseline]['force_over_C'][key]['rms']
                                    for baseline in ('frozen', 'local', 'radial')) /
                            max(current['force_over_C'][key]['rms'], 1e-12) for key in ('pressure', 'exchange')})
            costs.append(current['per_update_s'])
        latency = median(costs)
        wins = sum(min(row.values()) > 1 for row in matched)
        native = .214316
        audit_cost = 12 * native  # 96 u20–u116 updates at a cadence of 8.
        anchor_cost = 12 * latency if name.startswith('anchored') else 0
        net = 96 * (native - latency) - audit_cost - anchor_cost
        margin[name] = {'parents_better_than_controls': wins, 'ratios': matched, 'median_update_s': latency,
                        'optimistic_96_update_savings_s': net, 'ready_for_live_prefix': wins >= 2 and net >= 6}
    return margin


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('prior', 'target', 'old_weights', 'refit_absolute', 'refit_differential', 'screen'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    calibration = read_json(args.screen)
    local = torch.tensor(calibration['local_coefficients'], device='cuda')
    radial = torch.tensor(calibration['radial_coefficients'], device='cuda')
    models = {}
    for kind, source in (('anchored-old', args.old_weights), ('anchored-refit', args.refit_absolute),
                         ('differential', args.refit_differential)):
        for accuracy, dtype in (('fp32', torch.float32), ('fp16', torch.float16)):
            model = torch.jit.load(str(source), map_location='cuda').to(dtype=dtype).eval()
            models[f'{kind}-{accuracy}'] = (model, dtype)

    benchmarks = {}
    for draw in DRAWS:
        case = args.prior / 'corpus/cases' / str(draw)
        cfg = read_json(case / 'fixture/case.json')
        folder = args.target / str(draw)
        reference, next_state = [state(folder / str(updates) / 'run') for updates in (20, 24)]
        mask = torch.as_tensor(np.asarray(array(folder/'20/run', 'np_fraction'), dtype=np.float32), device='cuda')
        totals = torch.tensor([cfg['expected_full_box_means'][name] for name in ('PS', 'PMMA')], device='cuda')
        bins = wavebands(mask.shape, cfg['pitch_nm'])
        wall = {'wall': (mask >= .1) & (mask <= .9), 'pore': mask < .1}
        dw = differences(next_state['w'], reference['w'])

        def evaluate(predicted):
            return score_response(predicted, reference['phi'], next_state['phi'], cfg, next_state, mask, wall)

        values = {'frozen': evaluate(reference['phi'])}
        for name in ('local', 'radial'):
            start = time.monotonic()
            predicted = response(name, reference, next_state, dw, local, radial, bins)
            torch.cuda.synchronize()
            values[name] = {'per_update_s': time.monotonic() - start, **evaluate(predicted)}
        for name, (model, dtype) in models.items():
            if name.startswith('anchored'):
                origin, _ = infer(model, dtype, reference, mask, totals)
                current, measured = infer(model, dtype, next_state, mask, totals)
                predicted = tuple(a + b for a, b in zip(reference['phi'], differences(current, origin), strict=True))
                per_call = measured['packing_s'] + measured['forward_and_normalize_s']
            else:
                predicted, forward, packing, _ = full_differential(model, reference, next_state, mask, totals, dtype)
                per_call = forward + packing
            values[name] = {'per_update_s': per_call, **evaluate(predicted)}
        benchmarks[draw] = {'arms': values}
        print(draw, 'u20 to u24 pressure-force RMS/C',
              {name: value['force_over_C']['pressure']['rms'] for name, value in values.items()}, flush=True)
    report = {'validation': benchmarks, 'gate': gate(benchmarks, models),
              'cost_limitations': 'Standalone normalized inference, before native scatter, mixing, recovery or cold model load.'}
    put_json(args.target / 'gate.json', report)


if __name__ == '__main__':
    main()
