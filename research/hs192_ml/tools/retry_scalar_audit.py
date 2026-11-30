"""Time and cross-check the full and scalar native seed guards at identical states."""

import argparse
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from campaign import card
from corpus_dispatch import put_json, read_json
from run_arm import native_residual, SUITE


def run_probe(args, fixture, seed, output, scalar):
    command = [sys.executable, '-u', str(SUITE / 'run_case.py'), str(fixture), str(output),
               '--source', str(args.scalar_source), '--binary', str(args.binary), '--gpu', args.gpu,
               '--recipe', 'HS192', '--mode', 'force-probe', '--precision', '0', '--budget', '70',
               '--seed', str(seed)]
    if scalar:
        command += ['--set', 'FORCE_SCALARS', '1']
    subprocess.run(command, check=True)
    run = output / 'run'
    metadata = read_json(run / 'force.json')
    start = time.monotonic()
    metrics = ({key: metadata[key] for key in ('pressure', 'exchange')}
               if scalar and metadata['finite'] else native_residual(output) if not scalar else {})
    read_s = time.monotonic() - start
    clock = read_json(output / 'outer-clock.json')
    return {'metrics': metrics, 'finite': len(metrics) == 2 and all(np.isfinite(v) for v in metrics.values()),
            'decision_read_s': read_s, 'cold_guard_s': clock['launcher_elapsed_s'] + read_s,
            'preflight_s': clock['preflight_s'], 'native_start_offset_s': clock['native_start_offset_s'],
            'auxiliary_bytes': sum(file.stat().st_size for file in seed.glob('*.raw')),
            'result_bytes': sum(file.stat().st_size for file in run.glob('*.npy')) + (run / 'force.json').stat().st_size,
            'arrays_read_for_decision_bytes': 0 if scalar else sum((run / f'force_{name}.npy').stat().st_size
                                                                  for name in ('pressure', 'minus')),
            'native': metadata}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('prior', 'target', 'scalar_source', 'binary'):
        parser.add_argument(argument, type=Path)
    parser.add_argument('--gpu', required=True)
    args = parser.parse_args()
    args.target.mkdir(parents=True)
    prior = args.prior / 'research'
    policy = read_json(prior / 'frozen-policy.json')
    case = '19220000'
    fixture = args.prior / 'corpus/cases' / case / 'fixture'
    validation = prior / 'validation' / case
    seeds = {'interface': fixture / 'initial_aux', 'zero': validation / 'initial-zero/predicted-seed',
             'network-0.5': validation / 'initial-network-0.5/predicted-seed'}
    report = {}
    with card(args.gpu):
        for index, (name, seed) in enumerate(seeds.items()):
            order = ('full', 'scalar') if index % 2 == 0 else ('scalar', 'full')
            rows = {method: run_probe(args, fixture, seed, args.target / f'{name}-{method}', method == 'scalar')
                    for method in order}
            full, scalar = rows['full']['metrics'], rows['scalar']['metrics']
            same = rows['full']['finite'] == rows['scalar']['finite'] and full.keys() == scalar.keys()
            same = same and all(np.isclose(value, scalar[key], rtol=1e-12, atol=1e-13) for key, value in full.items())
            same = same and rows['full']['native']['density_evals'] == rows['scalar']['native']['density_evals']
            guard = policy['seed']['guard']
            decision = {method: row['finite'] and all(row['metrics'][key] <= limit for key, limit in guard.items())
                        for method, row in rows.items()}
            report[name] = {'order': order, 'fixture': str(fixture), 'seed': str(seed), **rows, 'parity': bool(same),
                            'old_policy_allows': decision, 'seconds_saved': rows['full']['cold_guard_s'] -
                            rows['scalar']['cold_guard_s']}
            put_json(args.target / 'parity.json', report)
            if not same or decision['full'] != decision['scalar']:
                raise ValueError(f'The scalar guard disagrees with the full native probe for {name}')
            print(f'{name}: {full}; decision {decision["scalar"]}; guard savings {report[name]["seconds_saved"]:.3f} s',
                  flush=True)
    if report['interface']['full']['metrics'] != report['zero']['full']['metrics']:
        raise ValueError('Zero correction changed the native interface guard')


if __name__ == '__main__':
    main()
