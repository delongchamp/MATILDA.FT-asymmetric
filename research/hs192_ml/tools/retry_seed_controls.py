"""Run matched native prefixes and full cold table-seed comparisons."""

import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys
import time

from campaign import card
from corpus_dispatch import put_json, read_json
from run_arm import SEEDER, SUITE, clocks, in_domain, limits
from qualification_audit import audit


R1_DRAWS = (19220000, 19220001, 19220004)
METHODS = {'interface': ('interface', 0), 'zero': ('zero', 0), 'table': ('table', 0.5),
           'network-quarter': ('network', 0.25), 'network-half': ('network', 0.5), 'network-full': ('network', 1.0)}


class SeedExperiments:
    def __init__(self, args):
        self.args = args
        self.policy_path = args.prior / 'research/frozen-policy.json'
        self.policy = read_json(self.policy_path)['seed']
        self.comparator = SUITE / 'compare_fields.py'
        self.frozen_guard = None

    def fixture(self, draw):
        return self.args.prior / 'corpus/cases' / str(draw) / 'fixture'

    def reference(self, draw):
        return self.args.prior / 'research/validation' / f'held-{draw}' / 'reference/solve'

    def native(self, fixture, output, budget, *, extra=(), scalar=False, allow_censor=False):
        source, binary = ((self.args.scalar_source, self.args.scalar_binary) if scalar
                          else (self.args.native_source, self.args.native_binary))
        command = [sys.executable, '-u', str(SUITE / 'run_case.py'), str(fixture), str(output),
                   '--source', str(source), '--binary', str(binary), '--gpu', self.args.gpu,
                   '--recipe', 'HS192', '--budget', str(budget), '--export-margin', '12', *extra]
        result = subprocess.run(command, check=False)
        if result.returncode == 75 and allow_censor:
            return False
        result.check_returncode()
        return True

    def seed(self, fixture, output, method, gain):
        init = fixture / 'initial_aux'
        if method == 'interface':
            return init, None
        if method != 'zero' and not in_domain(limits(fixture), self.policy['domain']):
            return init, 'outside wave-one validation envelope'
        raw = output / 'auxiliary'
        command = [str(self.args.ml_python), str(SEEDER), 'predict', str(fixture), str(raw),
                   '--mode', method, '--gain', str(gain), '--dtype', self.policy['dtype']]
        if method != 'zero':
            checkpoint = self.policy['table' if method == 'table' else 'weights']
            command.extend(('--weights', str(self.policy_path.parent / checkpoint)))
        if method == 'network':
            memory = output / 'inference-memory'
            memory.mkdir()
            command = [sys.executable, str(SUITE / 'sample_gpu.py'), '--gpu', self.args.gpu,
                       '--out', str(memory), '--', *command]
        with (output / 'seed.log').open('w') as log:
            env = {**os.environ, 'CUDA_VISIBLE_DEVICES': self.args.gpu}
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=75, env=env)
        return raw, None

    def run(self, draw, target, method, gain, *, steps=None, budget=480):
        target.mkdir(parents=True)
        fixture = self.fixture(draw)
        start = time.monotonic()
        seed, reason = self.seed(fixture, target, method, gain)
        generation = time.monotonic() - start
        options = ['--seed', str(seed)]
        guard = None
        if method != 'interface' or steps:
            probe = target / 'guard'
            self.native(fixture, probe, 70, extra=['--mode', 'force-probe', '--precision', '0',
                        '--set', 'FORCE_SCALARS', '1', *options], scalar=True)
            guard = read_json(probe / 'run/force.json')
            if not guard['finite']:
                reason = 'nonfinite native initial force'
            elif self.frozen_guard and any(guard[key] > limit for key, limit in self.frozen_guard.items()):
                reason = 'frozen retry seed guard'
            if reason:
                options = ['--seed', str(fixture / 'initial_aux')]
        old_guard_passed = (guard is None or guard['finite'] and all(guard[key] <= limit
                              for key, limit in self.policy['guard'].items()))
        offset = time.monotonic() - start
        remaining = int(budget - offset)
        if remaining <= 12:
            raise ValueError(f'Preflight exhausted the assigned cold budget for {target}')
        solve = target / 'solve'
        if steps:
            options += ['--steps', str(steps), '--unset', 'STABLE_ENDPOINT']
        finished = self.native(fixture, solve, remaining, extra=options, allow_censor=steps is None)
        stage_file = solve / 'run/stages.csv'
        fp64 = None
        if stage_file.is_file():
            with stage_file.open() as stream:
                fp64 = next((row for row in csv.DictReader(stream) if row['phase'] == 'fp64_density_done'), None)
        peak_file = solve / 'run/vram.json'
        if finished:
            solve_record = read_json(solve / 'run/solver.json')
            clock = clocks(solve, offset)
        else:
            solve_record = {'stable_verified': False, 'hard_censored': True}
            launcher = read_json(solve / 'outer-clock.json')['launcher_elapsed_s']
            clock = {'pre_solve_s': offset, 'launcher_s': launcher, 'cold_exit_s': offset + launcher}
        checks = []
        for name in ('observer.csv', 'diagnostic-observer.csv'):
            path = solve / 'run' / name
            if path.is_file():
                with path.open() as stream:
                    checks.extend(csv.DictReader(stream))
        summary = {'draw': draw, 'method': method, 'gain': gain, 'gpu': self.args.gpu,
                   'diagnostic_override': reason is None and not old_guard_passed,
                   'fallback': reason, 'seed_generation_s': generation, 'initial_scalar': guard,
                   'old_guard_passed': old_guard_passed, 'solve': solve_record, 'clock': clock,
                   'elapsed_s': time.monotonic() - start, 'first_fp64_density': fp64, 'native_checks': checks,
                   'peak_vram': read_json(peak_file) if peak_file.is_file() else None}
        put_json(target / 'comparison.json', summary)
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('prior', 'target', 'native_source', 'native_binary', 'scalar_source', 'scalar_binary', 'ml_python'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--gpu', required=True)
    args = parser.parse_args()
    args.target.mkdir(parents=True)
    experiment = SeedExperiments(args)
    comparison = {}
    for index, draw in enumerate(R1_DRAWS):
        with card(args.gpu):
            prefixes = {name: experiment.run(draw, args.target / 'prefix' / str(draw) / name, method, gain,
                                             steps=20, budget=90) for name, (method, gain) in METHODS.items()}
        print(draw, 'u20 closures', {name: rec['solve']['closure_rms'] for name, rec in prefixes.items()}, flush=True)
        if index == 2:
            continue
        fixture, reference = experiment.fixture(draw), experiment.reference(draw)
        stage = args.target / 'table-hold' / str(draw)
        order = ('interface', 'table') if index == 0 else ('table', 'interface')
        with card(args.gpu):
            controls = {name: experiment.run(draw, stage / name, *METHODS[name]) for name in order}
        anchor = stage / 'interface/solve'
        for name, control in controls.items():
            if control['solve']['stable_verified'] and controls['interface']['solve']['stable_verified']:
                solve = stage / name / 'solve'
                control['qualification'] = {'independent': audit(fixture, solve, reference, experiment.comparator),
                                            'baseline': audit(fixture, solve, anchor, experiment.comparator)}
        comparison[draw] = {'order': order, 'arms': controls}
        put_json(args.target / 'table-hold/comparisons.json', comparison)
        print(draw, 'verified seconds', {name: val['clock'].get('held_fields_s') for name, val in controls.items()},
              flush=True)


if __name__ == '__main__':
    main()
