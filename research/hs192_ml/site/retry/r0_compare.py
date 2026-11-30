"""Verify the current same-card controls after all four native jobs exit."""

import csv
import json
import sys
from pathlib import Path

import numpy as np


def compare(target, fixture, reference, suite):
    sys.path.insert(0, str(suite))
    from qualification_audit import audit

    arms = {label: json.loads((target / label / 'arm.json').read_text()) for label in ('A1', 'A2')}
    for label, result in arms.items():
        result['qualification'] = audit(fixture, target / label / 'solve', reference, suite / 'compare_fields.py')
        if result['status'] != 'native_held' or not result['qualification']['qualifies']:
            raise ValueError(f'{label} failed the pinned native control')

    for label in ('native', 'research-off'):
        outer = json.loads((target / label / 'outer-clock.json').read_text())
        if outer['exit_code'] != 0:
            raise ValueError(f'{label} prefix failed')
    native, off = (target / label / 'run' for label in ('native', 'research-off'))
    fields = ('w_ps', 'w_pmma', 'phi_ps', 'phi_pmma', 'np_fraction')
    exact = {name: bool(np.array_equal(*(np.load(path / f'{name}.npy', mmap_mode='r', allow_pickle=False)
                                         for path in (native, off)))) for name in fields}
    excluded = {'wall_s', 'cuda_free_bytes', 'cuda_total_bytes'}
    for name in ('observer.csv', 'diagnostic-observer.csv', 'stability-events.csv', 'stages.csv'):
        traces = []
        for product in (native, off):
            path = product / name
            if not path.is_file():
                traces.append(None)
                continue
            with path.open() as stream:
                traces.append([{key: value for key, value in row.items() if 'seconds' not in key and key not in excluded}
                               for row in csv.DictReader(stream)])
        exact[name] = traces[0] == traces[1]
    if not all(exact.values()) or (off / 'hsml-evaluations.csv').exists():
        raise ValueError(f'Research feature-off parity difference: {exact}')
    return {'arms': arms, 'feature_off_parity': exact,
            'probe_peak': {name: json.loads((target / name / 'run/vram.json').read_text())
                           for name in ('native', 'research-off')},
            'same_card_A2_minus_A1_s': {name: arms['A2'][name] - arms['A1'][name]
                                       for name in ('candidate_fields_s', 'held_fields_s', 'cold_exit_s')}}


if __name__ == '__main__':
    target, fixture, reference, suite = map(Path, sys.argv[1:])
    result = compare(target, fixture, reference, suite)
    temporary = target / 'comparisons.reconciled.tmp'
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    temporary.replace(target / 'comparisons.json')
    print(result['same_card_A2_minus_A1_s'], flush=True)
