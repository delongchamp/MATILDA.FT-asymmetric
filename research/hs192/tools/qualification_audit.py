"""Verify durable candidate/hold fields and score two same-case qualified solves."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from score_probe import fresh_clocks, read_json


def audit_fields(fixture, directory):
    cfg = read_json(fixture/'case.json')
    mask = np.load(directory/'np_fraction.npy', mmap_mode='r', allow_pickle=False)
    available = 1-float(mask.mean())
    loading = {name: abs(float(np.load(directory/f'phi_{name.lower()}.npy', mmap_mode='r', allow_pickle=False).mean())
                         - available*fraction)
               for name,fraction in cfg['polymer_fraction_of_accessible_volume'].items()}
    imag = read_json(directory/'imaginary-audit.json')
    imag_ok = set(imag) == {'PS','PMMA'} and all(0 <= v['max'] <= 1e-5 and 0 <= v['rms'] <= 1e-6 for v in imag.values())
    return dict(path=str(directory), canonical_abs_error=loading, imaginary=imag,
                passed=imag_ok and max(loading.values()) <= 1e-9)


def read_run(fixture, root):
    limit = 180.0  # Product objective for every cold run, independent of the authorized run budget.
    timing = fresh_clocks(root, limit)
    valid = [candidate for candidate in timing['candidates'] if candidate['hold_confirmed']]
    if len(valid) != 1:
        raise ValueError(f'{root} needs exactly one native completed hold')
    candidate = valid[0]
    directory = root/'run'/f"candidate-u{candidate['update']}"
    final = root/'run'
    if read_json(final/'solver.json')['updates'] != candidate['update'] + 200:
        raise ValueError(f'{root} did not retain the original +200 companion')
    start = audit_fields(fixture,directory)
    hold = audit_fields(fixture,final)
    peak = read_json(final/'vram.json')
    if root.name=='target' and (root.parent/'outer.json').is_file():
        coarse = read_json(root.parent/'coarse/run/vram.json')
        peak = dict(peak_bytes=max(peak['peak_bytes'],coarse['peak_bytes']), stages=dict(coarse=coarse,fine=peak),
                    complete=peak['complete'] and coarse['complete'])
    return dict(clocks=timing, candidate=start, hold=hold, held_candidate=candidate,
                peak=peak, exact_gates=start['passed'] and hold['passed'])


def scores(fixture, source, target, comparator):
    command = [sys.executable,str(Path(__file__).with_name('compare_case.py')),str(fixture),source,target,
               '--comparator',str(comparator)]
    proc = subprocess.run(command, check=False, text=True, capture_output=True)
    if proc.returncode not in (0,1) or not proc.stdout:
        raise RuntimeError(proc.stderr)
    return json.loads(proc.stdout)


def audit(fixture, baseline, reference, comparator):
    f1 = read_run(fixture,baseline)
    fp64 = read_run(fixture,reference)
    pairs = {}
    for checkpoint in ('candidate','hold'):
        pairs[checkpoint] = scores(fixture,fp64[checkpoint]['path'],f1[checkpoint]['path'],comparator)
    qualifies = f1['exact_gates'] and fp64['exact_gates'] and all(a['field_pass'] for a in pairs.values())
    return dict(qualifies=qualifies, f1=f1, independent=fp64, parity=pairs)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('fixture','baseline','reference','comparator'):
        p.add_argument(arg,type=Path)
    p.add_argument('--output',required=True,type=Path)
    a = p.parse_args()
    result = audit(a.fixture,a.baseline,a.reference,a.comparator)
    tmp = a.output.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    tmp.replace(a.output)
    sys.exit(0 if result['qualifies'] else 2)
