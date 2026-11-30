#!/usr/bin/env bash
set -euo pipefail

retry=$(cd "$(dirname "$0")/.." && pwd)
race=$(dirname "$retry")
packet="$race/HS192_ML_Exploration"
checks="$race/MATILDA_P32_Optimization_Leads/checks"
python="$race/SCFT_GPU_Race_Step1/.venv/bin/python"
prior=$(<"$packet/data-root.txt")
data=$(<"$retry/data-root.txt")
source_tree="$retry/dev/scalar-source"
checkout="$retry/dev/matilda-hs192-ml-retry"
gpu=${1:?Specify the native-control Quadro RTX 8000 UUID}
target="$data/R1-feature-off"
binary="$data/R1-build/matilda.ft"
source "$packet/tools/gpu_lock.sh"

mkdir "$target"
LD_LIBRARY_PATH="/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ldd "$binary" > "$target/dependencies.txt"
if rg -qi 'torch|libpython|not found' "$target/dependencies.txt"; then
    printf 'Unexpected native feature-off runtime dependencies\n' >&2
    exit 1
fi

tree="$target/build-source"
git -C "$checkout" worktree add --detach "$tree" "$(git -C "$source_tree" rev-parse HEAD)"
cp -a "$data/R1-build/src/objects" "$data/R1-build/src/git-version.h" "$tree/src/"
bash "$checks/build_chain_probe.sh" "$tree" "$target/operator-build"

lock_gpu "$gpu"
export CUDA_VISIBLE_DEVICES="$gpu"
env -u PYTHONPATH -u LD_LIBRARY_PATH -u VIRTUAL_ENV "$python" -u "$checkout/research/hs192/tools/run_case.py" \
    "$prior/corpus/cases/19220000/fixture" "$target/prefix" --source "$source_tree" --binary "$binary" \
    --gpu "$gpu" --recipe HS192 --budget 90 --steps 20 --unset STABLE_ENDPOINT --export-margin 12

PYTHONPATH="$checks" "$python" - "$data/R0-controls/native/run" "$target" <<'PY'
import csv
import json
from pathlib import Path
import sys

from check_chain_probe import CHAINS, probe
import numpy as np

reference, target = map(Path, sys.argv[1:])
run = target / 'prefix/run'
fields = ('w_ps', 'w_pmma', 'phi_ps', 'phi_pmma', 'np_fraction')
sameness = {name: bool(np.array_equal(*(np.load(path / f'{name}.npy', mmap_mode='r', allow_pickle=False)
                                      for path in (reference, run)))) for name in fields}
with (reference / 'observer.csv').open() as original, (run / 'observer.csv').open() as tested:
    traces = [[{key: value for key, value in row.items() if 'seconds' not in key and key != 'wall_s'}
               for row in csv.DictReader(file)] for file in (original, tested)]
sameness['observer'] = traces[0] == traces[1]
sameness['learned_calls_absent'] = not (run / 'hsml-evaluations.csv').exists()
if not all(sameness.values()):
    raise ValueError(f'Research binary feature-off parity failure: {sameness}')

scenarios = {
    'odd-contour': (('1 39 A', '1 39 B'), 'AB'),
    'paired-with-singleton': (('1 40 A', '1 40 B', '1 40 C'), 'ABC'),
    'complex-asymmetric': ((CHAINS[0], CHAINS[3]), 'AB'),
}
settings = {'SCFT_MATILDA_BOND_TAPE': 'direct', 'SCFT_MATILDA_FP32_BOND': '0'}
binary = str(target / 'operator-build/matilda.ft')
results = {label: probe(target / label, binary, chains, species, settings, imaginary=True, atol=2e-11)
           for label, (chains, species) in scenarios.items()}
(target / 'parity.json').write_text(json.dumps({'feature_off': sameness, 'operator_controls': results}, indent=2) + '\n')
print(sameness, flush=True)
PY
