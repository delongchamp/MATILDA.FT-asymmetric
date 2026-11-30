#!/usr/bin/env bash
set -euo pipefail
umask 027
ulimit -c 0

retry=$(cd "$(dirname "$0")/.." && pwd)
race=$(dirname "$retry")
packet="$race/HS192_ML_Exploration"
python="$race/SCFT_GPU_Race_Step1/.venv/bin/python"
checkout="$retry/dev/matilda-hs192-ml-retry"
prior=$(<"$packet/data-root.txt")
data=$(<"$retry/data-root.txt")
stage=${1:?Specify a configured retry stage}
gpu=${2:?Specify an idle Quadro RTX 8000 UUID}
status="$retry/logs/$stage.status"
trap 'code=$?; printf "%s\n" "$code" > "$status.tmp"; mv -T "$status.tmp" "$status"' EXIT
source "$race/MATILDA_Rasp192_Tickets/tools/wait_pid.sh"
export PYTHONDONTWRITEBYTECODE=1 MATILDA_DIRECT_DEVICE_HOST=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

require() {
    local job=$1
    if [[ ! -s "$retry/logs/$job.status" ]]; then wait_for_pid "$retry/logs/$job.pid"; fi
    if [[ ! -s "$retry/logs/$job.status" || $(<"$retry/logs/$job.status") != 0 ]]; then
        printf 'Dependency failed: %s\n' "$job" >&2
        exit 2
    fi
}

case $stage in
    r0-ready)
        wait_for_pid "$retry/logs/r0-control.pid"
        "$python" "$retry/tools/r0_compare.py" "$data/R0-controls" "$prior/corpus/cases/19220000/fixture" \
            "$prior/research/validation/held-19220000/reference/solve" "$checkout/research/hs192/tools"
        ;;
    r1-scalar)
        require r0-control
        require r1-build
        "$python" -u "$checkout/research/hs192_ml/tools/retry_scalar_audit.py" "$prior" "$data/R1-scalar" \
            "$retry/dev/scalar-source" "$data/R1-build/matilda.ft" --gpu "$gpu"
        ;;
    r1-seeds)
        require r1-scalar
        "$python" -u "$checkout/research/hs192_ml/tools/retry_seed_controls.py" "$prior" "$data/R1-seeds" \
            "$packet/dev/native-control" "$race/HS192_MATILDA_Tickets/dev/matilda-hs192/matilda.ft" \
            "$retry/dev/scalar-source" "$data/R1-build/matilda.ft" "$prior/runtime/.venv/bin/python" --gpu "$gpu"
        ;;
    r2-fields)
        require r1-scalar
        if [[ ! -s "$retry/logs/r1-seeds.status" ]]; then wait_for_pid "$retry/logs/r1-seeds.pid"; fi
        "$python" - "$data/R1-seeds" <<'PYTHON'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
prefixes = tuple(root.glob('prefix/*/*/comparison.json'))
held = json.loads((root / 'table-hold/comparisons.json').read_text())
if len(prefixes) != 18 or len(held) != 2 or any(set(row['arms']) != {'interface', 'table'} for row in held.values()):
    raise ValueError('Incomplete R1 seed evidence')
PYTHON
        "$python" -u "$checkout/research/hs192_ml/tools/retry_field_correction.py" "$prior" "$data/R2-fields" \
            "$packet/dev/native-control" "$race/HS192_MATILDA_Tickets/dev/matilda-hs192/matilda.ft" \
            "$retry/dev/scalar-source" "$data/R1-build/matilda.ft" "$prior/runtime/.venv/bin/python" --gpu "$gpu"
        ;;
    r1-off)
        require r0-control
        require r1-build
        bash "$retry/tools/retry_operator_parity.sh" "$gpu"
        ;;
    r3-response)
        require r0-control
        source "$packet/tools/gpu_lock.sh"
        lock_gpu "$gpu"
        export CUDA_VISIBLE_DEVICES="$gpu"
        "$prior/runtime/.venv/bin/python" -u "$checkout/research/hs192_ml/tools/retry_response_screen.py" \
            "$prior/corpus" "$prior/research/models/density-w4-n64/model.pt" "$data/R3-response"
        ;;
    r3-refit)
        require r3-response
        source "$packet/tools/gpu_lock.sh"
        lock_gpu "$gpu"
        export CUDA_VISIBLE_DEVICES="$gpu"
        for kind in absolute differential; do
            "$prior/runtime/.venv/bin/python" -u "$checkout/research/hs192_ml/tools/retry_response_refit.py" \
                "$prior/corpus" "$prior/research/models/density-w4-n64/model.pt" "$data/R3-refit-$kind" --kind "$kind"
        done
        ;;
    r3-small)
        require r3-refit
        source "$packet/tools/gpu_lock.sh"
        lock_gpu "$gpu"
        export CUDA_VISIBLE_DEVICES="$gpu"
        native="$race/HS192_MATILDA_Tickets/dev/matilda-hs192/matilda.ft"
        suite="$checkout/research/hs192/tools"
        for draw in 19220000 19220001 19220004; do
            for steps in 20 24; do
                "$python" -u "$suite/run_case.py" "$prior/corpus/cases/$draw/fixture" "$data/R3-small/$draw/$steps" \
                    --source "$packet/dev/native-control" --binary "$native" --gpu "$gpu" \
                    --recipe HS192 --budget 90 --steps "$steps" --unset STABLE_ENDPOINT --set EXPORT_RAW_FORCE 1
            done
        done
        "$prior/runtime/.venv/bin/python" -u "$checkout/research/hs192_ml/tools/retry_small_response.py" \
            "$prior" "$data/R3-small" "$prior/research/models/density-w4-n64/model.pt" \
            "$data/R3-refit-absolute/model.pt" "$data/R3-refit-differential/model.pt" "$data/R3-response/screen.json"
        ;;
    r5-seed)
        require r2-fields
        require r1-off
        "$python" -u "$checkout/research/hs192_ml/tools/retry_seed_gate.py" "$prior" "$data/R5-seed" \
            "$packet/dev/native-control" "$race/HS192_MATILDA_Tickets/dev/matilda-hs192/matilda.ft" \
            "$retry/dev/scalar-source" "$data/R1-build/matilda.ft" "$prior/runtime/.venv/bin/python" \
            --gpu "$gpu" --second-gpu "${3:?Specify a second matched GPU UUID}"
        ;;
    *)
        printf 'Unknown retry stage: %s\n' "$stage" >&2
        exit 2
        ;;
esac
