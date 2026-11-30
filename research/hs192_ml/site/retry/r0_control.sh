#!/usr/bin/env bash
set -euo pipefail
umask 027
ulimit -c 0

retry=$(cd "$(dirname "$0")/.." && pwd)
race=$(dirname "$retry")
packet="$race/HS192_ML_Exploration"
source "$packet/tools/gpu_lock.sh"
python="$race/SCFT_GPU_Race_Step1/.venv/bin/python"
checkout="$retry/dev/matilda-hs192-ml-retry"
old_data=$(<"$packet/data-root.txt")
data=$(<"$retry/data-root.txt")
fixture="$old_data/corpus/cases/19220000/fixture"
reference="$old_data/research/validation/held-19220000/reference/solve"
target="$data/R0-controls"
gpu=${1:?Specify the UUID of an idle Quadro RTX 8000}
status="$retry/logs/r0-control.status"
trap 'code=$?; printf "%s\n" "$code" > "$status.tmp"; mv -T "$status.tmp" "$status"' EXIT
export PYTHONDONTWRITEBYTECODE=1 MATILDA_DIRECT_DEVICE_HOST=1

native="$race/HS192_MATILDA_Tickets/dev/matilda-hs192/matilda.ft"
suite="$checkout/research/hs192/tools"
policy="$old_data/research/frozen-policy.json"
mkdir "$target"
lock_gpu "$gpu"

for repeat in A1 A2; do
    "$python" -u "$checkout/research/hs192_ml/tools/run_arm.py" "$fixture" "$target/$repeat" "$policy" \
        --native-source "$packet/dev/native-control" --native-binary "$native" \
        --research-source "$packet/dev/live-source" --ml-python "$old_data/runtime/.venv/bin/python" \
        --gpu "$gpu" --arm A --budget 480
done

for arm in native research-off; do
    source_tree="$packet/dev/native-control"
    binary="$native"
    if [[ $arm == research-off ]]; then
        source_tree="$packet/dev/live-source"
        binary="$source_tree/matilda.ft"
    fi
    env -u PYTHONPATH -u LD_LIBRARY_PATH -u VIRTUAL_ENV "$python" -u "$suite/run_case.py" \
        "$fixture" "$target/$arm" --source "$source_tree" --binary "$binary" --gpu "$gpu" \
        --recipe HS192 --budget 90 --steps 20 --unset STABLE_ENDPOINT --export-margin 12
done

"$python" "$retry/tools/r0_compare.py" "$target" "$fixture" "$reference" "$suite"
