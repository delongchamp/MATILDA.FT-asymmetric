# Qualified HS192 launch recipe

Use the `HS192` recipe for the registered 192³ tetramer fixtures. It starts from the case-specific interface seed and uses full field coordinates, Anderson depth 2, a pressure-step cap of 2.0, mixed-precision bonds and native FP64 polish. It retains the original candidate and its +200 verification fields.

On the primary fixture, three cold RTX 8000 pairs gave median candidate publication of 176.49 s versus 192.36 s for F1 and median +200 verification of 299.58 s versus 316.68 s. Peak GPU process memory fell from 16,436 to 15,788 MiB. HS192-B and HS192-C each passed an independent FP64 parity check at both endpoints, with candidate publication at 184.95 s and 185.41 s in their serial held runs.

## Build and stage

Run from the root of this Git checkout. The measured native source was `21b13f149a63a4ee8cd3e07fc330431b689158a5` and the CUDA compiler was 13.0.88. A separate Git worktree records the exact native source in the launch manifests.

```bash
src=$(git rev-parse --show-toplevel)
suite="$src/research/hs192"
pinned=21b13f149a63a4ee8cd3e07fc330431b689158a5
native="${src}-hs192-native"
git -C "$src" worktree add --detach "$native" "$pinned"
make -C "$native/src" -j6 GIT_VERSION="$pinned" \
    CFLAGS='-std=c++17 -arch=sm_75 -rdc=true -O3 -I/usr/local/cuda/include -Wno-deprecated-gpu-targets'

uv venv --python 3.12 "$suite/.venv"
python="$suite/.venv/bin/python"
uv pip install --python "$python" numpy==2.5.4 scipy==1.18.1 nvidia-ml-py==13.615.71

work=/wrk/rsoxs/deand/scft_fast/benchmarks/hs192-reproduction
case_name=HS192
fixture="$work/fixtures/$case_name"
"$python" "$suite/tools/prepare_case.py" "$suite/fixtures/$case_name" "$fixture"
nvidia-smi --query-gpu=uuid,name,memory.total --format=csv
```

Set `work` to a writable bulk filesystem on the run host. Pick the UUID of an idle Quadro RTX 8000. The launcher checks device identity and compute occupancy before starting.

## Run and audit

Use fresh output directories for each trial. The primary qualification used a 480 s cap for each candidate and F1 arm, three pairs on the same GPU in AB, BA and AB order. The held transfer runs used a 360 s cap for those arms. Set `case_name` to `HS192-B` or `HS192-C` before staging to repeat a transfer run. A 180 s first probe is useful for measuring the publication objective, while the longer deadline allows the required +200 verification.

```bash
gpu=GPU-REPLACE-WITH-IDLE-RTX-8000-UUID
runs="$work/runs/$case_name"
mkdir -p "$runs"
budget=480
if [[ $case_name != HS192 ]]; then budget=360; fi
for recipe in F1 HS192 reference; do
    bound=$budget
    if [[ $recipe == reference ]]; then bound=585; fi
    "$python" "$suite/tools/run_case.py" "$fixture" "$runs/$recipe" \
        --source "$native" --binary "$native/matilda.ft" --gpu "$gpu" \
        --recipe "$recipe" --budget "$bound" --export-margin 12
done

"$python" "$suite/tools/score_probe.py" "$runs/HS192" --deadline 180
for control in F1 reference; do
    "$python" "$suite/tools/qualification_audit.py" "$fixture" "$runs/HS192" \
        "$runs/$control" "$suite/tools/compare_fields.py" \
        --output "$runs/hs192-vs-$control.json"
done
```

`score_probe.py` reports cold candidate publication and the +100/+200 events. Use `hold_confirmed` to identify a verified candidate. The audit checks the two archived endpoints, including mass loading, imaginary-density limits and the six registered physics scores. Each launch writes its resolved environment, GPU identity, native source revision and binary digest next to the fields.
