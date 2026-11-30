# HS192 learned seeding and density experiments

The experimental solver and data producer use separate build options. The archived HS192 control uses native bonds with the qualified mixed-to-FP64 recipe. Run `research/hs192/tools/run_case.py` with `--recipe HS192` to reproduce that trajectory. The independent FP64 comparison uses `--recipe reference` against the same registered fixture. Keep their candidate and +200 products for both comparisons.

## Builds

Build the corpus producer with `-DSCFT_HSML_CORPUS`. Its launcher enables immutable taps with `--set HSML_CAPTURE 1`. The optional `--set HSML_CAPTURE_REJECTED 1` archives a rejected trial separately. The installed producer has CUDA images for compute capabilities 7.5 and 8.6. The ordinary native and opt-in density timing builds have compute capability 7.5 images.

Build the density evaluator with `-DSCFT_HSML_INFERENCE`. At startup, `HSML_PLUGIN` and `HSML_WEIGHTS` supply the shared library and TorchScript model through `run_case.py --set`. Load them only for an experimental arm. `HSML_SHADOW` measures same-field prediction on a native trajectory. `HSML_EARLY_UPDATES` accepts 1, 2, 4 or 8 early proposals followed by a native audit. `HSML_MAX_FORCE_ERROR` supplies the prespecified pressure and exchange tolerance in units of (C). The code resets the mixing history after handover and restores the native anchor after a failed audit. The supported live path is a canonical mixture of two unsmeared 40-site homopolymers with a static particle species. Native propagation handles unsupported states.

`HSML_FIXED_WORK` and `HSML_LATE_CADENCE` select the late exploratory driver. Use an FP64 start, a 200-update cap and `--unset STABLE_ENDPOINT`. Both branches restart from the same exact native auxiliary arrays. A fresh native repair run provides the qualifying trajectory and incurs its full time.

## Data and commands

- `tools/population.py` registers the geometry attempts, parent-exclusive splits, reserve draws and blind factorial cases.
- `tools/corpus_dispatch.py enqueue` and `worker` use a shared disk queue. Each worker claims one case on its current idle GPU. The archived case directory appears after the solver, checks and atomic platter copy finish. `recover-after-workers-exit` reconciles interrupted claims after every worker from that batch has exited.
- `tools/audit_corpus.py` matches captured raw arrays to their native endpoints. `tools/replay_case.py` exports exact native complex auxiliary fields and compares native force and fixed-potential evaluations. Independent reference audits are written separately per case.
- `tools/train_model.py` learns from native training labels and monitors the parent-exclusive validation split. `tools/infer_seed.py` produces a phase-separated complex seed. `tools/shadow_validate.py` measures the density model on exact native potentials and compares with a local ridge fit.
- `tools/run_arm.py` measures a cold arm from before seed construction and includes inference and restart costs. `tools/campaign.py` freezes selection on validation parents, checks all four arms against their paired native control and independent FP64 reference, and tests two independent deployments. `tools/late_audit.py` compares the native rebuilds at matched update counts.

The installed packet lives at `/homes/deand/scft_race/HS192_ML_Exploration`. Its `tools` directory contains the launch scripts, and `RUN_STATE.md` and `logs` record the live campaign. Glados uses `/rsoxs/deand/scft_fast/benchmarks/hs192-ml-0bZm1e`. Wheatley uses `/wrk/rsoxs/deand/scft_fast/benchmarks/hs192-ml-0bZm1e` for the same data. The models, raw fields, scratch archives and PyTorch uv environment live on that platter. See the packet's `contracts` directory for qualification thresholds, deadline conventions and the corpus schema.

## Retry campaign

The [HS192 ML retry report](HS192_ML_Retry_Report.md) records the cold +200 timings, endpoint audits and decision gates. Build the optional scalar guard with `-DSCFT_HSML_RETRY`. Use `run_case.py --mode force-probe --precision 0 --set FORCE_SCALARS 1` to request its compact FP64 force summary.

The site scripts in `site/retry` were installed in `/homes/deand/scft_race/HS192_ML_Retry_Tickets/tools`. They expect the retry packet directory layout, including both `data-root.txt` files, the pinned scalar and native worktrees and binaries, the prior Torch uv environment, and the shared GPU reservation and PID wait helpers. The packet's `RUN_STATE.md` lists each stage and its prerequisite. Its `logs` directory contains the actual exit markers and launch output.
