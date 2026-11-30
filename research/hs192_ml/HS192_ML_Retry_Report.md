# HS192 ML retry report

The retry reused the existing HS192 corpus and completed on Glados RTX 8000s. The fastest learned seed improved median cold verified +200 time by **1.15%**, below the **2%** validation gate. None of the six density variants passed the early-response gate. The native HS192 recipe remains the incumbent.

## Wave-one audit

The archive reconciled 25 native/density pairs and nine matched four-arm cases. The initial-force guard rejected all 18 learned seed attempts. All 34 learned density evaluations rolled back after a same-field native audit. Median deployed packing, inference and scatter cost **373 ms** per learned density call versus **214 ms** per native mixed-density call, before learned audit and rollback costs.

## Native comparator

- A1 published candidate fields at 193.57 s and verified +200 fields at 336.09 s. Independent FP64 parity True.
- A2 published candidate fields at 196.05 s and verified +200 fields at 335.28 s. Independent FP64 parity True.
- Feature-off field and trace parity True.

## Scalar seed screen

- interface guard parity True. Cold full and scalar guards took 11.33 s and 6.41 s. Output bytes fell from 1,245,709,927 to 240.
- zero guard parity True. Cold full and scalar guards took 12.15 s and 7.46 s. Output bytes fell from 1,245,709,927 to 247.
- network-0.5 guard parity True. Cold full and scalar guards took 12.79 s and 6.36 s. Output bytes fell from 1,245,709,921 to 247.
- The scalar build with its feature off matched the native prefix. Maximum error in the odd contour, singleton and asymmetric complex checks was 0.

## Validation speed and physics

R1 screened the analytic interface, zero correction, wall-distance table and three network gains through update 20 on three validation parents. R2 screened nine field starts, including geometry-only ridge corrections and corrections from an exact native update-20 anchor. The full-gain geometry-only correction and deterministic damped anchor advanced from R2 to paired +200 timing. The learned anchor correction was evaluated in the short screen.

| Ticket | Draw | Arm | Candidate fields s | Verified +200 s | Both endpoint audits |
| --- | --- | --- | ---: | ---: | --- |
| R1 | 19220000 | interface | 188.86 | 323.25 | pass |
| R1 | 19220000 | table | 185.12 | 318.79 | pass |
| R1 | 19220001 | table | 186.07 | 319.97 | pass |
| R1 | 19220001 | interface | 184.98 | 318.57 | pass |
| R2 | 19220000 | interface | 190.28 | 324.94 | pass |
| R2 | 19220000 | anchor-damped | 228.65 | 365.54 | pass |
| R2 | 19220000 | geometry-full | 183.66 | 319.33 | pass |
| R2 | 19220001 | geometry-full | 182.07 | 316.33 | pass |
| R2 | 19220001 | anchor-damped | 220.34 | 354.69 | pass |
| R2 | 19220001 | interface | 184.97 | 318.16 | pass |

Clocks include method-specific seed I/O, screening and native continuation. The native continuation peaked at **15.42 GiB process** and **16.16 GiB board** across all ordered arms in the table. The learned geometry seed saved 5.61 and 1.83 s at +200. The wall-distance table saved 4.46 s on one parent and cost 1.40 s on the other.

## Anchored response and the repeating-density gate

- Two models were refit on 64 existing draws from four training parents. The absolute and differential fit loops took 54 and 64 s, with about 2.5 GiB peak reserved CUDA memory. The early response gate used fresh, matched native states at updates 20 and 24 on three validation parents.
- Early absolute FP32 packing and prediction took 0.067 s median in the offline screen.
- anchored-old-fp32 beat the frozen, local and radial controls in both force channels on 0/3 parents. Optimistic savings over 96 mixed evaluations were 9.22 s.
- anchored-old-fp16 beat the frozen, local and radial controls in both force channels on 0/3 parents. Optimistic savings over 96 mixed evaluations were 12.15 s.
- anchored-refit-fp32 beat the frozen, local and radial controls in both force channels on 0/3 parents. Optimistic savings over 96 mixed evaluations were 10.31 s.
- anchored-refit-fp16 beat the frozen, local and radial controls in both force channels on 0/3 parents. Optimistic savings over 96 mixed evaluations were 12.04 s.
- differential-fp32 beat the frozen, local and radial controls in both force channels on 0/3 parents. Optimistic savings over 96 mixed evaluations were 15.48 s.
- differential-fp16 beat the frozen, local and radial controls in both force channels on 0/3 parents. Optimistic savings over 96 mixed evaluations were 16.50 s.
- The measured response and cost gate closed R4. Repeating and combined live trials were gated out.

The 9–16.5 s estimates are upper bounds from standalone inference, before native scatter, solver integration and recovery costs. The best differential variants improved exchange response on all three parents, while pressure error remained above the strongest cheap control on each parent.

## Seed confirmation and stage status

- anchor-damped recorded -11.99% median speedup across 2 qualified validation pairs.
- geometry-full recorded +1.15% median speedup across 2 qualified validation pairs.
- table recorded +0.47% median speedup across 2 qualified validation pairs.
- No seed route earned holdout confirmation.
- r0-control exited with status 0.
- r1-build exited with status 0.
- r1-off exited with status 0.
- r1-scalar exited with status 0.
- The R1 seed wrapper exited with status 2 after the final run because its script was revised while the wrapper was active. R2 verified all 18 prefix records and both complete +200 pairs before proceeding.
- r2-fields exited with status 0.
- r3-refit exited with status 0.
- r3-response exited with status 0.
- r3-small exited with status 0.
- r5-seed exited with status 0.

## Reproducibility

- The retry driver snapshot is `0cd5681` on branch `research/scft-hs192-ml-retry`. The research scalar-probe binary was built from `5b40613`.
- The wave-one corpus and independent references are in `/rsoxs/deand/scft_fast/benchmarks/hs192-ml-0bZm1e`. Retry timing, parity, model and gate artifacts are in `/rsoxs/deand/scft_fast/benchmarks/hs192-ml-retry-YJA1mR`.
- Ticket packet, stage logs, run state and generated evidence are in `/homes/deand/scft_race/HS192_ML_Retry_Tickets`. The packet came from `/resdata/DeLongchamp/scft_pass/HS192_ML_Retry_Tickets.zip`.
