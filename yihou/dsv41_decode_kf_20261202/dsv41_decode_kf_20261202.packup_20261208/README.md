# DSv4.1-Flash decode KF, incremental packup 20261208 (work after packup_20261206 / infera 44084a898)

**Covers:** 2026-12-06 ~12:00Z to 2026-12-08 ~10:30Z (UTC). **Packed:** 2026-12-08 ~10:20-11:00Z.
**Status: part 20 IN PROGRESS** (crusoe job 395795 on `crsuse2-m2m-v3-027` running the forced-dispatch pass rid 13;
refresh with `parts/20_aklr_force_dispatch/STATUS.md`). Parts 18-19 done; openai n04-29 (job 37811) released 05:39:41Z.

Task (root `CLAUDE.md`, `mission.md`): cut decode TPOT of SGLang PD DeepSeek-V4.1-Flash on MI355X at medium concurrency
(D running/rank < 40) by >= 2x on the top-4 decode kernels, aiming at interactivity +50%; final KPI = AKLR submission.
Narrative source: `yihou/dsv41_decode_kf_20261202/mission.md` l.262-269 (from the 44084a898 line to the end).

Previous kits (not repeated): packup_20261204 (parts 1-6), 20261204b (7-11), 20261205 (12-15), 20261206 (16-17,
`../dsv41_decode_kf_20261202.packup_20261206/README.md`).

## What changed since packup_20261206
1. 12-06 12:02-12:35Z (no part; `mission.md` l.262-263): packup_20261206 committed as 44084a898 and pushed; KB PRs #16-#20
   went through 3 verifier fix rounds (57 issues in round 1). Heads: #16 799d6bd5f, #17 3e60473a3, #18 3ce258ed4,
   #19 ebae3bc81, #20 f0697158; remaining low items listed in `mission.md` l.263.
2. 12-08, user: "push GEMM -> AKLR" (`mission.md` l.264). **Part 18**: GEMM bench on the 0.5.23 image vs aiter's
   preshuffled GEMM (the real 0.5.23 + #515 incumbent). **Part 19**: forge2's CPU options to get our GEMM served under
   preshuffle (option a = b_shuffled kernel, option b2 = per-(N,K) opt-out) + PR #511 rebase check.
3. 12-08, user approved a forced-dispatch AKLR arm (`mission.md` l.267). **Part 20**: measured-dir forcing + b2, 4-arm
   c320 pass (on / forces / force / overlay), running.

## Headline numbers
### Part 18, GEMM bench g2 (openai n04-29, 0.5.23 image, M <= 256, 3 trials, all 5 (N,K))
Source `parts/18_gemm_preshuffle_bench/results/results_oai_20261208/results_g2/SUMMARY.md` l.145-168:
| pair | geomean | rows |
|---|---|---|
| aiter_plain / aiter_ps | **0.851** | 181 (l.145) |
| forge / aiter_plain | **1.108** (served rows **1.235**, 66 rows, l.165) | 181 (l.147) |
| forge / aiter_ps | **0.943** (served **1.021**, **22/66 rows >= 1.05**, l.166) | 181 (l.148) |
| aklr_port / aiter_ps | **1.007** | 129 (l.146) |
| forge_ps (option a) / aiter_ps | **0.852** | 129 (l.149) |
g1 (05:31Z) failed timing for every arm: the AKLR kernel tracer must be imported before the first kernel; fixed in
`bench_gemmps.py` (`parts/18_gemm_preshuffle_bench/patches/g1_to_g2_tracer_import_fix.diff`).
### Part 19: option a is ~15% slower than its row-major twin, cause open
forge_ps / aklr_port 0.846, all 129 rows < 1.00 (g2 SUMMARY.md l.150). Offline gfx950 ISA: identical global-load / MFMA /
LDS instruction counts, +45 / +24 total instructions (address ALU, s_nop/s_waitcnt) at M 6 / 156 (part 19 README).
Access pattern suspected, not measured; GPU counter profiling needed.
### Part 20: no numbers yet (pass running since 10:16Z).

Bars (mission): >= 2x per op on the top-4 kernels: still mHC only (round 3, packup_20261205). Interactivity +50%: best e2e
+16.2% (alk12 vs native on 0.5.23, packup_20261205). **Not met**; nothing in this window changes either number.

## Answers to the user's 12-08 questions: AKLR dispatch rules and knobs
Read from AKLR source at the D engine's tree, merge `648f7597` (rid 6; `aklr/core` identical in `7cf8a017`, checked with
`git diff --stat 648f7597 7cf8a017 -- aklr/core` = empty), worktree `/var/tmp/yihou/aklr_force_20261208/aklr_force_wt`.
**Dispatch rules** (per contract, per call):
1. The plugin route decides if the call is in contract. DSv4 routes are gated to sglang 0.5.23
   (`@sglang_route(..., versions=("0.5.23",))`, e.g. `aklr/plugins/sglang/layers/mxfp8_linear/api.py` l.21-23). The GEMM
   route returns `out_of_contract` for a **preshuffled weight**, a bias, 0 rows or deterministic inference (api.py l.35-42)
   — this is why our 112 GEMM keys served 0 calls under #515 (part 20).
2. The call's FastKey (its exact Point; size axes the schema marks `any_size` excluded) is looked up in a table built from
   the schemas' workloads: no key -> `out_of_contract`; key with no workload -> `no_workload`
   (`aklr/core/runtime/dispatch/_dispatcher.py` l.53-74 FallbackReason, l.153-166 lookup). Exact-size dispatch: an M with
   no workload is never served.
3. A key is served iff at least one of its workloads **qualifies** and none has accuracy `failed`
   (`_dispatcher.py` l.114-121). qualifies = `accuracy != "failed" and (min_speedup <= 0 or speedup >= min_speedup)`
   (`aklr/core/contract/spec/_workloads.py` l.42-45). Unserved keys report `not_qualified` / `inaccurate` / `not_measured`.
4. Everything unserved falls back to the caller's own kernel (sglang / aiter); P has no AKLR in our chain
   (`parts/20_aklr_force_dispatch/aklr_force_20261208/kit_force_v2/pd/go_cru_aklr.sh` l.20-21).
**Knobs** (`aklr/core/platform/env.py`):
| env | meaning | default | lines |
|---|---|---|---|
| `AKLR_DISABLE` | `1` = every contract falls back; `0`/unset = none; else comma list of contract ids to disable | `0` | l.30, l.75-80 |
| `AKLR_MIN_SPEEDUP` | least measured speedup a workload needs to be served; `<= 0` also serves **unmeasured** workloads, **never a failed (inaccurate) one** | `1.05` (`DEFAULT_MIN_SPEEDUP`, l.44) | l.31, l.105-106 |
| `AKLR_MEASURED_DIR` | ONE directory laid out like the checkout; each committed schema file is read from there if the same repo path exists, else the committed file (`aklr/core/contract/registry.py` l.130-132) | unset | l.36, l.113-116 |
| `AKLR_TRACE` | `0` / `plugin` / `op` / `all`: log each distinct call once | `0` | l.40, l.61-68 |
What no knob can do: serve an `inaccurate` (failed) workload (needs an edited measured schema: part 20 `measured_force`),
serve a `no_workload` M (needs a new workload in the schema), or serve an `out_of_contract` call (needs code: part 19 b2 or
option a). Part 20 uses AKLR_MEASURED_DIR + b2 and leaves AKLR_MIN_SPEEDUP at 1.05.

## Parts
| part | content | status |
|---|---|---|
| [`parts/18_gemm_preshuffle_bench/`](parts/18_gemm_preshuffle_bench/README.md) | 5-arm GEMM bench kit + g1 (failed, tracer import order) / g2 results, the fix | done |
| [`parts/19_gemm_aklr_options/`](parts/19_gemm_aklr_options/README.md) | option a (b_shuffled) + b2 opt-out diffs, addressing tests, ISA dump, audits, PR #511 rebase check (50 behind fce3cd8ad, no conflicts) | done (cause of option-a slowdown open) |
| [`parts/20_aklr_force_dispatch/`](parts/20_aklr_force_dispatch/README.md) | forced-dispatch kit v1/v2, measured dirs, dispatch sim, reviewer HIGH finding, NFS snapshot, `STATUS.md` | **IN PROGRESS** |
| [`parts/24_validate3_alk16_gap_launch/`](parts/24_validate3_alk16_gap_launch/README.md) | validate3 (mxfix 11/11+10/10), alk16 overlay idx4 e2e (TPOT 8.67, bin 21-40 30.14), gap pass rid 15 (KPI: forced smla closes 79% of 2.25 ms; single-window per-op attribution 40%, not resolved) | done; per-op attribution open |
| [`parts/25_smla_audit_phase0_rid18/`](parts/25_smla_audit_phase0_rid18/README.md) | smla provenance/activation audit (all 0.5.23 overlay gains ran broken MX_QK; real AKLR-on vs fixed overlay gap 0.49 ms), phase 0 eager check v3-155 (fix lossless: 36 dB, 3-7% faster than MX off), rid 18 launch | done; rid 18 running |
| [`parts/26_rid18_round1_moe_routing/`](parts/26_rid18_round1_moe_routing/README.md) | rid 18 round 1: broken MX_QK speed = MoE routing collapse (eff experts 53 vs 83; MoE 1.69 of 1.78 ms), fix lossless, AKLR-on vs fixed overlay 0.94 ms (smla coverage +1.07, indexer/gemm -0.41 each); AKLR PRs #510-#514 rebased | interim; round 2 running |
| [`parts/27_rid18_final_smla_cov/`](parts/27_rid18_final_smla_cov/README.md) | rid 18 final (2 rounds replicate MoE routing collapse; AKLR-on vs fixed overlay kernel-sum -0.02 ms, smla +1.00 offset by gemm/indexer) + AKLR smla coverage (page-256 schemas; lean variant all rows >= 1.05) | done; rid 19/20 running |
| [`parts/28_rid19_clean_onfix_inputs/`](parts/28_rid19_clean_onfix_inputs/README.md) | rid 19 clean (no recorder): fixed overlay TPOT 8.65 vs AKLR-on 8.87 (KPI 0.38 ms; AKLR kernel-sum 0.40 ms faster; smla -0.81 is the deficit); onfix (merged AKLR + lean smla) inputs for rid 20 | done; rid 20 pending node |
| [`parts/29_rid20_aklr_beats_overlay/`](parts/29_rid20_aklr_beats_overlay/README.md) | rid 20: updated AKLR (main + #510-#514, #512 525a59b55) TPOT 8.39 vs accuracy-correct overlay 8.54 (same node); #512 update patches; deploy measured dir | done; gn20 reference pending |

Top level: `REPRODUCE.md`, `environment.md`, `notes.md`, `secrets.md`, `GIT_SLIM.md` + `GIT_SLIM_FILES.txt`, `scripts/`
(`make_git_slim.py`, `secret_scan.sh`, `check_refs.py`).
