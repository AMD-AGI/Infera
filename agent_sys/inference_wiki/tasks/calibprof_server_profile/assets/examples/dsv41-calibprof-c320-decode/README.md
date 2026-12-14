# dsv41-calibprof-c320-decode: calibrated rocprofiler window of the DeepSeek-V4.1-Flash SGLang 1.0 PD D engine at AgentX c320 (MI355X)

**Tags** `scope:di` `goal:max-tput` `kind:handoff` `stage:d` `bottleneck:kernel` `method:calibrated-profiling` `model:deepseek-v4-1-flash` `engine:sglang` `hardware:mi355x` `evidence:historical`

**Source** Infera Knowledge handoff `dsv41-calibprof-c320-decode` (release proposal, pending source review). This public extract preserves selected artifacts of the recorded run.

The extract retains the table and steps of four measured scheduler
processes, bounded-window smoke verdicts, a
[sanitized driver-log excerpt](items/result/driver.log), matching
configuration and raw-trace digests. The original trace table has no TP
labels. The task validator checks distinct process coverage and binds the
four process windows by PID, then verifies the original in-window events
against the counts and durations. This capture used physical TP4 and DP1.
Its separate attention-DP4 axis shares those four processes. Read the
retained tables or regenerate
the window using the task's published kit and your serving harness. The
archived command records the original sequence and expects the external
allocation and launch kit. Raw GPU traces and the full driver log remain
in the source archive.

## Reproduce the retained tables on CPU

Set `ARTIFACT_DIR` to a writable campaign artifact directory. Run this from
the handoff root to regenerate the two family tables from the retained
four-process JSON.

```sh
python3 -I items/kit/family_remap/calib_families_regen.py items/result/table.json \
  --families "$ARTIFACT_DIR/calib_families.md" \
  --top-kernels "$ARTIFACT_DIR/calib_top_kernels.md"
cmp items/result/calib_families.md "$ARTIFACT_DIR/calib_families.md"
cmp items/result/calib_top_kernels.md "$ARTIFACT_DIR/calib_top_kernels.md"
```

## Purpose

Kernel-level profile of the decode (D) engine of a live, loaded SGLang PD deployment, taken to decide which decode
ops to optimise (mission `dsv41_decode_kf_20261202`, step 2 "measure: bench + profile, select the top hot ops,
cross-validate three tools"). This handoff is the third of those tools: the team-calibrated rocprofiler-sdk fork
(`${FORK_URL}`, branch `diag/rocm72-capture-node-map-v35` @ `ae7c95f4aa81330c1c5e05a5ee3ebc7977d8496b`, json-tool,
mode `window`) inside the D engine only (TP4 attn-DP4 EP4, 4 scheduler ranks) of the 2P1D AgentX c320 stack,
run tag v200c2, 2026-12-02 (window opened 17:02:13Z).

Success criteria (the bar of this kind, from RUNPLAN S1/S3 and the task readme): every TP x DP rank of the config closes a
window of >= CALIB_STEPS (20) VERIFY steps; causality violations 0; (unattributed + outside-forward) ms <= 5% of VERIFY kernel
ms on every rank; smoke window-mode PASS before the server run.

It also records the fix that made the profiler load at all on SGLang 1.0: a `.pth` boot hook (see Watch out 1), because
SGLang 1.0 execs its scheduler ranks with a reduced environment and a PYTHONPATH `sitecustomize` hook never runs there.

Full reproduction kit (all parts of the mission, e2e baseline, scripts, notes): infera commit `626535bab`, path
`${OWNER_DIR}/dsv41_decode_kf_20261202/dsv41_decode_kf_20261202.packup_20261204` (this handoff copies its
`parts/1_measure/results/calib_v200c2/` and `parts/1_measure/scripts/calibprof/`).

## How to run

`items/command` (bash, executable) runs zero -> result with the variables of "Environment" exported
(`KIT`, `OUT`, `JOB`, `NT`, `NFS_ROOT`, `NODE_SCRATCH`, `REMOTE`, `FORK_URL`, optional `OWNER_TAG`):
1. On a host with GitHub: clone the fork and pack the rocprofiler-sdk source (`items/kit/prep_source.sh`; expect source
   sha256 `cf0f8e17ae99a8c841acf6166c91bc3989092e2e1605e49c7b78c99e793baf61`).
2. Stage the kit (without `repo/`) to `${NFS_ROOT}/dsv41_decode_kf/calib_profiler` (= `node/env.sh` CP).
3. Node: `node/step0_build.sh 32` builds in a GPU-less container from the serving image; wait for `build/BUILD_OK`.
4. Node: `node/step1_smoke.sh 7` on an idle GPU; the window probe must PASS. The newest `$LCP/out/smoke-<UTC>/` dir is
   copied to `$OUT/smoke/` (this provides `validate-window.json` for step 6; `items/result/smoke/` holds the 12-02 copy).
5. Node: `setsid nohup bash .../node/step2_profile_pd.sh <JOB> <NT> 320 20 3` launches the PD stack via
   `node/go_cru_nightly_calib.sh` (= go_cru_nightly.sh + read-only mounts of the build and the `.pth` hook), waits for
   AgentX scored minute >= 3 and min D running >= 20/rank for 3 x 10 s, touches `start_window`, waits for 4 closed windows,
   kills only its own driver chain by PID, drains D, finalizes, stops its own containers by exact name. Deletes nothing.
   Mandatory pre-client gate: every D rank has `calib-<pid>.log` in the D container's `/tmp/calib`.
6. CPU: `analysis/calib_table.py <trace_dir> --out <prefix>` -> table.md/json; `analysis/calib_summary.py table.json
   validate-window.json --config config/calibprof-dsv41-d-c320.json --out summary.json` -> gates;
   `OWNER_TAG=<tag> python3 -B analysis/selftest.py <scratch with an OWNER_TAG path component>` -> `selftest OK`.
7. CPU: `family_remap/calib_families_regen.py table.json --families calib_families.md --top-kernels calib_top_kernels.md
   --tag <NT>` -> the family roll-up and per-kernel tops (see Watch out 4 for its provenance).

External dependencies (not in this handoff): PD launch chain on NFS `${NFS_ROOT}/dsv41_vllm_pd_20261119/runs/chain`
(reference copies of `s3_pd_2p1d4_8.sh` / `s3_pd_lib8.sh` / router cmd of v200c2 in `items/kit/pd_chain_v200c2/`); AgentX
client venv `${NFS_ROOT}/dsv41_vllm_pd_20261119/venv-agentx`; model `${SHARED_MODELS}/deepseek-ai/DeepSeek-V4.1-Flash`
staged to `${NODE_SCRATCH}/dsv41_ref_repro/models/DeepSeek-V4.1-Flash`; Engram GTT overlay
`${NFS_ROOT}/dsv41_vllm_pd_20261119/overlays/e2_engram_gtt_main/engram.py`. Access needed (names only): cluster login
node + `spur exec` into the held job, GitHub read access to the fork, anonymous Docker Hub pull.

Raw traces are referenced, not copied (each > 4 MB; sha256 also in `items/result/traces.sha256`):

| file (cluster NFS) | bytes | sha256 |
|---|---|---|
| ${NFS_ROOT}/dsv41_decode_kf/node_v3200_final/calib_traces/trace-31326.json | 75,763,936 | f9748033110a9b17674c7d454acff2cac036da32716e02d6cfd6458b9e7360d5 |
| ${NFS_ROOT}/dsv41_decode_kf/node_v3200_final/calib_traces/trace-31327.json | 76,277,996 | 2dbc315fe7bb40436ef48061b25988a9118e4b006d6afd18f8cf6f19a8ef41be |
| ${NFS_ROOT}/dsv41_decode_kf/node_v3200_final/calib_traces/trace-31328.json | 76,359,612 | 113b0449a4a674d9a0368fe440ebbd25f3e683019775a6c38952577d3357cdd7 |
| ${NFS_ROOT}/dsv41_decode_kf/node_v3200_final/calib_traces/trace-31329.json | 76,322,347 | 909124baa74a701fbf850ae262634d830d0e540bf1c60009e39f3d65924c6991 |
| ${NFS_ROOT}/dsv41_decode_kf/calib_profiler/stage/rocprof-sdk-src.tar.gz | 68,698,391 | cf0f8e17ae99a8c841acf6166c91bc3989092e2e1605e49c7b78c99e793baf61 |
| ${NFS_ROOT}/dsv41_decode_kf/calib_profiler/stage/wheels/cmake-3.31.10-...manylinux2014_x86_64.whl | 27,808,794 | 2f766bb46367e5e0559fa33184653754bce044583a06014dcaebf8e6dff8a1f1 |

(`node_v3200_final` is the real directory name, as in commit 626535bab.) The fork clone (~613 MB) is re-clonable at
ae7c95f4. Copy NFS files with `ssh | tar x` streaming, not scp + rm.

## Result

Gates (`items/result/summary.json`; status `kept`), against the bar:

| gate | bar | measured | verdict |
|---|---|---|---|
| ranks with closed window | = TP x DP of config = 4 | 4 of 4 (pids 31326-31329) | pass |
| VERIFY steps per rank | >= 20 | 20 on every rank (window closed reason=steps) | pass |
| causality violations | 0 | 0 | pass |
| worst (unattributed + other) / VERIFY kernel ms | <= 0.05 | 0.0169 (unattributed 0 ms; other 9.7-11.4 ms of ~673 ms) | pass, margin 0.033 |
| smoke window-mode | PASS | PASS (causality 0/170); capture probe PASS too | pass |
| provisional | false | false | - |

VERIFY step (bs median 36-38 per rank, 20 steps x 4 ranks): 33.46 ms summed kernel time per step over the per-kernel rows
(per-rank `verify_kernel_ms_per_step` 33.64-33.67; GPU span 33.51-33.54 ms). Families (`items/result/calib_families.md`,
rank mean ms/step and share of the 33.46 ms):

| family | ms/step | share |
|---|---|---|
| moe_experts | 11.334 | 33.9% |
| collective | 6.794 | 20.3% |
| gemm_fp8_dense | 4.455 | 13.3% |
| sparse_attention | 2.813 | 8.4% |
| mhc_norm | 2.058 | 6.2% |
| elementwise_misc | 1.279 | 3.8% |
| wo_a_batched | 0.945 | 2.8% |
| gemm_bf16_hipblaslt | 0.943 | 2.8% |
| indexer_logits_q + indexer_topk_select | 0.679 + 0.480 | 2.0% + 1.4% |
| rest (act_quant, router, kv write, copy, silu, engram, other) | 1.679 | 5.0% |

DRAFT step: 2.67 ms kernel/step (collective 18.1%, bf16 hipBLASLt GEMM 14.9%, MoE 13.3%, FP8 dense GEMM 12.9%).
Top-4 VERIFY families (MoE, collectives, FP8 dense GEMM, sparse MLA) = 75.9%; compute-only top-4 (MoE, FP8 dense GEMM,
sparse MLA, mHC) = 61.8% here, summed from this table (VERIFY only). The packup part 1 README states, verbatim: "top-4 at
2x incl. collectives: -37% (tool3 B32) / -35% (calib); compute-only top-4 (MoE, GEMM, smla, mHC) 64% -> -32%"; its 64% is
on a different basis than the 61.8% above and was not re-derived here. Per-kernel tops: `items/result/calib_top_kernels.md`;
per-rank per-phase per-kernel: `table.md` / `table.json`; aiter tuned-config shapes logged during the window:
`aiter_tuned_shapes.txt`, `aiter_shapes_summary.md`.

Cross-check (packup part 1): the D-log step for D running 21-40 in the unprofiled baseline repro v200mp was 34.63 ms;
tool3 B32/L128k 33.33 ms (both on node A, the node of this profile). These are context, not gates of this kind.

## Later: what the profile predicted vs what was measured (added 2026-12-06, corrected v3)

Not part of the gated result above; nothing here was re-run for this handoff. Every source is a committed file in
AMD-AGI/Infera branch `dev/yihou/dsv41`, under `${OWNER_DIR}/dsv41_decode_kf_20261202/`: P04 =
`dsv41_decode_kf_20261202.packup_20261204/parts` (commit `626535bab`), P05 = `dsv41_decode_kf_20261202.packup_20261205/parts`
(commit `cd9439778`), P06 = `dsv41_decode_kf_20261202.packup_20261206/parts` (commit `44084a898`). Bins: Forge bin M =
21-40 requests/rank, the bin of this window (bs 36-38).

Nodes (host names withheld; all MI355X x8): node P = the primary platform node of this profile, the same node that the Environment
section calls node A (the Environment letters B / C / D are unrelated to Q / R / O / S below); node Q = a second primary platform node (Forge
rounds 1-2 tool3 A/B); node R = a third primary platform node (round-2-head tool3 A/B + LOO and the 12-04 e2e); node O = an
alternate platform node (round-3-head tool3 A/B + LOO); node S = a fourth primary platform node (0.5.23 image e2e below). Rows on
different nodes are not a same-node comparison; no cross-node noise band was measured.

Timeline of the decode-step numbers that followed this profile (SGLang 1.0 nightly image unless noted). The number column
mixes three metrics, named in each row: profiled kernel ms/step (12-02), tool3 in-process decode step ms (12-03 to 12-05 tool3 rows),
and an e2e D step median estimated from D server.log lines (12-04 e2e):

| date | node | what | number | source |
|---|---|---|---|---|
| 12-02 | P | this window, VERIFY kernel ms/step | 33.46 | above |
| 12-03 | Q | tool3 A/B (B32, L128k), Forge r1 overlay mHC + smla + GEMM; at B32 only GEMM + mHC were active (smla plan covers rows <= 120, hits at B8 only) | 33.284 -> 32.221 (-3.19%) | P04 `3_forge_r1/results/t3_abc/ab_table_abc2.md`, `3_forge_r1/README.md` |
| 12-03 | Q | tool3 A/B (B32, L128k), Forge r2 overlay mHC + smla + GEMM; at B32 only GEMM + mHC active (same smla limit) | 33.315 -> 31.797 (-4.56%) | P04 `4_forge_r2/results/ab_table_abr2.md`, `4_forge_r2/README.md` |
| 12-04 | R | tool3 A/B, 6 ops, r2 heads (B8 / B32 / B40) | -7.68 / -5.69 / -5.19% (B32 A 33.373 ms) | P04 `5_overlay5_ab/results/r5_summary.md` |
| 12-04 | R | e2e c320, 6-op overlay vs native, D step median bin 21-40, ESTIMATED from D `Decode batch` log lines (running x accept / gen_tput), not a kernel timer; single run per arm; running mean 25.4 (native) vs 23.8 (overlay) per rank, within-bin composition shift not separated | 34.93 -> 31.06 ms (-11.1%) | P04 `6_e2e_c320/README.md` |
| 12-05 | O | tool3 A/B, 6 ops, r3 heads (B8 / B32 / B40) | 21.163 -> 19.368 / 33.664 -> 31.303 / 37.515 -> 34.814 (-8.48 / -7.01 / -7.20%; 1 / 2 / 1 reps) | P06 `16_r3_tool3_openai/README.md` (table `results/results_oai/t3ab_r3o/ab_table_r3o.md`) |

The 12-04 and 12-05 tool3 rows ran on different nodes (R primary platform, O alternate platform) with different heads; their A arms at
B32 differ (33.373 vs 33.664 ms).

Expected saving = VERIFY family ms of this profile (node P) x (1 - 1/per-op speedup), against the tool3 leave-one-out
(LOO) saving at B32 L128k (saved = LOO arm - all-ops arm). Per-op speedups for mHC / smla / GEMM / indexer / MoE: Forge
sealed final re-measures, bin M (r2: P04 `4_forge_r2/README.md`; r3: P05 `14_forge_r3_final/README.md`). Router top-k is
not a Forge op: both overlays use the aiter main `826369e9a` top-k kernel, and its 1.56x is a tool3 B32 L128k kernel-profile
ratio (`moe_router_topk` 316.8 -> 203.4 us/step, P04 `4_forge_r2/results/a_vs_c_families_r2.md`), not a bin-M re-measure.
LOO r2 heads: node R, P04 `5_overlay5_ab/results/r5_summary.md` (1 run per LOO arm; all-ops arm 31.475 ms, 2 runs: 31.474 / 31.476). LOO r3 heads
(indexer and top-k only): node O, P06 `16_r3_tool3_openai/README.md` (3 reps per arm, all-ops arm 31.320 ms, min-max ranges
do not overlap).

| op (calib family) | ms/step here (share) | per-op speedup r2 / r3 | expected saved r2 / r3 ms | LOO saved, r2 heads (node R, 1 run per LOO arm) | LOO saved, r3 heads (node O, 3 reps) |
|---|---|---|---|---|---|
| mHC (mhc_norm) | 2.058 (6.2%) | 1.756 / 2.031 (Forge bin M) | 0.886 / 1.045 | 0.734 | - |
| sparse MLA (sparse_attention) | 2.813 (8.4%) | 1.534 / 1.652 (Forge bin M) | 0.979 / 1.110 | 0.708 | - |
| FP8 dense GEMM (gemm_fp8_dense) | 4.455 (13.3%) | 1.166 / 1.182 (Forge bin M) | 0.633 / 0.686 | 0.561 | - |
| DSA indexer (indexer_logits_q + indexer_topk_select) | 0.679 + 0.480 = 1.159 (2.0% + 1.4%) | 1.316 / 1.407 (Forge bin M) | 0.278 / 0.335 | 0.222 | 0.174 |
| routed MoE (moe_experts) | 11.334 (33.9%) | 1.140 / 1.147 (Forge bin M) | 1.391 / 1.453 | 0.189 | - |
| router top-k (moe_router_topk) | 0.315 (0.9%) | 1.56, same kernel in both (tool3 kernel-profile ratio, not Forge) | 0.113 | 0.124 | 0.145 |

Read-only observations (no mechanism measured):
- Same-head pairing, expected minus LOO: r2 expectation vs r2-head LOO (node R) differs by at most 0.3 ms for mHC (0.152), smla (0.271), GEMM
  (0.072), indexer (0.056) and top-k (-0.011); r3 expectation vs r3-head LOO (node O): indexer 0.161, top-k -0.032 ms.
  Cross-head pairing (r3 expectation vs r2-head LOO) is larger: smla 1.110 - 0.708 = 0.402 ms, mHC 1.045 - 0.734 = 0.311 ms.
  For MoE the r2-head LOO saving (0.189 ms) is ~7x below the r2 expectation (1.391 ms). Whether the Forge MoE workset covers
  the same kernels as the `moe_experts` name rules was not checked. The 6-op LOO savings sum (2.538 ms) exceeds the all-ops
  saving (1.898 ms) at B32 on node R (r5_summary.md); not additive, cause not measured.
- Bases differ: this profile is the served D engine on node P (bs 36-38, VERIFY phase only, served context length not
  recorded); tool3 is an in-process decode step at B32 with a synthetic L = 128k context: the 1_measure parity run and B x L grid on node P, the Forge A/B and LOO runs on nodes
  Q / R / O.
- Indexer share depends on context length L; router top-k does not. tool3 profile on node P, B32 (P04
  `1_measure/results/t3_grid_families.md`): indexer 0.44 / 0.69 / 1.15 ms at L 32k / 128k / 300k (1.4 / 2.1 / 3.4% of
  32.43 / 32.86 / 33.47 ms busy); B40: 0.50 / 0.82 / 1.40 ms. Router top-k 0.30-0.34 ms over the whole B x L grid (0.30 at
  B16 for every L, 0.34 at B8 L300k). This window's indexer 1.159 ms at bs 36-38 (node P, served) lies between the node-P tool3
  B40 L128k and L300k values; the serving L itself was not measured.
- The r3-head indexer LOO (0.174 ms, node O, 3 reps) is below the r2-head single run (0.222 ms, node R) and below its r3
  expectation (0.335 ms). The two LOO values differ in heads, node, cluster and A baseline (B32 A 33.664 vs 33.373 ms), so
  the difference is not attributable to the heads.

Later comparison point on a different image (`lmsysorg/sglang:v0.5.23-rocm10-mi35x`, the AKLR-supported image): c320
AgentX 2P1D, single runs on node S, 2026-12-05; D step median (ms) by running requests per rank, from D server.log
(P05 `12_forge_overlay_e2e_0523/README.md`):

| arm | bin 1-20 | bin 21-40 | TPOT p50 ms | tok/s/GPU |
|---|---|---|---|---|
| native image kernels | 22.86 | 34.06 | 9.94 | 189,254 |
| AKLR on (main + 5 DSv4 PRs) | 20.80 | 30.30 | 8.71 | 193,783 |
| AKLR main only | 21.50 | 31.38 | 9.10 | 191,489 |
| Forge r3 overlay, 5 ops, no AKLR | 21.41 | 28.17 | 8.05 | 198,910 |

On that image every AKLR arm ran aiter's preshuffled MXFP8 GEMM, because AKLR main sets it by default when it loads (P05
part 12 caveat 2). In the "AKLR on" arm our GEMM PR route (`mxfp8_linear`) served 0 points (P05 part 12
`all.r6.off-on.md`); the "AKLR main only" arm carries no PR route. The native and overlay arms ran
the image's default (non-preshuffled) GEMM path, which the overlay replaces with its Forge GEMM head. The native bin 21-40
there (34.06 ms, node S) and the 1.0 nightly native bins (34.63 ms v200mp on node P, 34.93 ms 12-04 e2e on node R) are on different
images, nodes and runs; they are context, not a same-image comparison with this profile. All three are D step medians
derived from D server.log lines, not kernel timers, so none of them is the same metric as this profile's 33.46 kernel
ms/step; the 34.93 value is documented as an estimate (running x accept / gen_tput) whose arm pair also differs in
running-request mix (P04 `6_e2e_c320/README.md`).

## Environment

Variables used in this handoff (defined once here; the original values are internal and not reproduced):
- `${OWNER_TAG}`: your own name tag (default `yihou` in the scripts). Prefix of every container (`${OWNER_TAG}-dsv41-*`,
  `${OWNER_TAG}-muse-*`), docker labels, and the scratch-dir guards (`node/env.sh`, `s3_pd_lib8.sh`, `selftest.py`).
- `${NFS_ROOT}`: your own dir on the cluster shared NFS. `${NODE_SCRATCH}`: your own dir on the node's local disk
  (must contain `${OWNER_TAG}`; docker runtime dirs must not be on NFS there). `${NFS_ROOT_B}` / `${LOCAL_ROOT_B}`: the
  same on a second cluster (only in the reference copy `pd_chain_v200c2/s3_pd_lib8.sh`). `${SHARED_MODELS}`: the
  cluster's shared model store.
- `${HOME_REPO}`: an infera checkout; `${OWNER_DIR}`: the owner workspace dir inside it that holds
  `dsv41_decode_kf_20261202/` (find it with `git show --stat 626535bab | grep packup_20261204`).
- `${FORK_URL}`: git URL of the team-calibrated rocm-systems fork (`<fork owner>/rocm-systems`; ask the profiler owner).
- `${LOGIN_HOST}`: the cluster login node; `${REMOTE}`: a command that runs one string on it (ssh wrapper). Nodes are
  labelled node A (this run; node P in the 12-06 section above), node B (the 2026-11-13 Muse run the kit was written for), node C, node D; scheduler job ids
  are `<job>`. The model dir name `dsv41_ref_repro` and the NFS dir `ref_repro` replace a teammate-named dir.

Run facts: node A of the primary platform cluster, 8x MI355X (gfx950), one held burst job, 2026-12-02 13:10Z-19:15Z. Image
`lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201` @ `sha256:324984b577c05cd944c0c5db085aa0893d54b6f12d24b1a86c9086647930971d`
(SGLang 5d521f0d2a, aiter 581579ab, torch 2.11.0+rocm10.0.0, ROCm 10.0.0 TheRock wheels, python 3.12.3).
Fork ae7c95f4, BUILD_OK sha256 `f336752c...2ffa` (librocprofiler-sdk.so) and `1126d5c7...2e5e` (json-tool). Stack: 2P1D on one
node, P TP2 DPA2 EP2 x2 on GPUs 0-3, D TP4 attn-DP4 EP4 on GPUs 4-7, DSPARK block 5, simulated accept 3.51, AgentX c320.
Details, BUILD_OK and build.log: `items/env/`. Nothing was re-probed for this handoff (node released 2026-12-02 19:15Z).

## Watch out

1. SGLang 1.0 execs D scheduler ranks without the container's `docker -e` env (no PYTHONPATH / CALIB_* /
   ROCP_TOOL_LIBRARIES in `/proc/<rank>/environ`), so a PYTHONPATH `sitecustomize` hook never loads; first attempt v200cp
   wasted ~35 min x 8 GPUs. Fix: `hook_pth/zz_calib_boot.pth` mounted into site-packages -> `calib_boot.py` sets the env
   from `hook_pth/calib_env.json` before torch import -> `calib_site.py`; gated by `/tmp/calib/ENABLE`, which the driver
   creates only in the D container's `/tmp` (chmod 777 trigger dir; it was root-owned in v200cp). Gate before load:
   every D rank has `calib-<pid>.log`.
2. ROCm 10 TheRock wheels refuse a foreign ROCPROFILER_REGISTER_LIBRARY (glog FATAL registration.cpp:233): bind-mount
   the fork `librocprofiler-sdk.so.1.5.0` read-only over the wheel SDK in `_rocm_sdk_core/lib` and `_rocm_sdk_devel/lib`,
   leave ROCPROFILER_REGISTER_LIBRARY unset.
3. `config/calibprof-dsv41-d-c320.json` still lists ROCPROFILER_REGISTER_LIBRARY and PYTHONPATH; what v200c2 actually
   used is the `.pth` path with `hook_pth/calib_env.json`. The config is the rank-count/CALIB_STEPS reference
   (TP 4 x DP 1 = 4 scheduler ranks with attn-DP 4).
4. GAP (lost script, replaced): the script that wrote `calib_families.md` and `calib_top_kernels.md` on 2026-12-02 was not
   saved (not in the kit, commit 626535bab or this handoff). `family_remap/kernel_table.py` cannot produce them: it reads
   kineto `traceEvents`, while the traces are rocprofiler-sdk json-tool documents, and it has no VERIFY/DRAFT split.
   `family_remap/calib_families_regen.py` was written on 2026-12-04: it reads `table.json`, maps kernel names with
   `kernel_table.py` DEFAULT_RULES (first match wins) and averages over ranks. Run on the saved `items/result/table.json`
   it reproduces both saved files byte-for-byte (`diff` empty), except line 1 of `calib_families.md`, a stray debug line
   (a python list for one MoE kernel) that was removed from the saved file on 2026-12-04. That the 12-02 script used the
   same rules is inferred from this equality, not recorded. The family shares sum kernel rows (33.46 ms/step), not
   `verify_kernel_ms_per_step` (33.64-33.67 ms); the cause of the ~0.2 ms gap was not examined.
5. GAP (not recorded): the exact step-2 command line was not logged; `<JOB> v200c2 320 20 3` is consistent with driver.log
   (THR 20, scored minute >= 3) and with the script defaults - inferred, not recorded. The 12-02 `calib_table.py` /
   `calib_summary.py` command lines were not recorded either; `items/command` step 6 is the scripts' documented CLI, and
   `summary.json` names `calibprof-dsv41-d-c320.json` as its config.
6. `items/result/selftest.log` (12-02) shows an AssertionError at selftest.py:36 (`assert "yihou" in out.parts`) when run
   from container path `/k/analysis`: the guard requires a scratch dir with the owner tag in its path, and `/k/...` has
   none. The guard is now `OWNER_TAG`-configurable; re-run on 2026-12-04 on a CPU host with an owner-tagged scratch dir:
   `selftest OK` (`items/result/selftest_rerun_20261204.log`). The summary gates do not depend on it.
7. The profiler is loaded: do not use this run for a throughput or TPOT score (overhead not measured). Compare kernels
   with in-process tools at equal graph buckets (calib bs 36-38 -> bucket 40, not 32).
8. `table.log` lists 6 skipped steps files (non-forward processes: no closed window) - expected; only the 4 scheduler
   ranks count.
9. `items/result/summary.json`: `status`, `status_note`, `node_id`, `kind`, `title`, `date_utc`, `fields_note` were added
   on 2026-12-04 for parity with the other handoffs; every other key is `calib_summary.py` output, unchanged.
10. Original source packaging (2026-12-04): host names, job ids, the fork owner, a teammate's name and owner paths were replaced
   by the variables and labels of "Environment" in every text file, including the logs `driver.log`, `RUNPLAN.md`,
   `STUDY.md`, `stage/SHA256` and `pd_chain_v200c2/` (path substitution only). Kept literally: the in-container mount
   points `/yihou/{runtime,local,run}` (fixed names inside the containers, in scripts, configs, `BUILD_OK`, `build.log`,
   `validate-*.json`, `cmd_d0.txt`), the container names inside `driver.log`, the 12-02 traceback in `selftest.log`, the
   Muse harness env names `YIHOU_MUSE_*` in `node/step2_profile.sh`, and the `OWNER_TAG` default. The node scripts need
   `NFS_ROOT` / `NODE_SCRATCH` exported (`node/env.sh` refuses to start without them); they were edited only for that.
   The raw traces on NFS (referenced, not copied) were not rewritten and may carry original paths.
11. GAP: host amdgpu driver, GPU firmware, RDMA NIC driver/firmware and host CPU/RAM were not captured.

The driver-log excerpt preserves the December 2 start trigger, four
measured window closures, drain and finalization counts, with launch and
site details omitted. Auxiliary table-generation logs stay in the source
archive. The published CPU checks use the retained tables and event records.
