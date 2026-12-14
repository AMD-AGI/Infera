# Kernel profile: TP8 / EP1 / DP-attention / C=256 decode with three candidate kernel PRs (#51, #50, #54) — backend gate, ceiling, deltas

**Tags** `scope:di` `goal:max-tput` `kind:handoff` `stage:d` `bottleneck:kernel` `method:profiling` `model:glm-5-2` `engine:sglang` `hardware:mi355x`

**Source** Infera Knowledge handoff `profile-pr51-50-54-c256` from the original `kernel_profiling` task package (draft, historical).

## Purpose

An example `kernel_profile`: one day (2026-09-15) of decode-only profiling of GLM-5.2-MXFP4 with the
in-process (scheduler-free) decode bench, used to judge three candidate kernel PRs on the team's
GLM-5.2 SGLang fork at one operating point (TP8, EP1, DP-attention dp8, C=256, ISL 70000, OSL 10000,
simulated acceptance 3.61, EAGLE 5 steps / 6 draft tokens / topk 1, fp8 KV, CUDA graphs ON).

| PR (team SGLang fork) | what it changes | verdict here | number |
|---|---|---|---|
| #51 | NextN (MTP draft) fused MoE -> per-channel FP8 (`SGLANG_GLM_NEXTN_MOE_PTPC=1`) | works | -0.96 % TPOT, 95 % CI [0.49 %, 1.43 %], n=3 per arm, ABBA |
| #50 | gfx950 Triton sparse-MLA backend (`--dsa-decode-backend triton`) | cannot reach the work | ceiling 0.31 % of device-kernel time; measured 0.39-0.46 % = noise |
| #54 | AITER ASM MLA decode (`--dsa-decode-backend aiter`) | cannot start | aborts on all 8 ranks at 172 s during decode CUDA-graph capture |

What a new-model engineer takes from it (transferability [agnostic] for the method, [arch:DSA/MLA+DPA]
for the shape facts):

1. **Prove which backend actually ran** before reading any number. A flag accepted is not a kernel
   executed. Here one shape (64 q heads per rank under DP attention) produced three failure modes:
   silent fallback, logged fallback, hard abort. The published "FlyDSL" baseline had in fact run
   TileLang all along (0 engagements, 16 declines).
2. **Compute the reachable ceiling from a profile** before interpreting a small end-to-end delta: an
   effect larger than the share of device time the change can touch is not an effect.
3. **Interleave arms (ABBA) and use repeats** when the effect is the size of within-run drift.
4. A profiled run is not a performance measurement; a graph-ON torch trace cannot see the
   draft-decode graph.

## How to run

Tool: the in-process decode bench (see handoff:tool-inprocess-step-bench), `bench/profile_decode.py`
plus its opt-in profiling module (torch.profiler window + SGLang `DeviceTimer` per runner). Command
template: `items/command`. Backend gate script: `items/code/assert_decode_backend.sh`.

Procedure as executed (re-order freely for a new model; the ordering below is what made the numbers
trustworthy):

| step | what | why / decision |
|---|---|---|
| 0 | Cheap analysis first: read each PR's dispatch gate (here `dsa_backend.py` `forward_decode` / `forward_extend`, `_triton_sparse_mla_prefill_ok`, the FlyDSL shape gate, AITER `get_heuristic_kernel_mla` table) and compute the per-rank shapes your topology produces (`attn_tp_size = tp // attn_dp // attn_cp`; heads per rank; tokens per verify = local_bs x draft tokens). | The 64-head / T=192 shape decided all three PRs. The pre-run code read predicted #50's extend-gate decline; the pre-run #54 feasibility read concluded it "should start" with AITER PR #20, and the kernel-table diagnosis below came only after the abort. A gate read catches what it reads: read the kernel-table lookup too, not only the Python dispatch. |
| 1 | Node control: rerun the published baseline image on the new node (`p0`). Gate on harness-identity outputs: `realized_accept_length == 3.6134393063583814`, `verify_iterations == 2768`, peak memory byte-identical. | Separates node effect (+0.30 %, single run, below resolution) from PR effects. Judge later deltas against this point. |
| 2 | One point per PR arm, bench only (no profiler), same flags except the variable. Pass **both** `--dsa-decode-backend` and `--dsa-prefill-backend`. The harness supplied defaults not on the command line (resolved `server_cli` of p0: `--dsa-decode-backend flydsl --dsa-prefill-backend flydsl --dsa-topk-backend aiter --cuda-graph-bs-decode 32 --cuda-graph-max-bs-decode 32 --random-seed 1234`); only p3/p4 (triton) and b1 (aiter) passed the backend flags explicitly. Diff the resolved server args between arms, not the command lines. | One flag alone sends prefill to a CUDA backend branch on ROCm. |
| 3 | Run the backend gate on every point's runtime log (`assert_decode_backend.sh <run-dir> <backend>`). Exit states: 0 PROVEN, 3 PROVEN OTHER, 4 NOT REQUESTED, 5 NO EVIDENCE, 2 usage. | "No evidence" is a different answer from "proven other"; do not profile a point that is not PROVEN for the backend you want to measure. For a backend without a log line (here `aiter`), gate on the kernel histogram count instead (see Result, "round-2 gate"). |
| 4 | Profile one point per backend with graph ON: `--max-steps 0 --profile --profile-start-step 1384 --profile-num-steps 10 --profile-ranks 0` (mid-run, half of 2768 iterations). Redirect output, do not `tee`. | Ranking from `top_by_self_device_time_device_kernels_only` (device kernels only). |
| 5 | Ceiling: attribute the touched kernel's calls to phases (graph-OFF trace, because graph ON hides draft decode) and divide the reachable phase time by device-kernel total. | If measured delta > ceiling, report noise. |
| 6 | For the contrast that survives (here #51), ABBA repeats n=3 per arm with a fixed 120 s gap; Welch CI; take the wider interval. Capture `rocm-smi --showpids --showmeminfo vram` before/after each run. | Within-run drift (+0.47 to +0.66 % first vs last quartile) is as large as the effect. |
| 7 | Prove activation on both arms from log lines (present in arm B, zero in arm A). | Makes the delta a measurement of the PR, not of an unknown. |

Decision rules used: keep a PR only if (a) its kernel is proven to run, (b) the delta exceeds its
ceiling-consistent bound and the noise floor, (c) the CI excludes zero over interleaved repeats.

## Result

Summary (all evidence class experiment unless marked; single node, 2026-09-15): PR #51 -0.96 % TPOT
(25.7468 -> 25.5004 ms, n=3 per arm ABBA, CI [0.49 %, 1.43 %], kept); PR #50 measured -0.39 % on one run
but its reachable ceiling is 0.31 % of device-kernel time (rejected as noise); PR #54 aborted at graph
capture (void). Profile of record (p5, graph ON, rank 0): device-kernel total 883.282 ms over 10
iterations; TileLang sparse MLA 25.18 %, TP all-reduce 16.64 %, MXFP4 MoE stages 15.20 %; target verify
91.16 % of decode time. Profiled TPOTs are excluded from comparisons. Every number below is GLM-5.2-MXFP4
at this one operating point and image; none transfers to another model or topology. What transfers is
the procedure (gate, ceiling, ABBA) and the shape arithmetic.

### Every point (TPOT = `effective_token_latency_ms_per_user`, ms; single runs unless stated)

All eleven completed points returned `realized_accept_length = 3.6134393063583814` and
`verify_iterations = 2768` (bit-identical), `target_graph_iterations = 2768` (graphs active).

| point | image | decode / prefill backend requested | PTPC | TPOT (ms) | backend proven to run | evidence |
|---|---|---|---|---|---|---|
| p0 node control | old pin | flydsl / flydsl | n/a | 25.7508 | TileLang (FlyDSL declined, logged) | experiment |
| p1 | round 1 (#51+#50) | flydsl / flydsl | 0 | 25.6862 | TileLang | experiment |
| r2 | round 1 | flydsl / flydsl | 0 | 25.7953 | TileLang | experiment |
| r3 | round 1 | flydsl / flydsl | 0 | 25.7590 | TileLang | experiment |
| p2 | round 1 | flydsl / flydsl | 1 | 25.5179 | TileLang; PTPC proven active | experiment |
| r1 | round 1 | flydsl / flydsl | 1 | 25.4602 | TileLang; PTPC active | experiment |
| r4 | round 1 | flydsl / flydsl | 1 | 25.5232 | TileLang; PTPC active | experiment |
| p3 | round 1 | triton / triton | 1 | 25.4002 | triton on draft decode only; TileLang on target verify (decline logged) | experiment |
| p4 (profiled) | round 1 | triton / triton | 1 | (25.3975, not a performance measurement) | same as p3 | experiment |
| b0 | round 2 (#51+#54, aiter PR #20) | flydsl / flydsl | 1 | 25.5417 | TileLang; image sound | experiment |
| b1 | round 2 | aiter / aiter | 1 | aborted | nothing; died at graph capture | experiment |
| p5 (profiled) | round 1 | flydsl / flydsl | 1 | (25.4977, not a performance measurement) | TileLang; PTPC active; this is the profile below | experiment |

Node control: p0 25.7508 ms vs the published point on another node 25.6740 ms = +0.30 % (one run each;
treat effects below about +/-0.3 % as unresolved without repeats).

### #51 contrast (ABBA order p2, p1, p1, p2 across the series; n=3 per arm)

| arm | runs | mean (ms) | sd | range |
|---|---|---|---|---|
| PTPC=0 | p1, r2, r3 | 25.7468 | 0.0556 | 25.6862 - 25.7953 |
| PTPC=1 | p2, r1, r4 | 25.5004 | 0.0349 | 25.4602 - 25.5232 |

Delta 0.2464 ms = 0.957 %; 95 % CI [0.49 %, 1.43 %] (Welch, df about 3.4); with t(4) [0.55 %, 1.37 %].
Arms do not overlap. Activation proof: PTPC=1 logs carry, once per rank (8),
`SGLANG_GLM_NEXTN_MOE_PTPC=1: MTP fused MoE (model.decoder.mlp.experts) runs as PTPC-FP8` and
`QuarkW8A8FP8MoE runner=aiter (use_aiter=True per_channel=True ...)`, plus one
`casting draft expert weights under model.layers.78.mlp to fp8_e4m3 per-channel`; PTPC=0 logs contain
0 `QuarkW8A8FP8MoE` lines (predicted from the checkpoint: empty `layer_quant_config`, MXFP4 global
scheme). The PR's own "+9.3 % ITV" claim is a different metric and probably a different configuration;
not bridged.

### #50 ceiling (the methodological result)

`main_kernel` (TileLang sparse MLA) calls by phase, from the EP8 graph-OFF baseline profile
(handoff:profile-ep8-c256-decode):

| phase | calls / iteration | device time (10 iters) | share of `main_kernel` |
|---|---|---|---|
| `step[TARGET_VERIFY bs=32]` | 156 (78 layers x 2) | 212.209 ms | 97.49 % |
| `step[DECODE bs=32]` (draft steps) | 8 | 2.745 ms | 1.26 % |
| `step[DRAFT_EXTEND_V2 bs=32]` | 2 | 2.720 ms | 1.25 % |

`main_kernel` fires twice per DSA layer: `sparse_mla_fwd_decode_partial_fp8` (~263 us) +
`sparse_mla_fwd_decode_combine` (~12 us); TileLang names every entry point `main_kernel` (78 perfectly
adjacent pairs per target verify). Triton's extend branch is gated by `_triton_sparse_mla_prefill_ok`
(`n_heads in (8,16)` and `512 <= n_tokens`); target verify is 64 heads, T=192, so triton reaches only
the draft decode steps. Ceiling = 2.745 ms / 880.316 ms = **0.31 %** of device-kernel time; measured
0.39 % vs arm mean (0.46 % vs the adjacent run) exceeds it -> noise. The ceiling mixes an EP8
numerator with an EP1 denominator: good to one significant digit.

Three instruments agree: the gate code read; the p4 kernel histogram (`main_kernel` 1580 calls with
triton selected, identical to TileLang baseline; graph ON shows 156 verify + 2 draft-extend per iter
x 10); the p4-vs-p5 A/B below. The log of p3 shows the decline directly:
`DSA sparse-MLA prefill using tilelang (tokens=192 reason=triton_shape_gate heads=64 ...)` (and
tokens=32), 16 lines = 2 shapes x 8 ranks, plus 8 lines `DSA sparse-MLA decode using triton (seq=32 heads=64)`.

### #54 abort

All 8 ranks, byte-identical, then SIGABRT:
`[AITER] .../asm_mla.cu:193 get_heuristic_kernel_mla: cannot get heuristic kernel! q_type:bf16 kv_type:fp8 gqa:64 ps:0 prefill:0 causal:1 qseqlen:1 lse:0 cprr:0`.
`get_heuristic_kernel_mla` needs exact equality on nine fields in a 68-row gfx950 table (code read):

| qType / kvType | Gqa present at prefill=0 |
|---|---|
| bf16 / fp8 | {16} only |
| fp8 / fp8 | {1, 8, 16, 32, 128} — no 64 |
| bf16 / bf16 | {8, 16, 32, 64, 128} |

Two independent gaps: (1) q reaches the AITER branch as bf16 (no `_sparse_q_all` cast on that
branch; affects every head count); (2) no fp8-KV kernel at Gqa=64 on gfx950. "AITER does not support
DP attention" would be the wrong diagnosis (without DPA, 8 heads with fp8 q exists in the table; table
read, not run). The flydsl control on the same round-2 image (b0) ran clean, so the image is sound.

Round-2 gate design (for a backend with no kernel-choice log line): AITER has no fallback branch, so
the `main_kernel` count is binary. Graph ON: 0 = both extend phases moved (pass), 1580 = nothing moved,
anything else = code read wrong. Graph OFF (baseline 1660 = 156 + 8 + 2 per iter x 10): 0 pass, 1660
fail, 80 or 1580 "impossible by inspection, investigate". Never executed because b1 aborted.

### The profile: p5, EP1, graph ON, rank 0, iterations 1384-1394, device-kernel total 883.282 ms

| # | kernel | calls | ms | % | us/call | category |
|---:|---|---:|---:|---:|---:|---|
| 1 | `main_kernel` (TileLang sparse MLA, partial + combine) | 1580 | 222.432 | 25.18 | 140.8 | attention |
| 2 | `aiter::cross_device_reduce_2stage<bf16,8>` | 1600 | 146.945 | 16.64 | 91.8 | communication (TP all-reduce) |
| 3 | `mfma_moe1_silu_mul_afp4_wfp4_fp4_t64x128x256_pm1_fp4q_sort_async_xcd4_v2out_v33` | 750 | 72.208 | 8.17 | 96.3 | MoE stage 1 (MXFP4) |
| 4 | `gemm2_a4w4_port_hmax8192_imax256_bm64_nt_reduce_tk9_persist_cu256_...` | 750 | 62.057 | 7.03 | 82.7 | MoE stage 2 (MXFP4) |
| 5 | `_gluon_deepgemm_fp8_paged_mqa_logits_preshuffle` | 220 | 57.867 | 6.55 | 263.0 | DSA indexer logits |
| 6 | `hgemm_bf16_128x192x64x3_SPK4_W2x4x1_...` | 790 | 52.440 | 5.94 | 66.4 | dense GEMM bf16 |
| 7 | `_fused_fp8_bmm_rope_cat_and_cache_mla_kernel_BLOCK_SIZE_M_64_...` | 780 | 37.721 | 4.27 | 48.4 | MLA absorb / RoPE / KV write |
| 8 | `moe_reduction_kernel_0` | 750 | 20.847 | 2.36 | 27.8 | MoE |
| 9 | `aiter::allgather_vec<bf16,8>` | 20 | 20.546 | 2.33 | 1027.3 | communication |
| 10 | `hgemm_bf16_128x128x64x5_SPK1_W2x4x1_...` | 790 | 20.502 | 2.32 | 26.0 | dense GEMM bf16 |

Phase split (DeviceTimer, CUDA events bracketing each replay; whole 2768-iteration loop, 248.887 s):
`target_verify` 226.876 s = 91.16 %, `eagle_draft` 12.311 s = 4.95 %, `eagle_draft_extend` 9.699 s = 3.90 %.
Communication share in the top 10: 16.64 + 2.33 = 18.97 % of device-kernel time.
Shapes: per rank local batch 32 (256 / dp8), 64 q heads, verify T = 192 (32 x 6), KV fp8 576-wide
(q shape `(32, 64, 576)` in the FlyDSL decline). `record_shapes` was on, but TileLang/Triton launches
bypass the dispatcher and graph-ON carries no shapes; per-op shapes need a graph-OFF run or the shape
recorder (handoff:profile-decode-side-prefill-shapes).

### Deltas vs the EP8 profile at the same point (handoff:profile-ep8-c256-decode)

| item | EP8 | EP1 (p5) |
|---|---|---|
| `ncclDevKernel_Generic_1` | 791 calls, 113.743 ms, 12.8 % | absent (`--moe-a2a-backend none`, no expert all-to-all) |
| `cross_device_reduce_2stage` | 810 calls, 8.50 % | 1600 calls, 16.64 % |
| MoE stage 1 kernel | `mfma_moe1_silu_mul_afp4_wfp4_bf16_t64x128x256_pm1_async_v33` | `..._fp4_..._fp4q_sort_async_xcd4` variant; `gemm2_a4w4_port_..._persist_cu256` appears |
| `target_verify` share | 90.08 % | 91.16 % |

### Backend A/B under the profiler: p4 (triton) vs p5 (flydsl -> TileLang)

| | p4 triton | p5 flydsl | delta |
|---|---|---|---|
| device-kernel total | 880.316 ms | 883.282 ms | +0.34 % |
| `main_kernel` | 222.154 ms, 1580 calls | 222.432 ms, 1580 calls | +0.13 %, counts identical |
| all top-10 kernels | present | present | call counts identical row for row; max abs delta 2.24 % (hgemm 128x128: 20.972 -> 20.502 ms) |

Full tables: `items/result/runs.csv`, `items/result/profile_p5_top10.csv`.

## Environment

- Hardware: one node with 8 x AMD Instinct MI355X (gfx950), NPS1 / SPX, 288 GB HBM each, 1400 W cap.
  Host ROCm 7.0.1, container ROCm 7.2.0 (p0 controls for the mismatch). Shared node (other tenants'
  containers present).
- Software: `${IMAGE}` = upstream SGLang v0.5.18 ROCm 7.2.0 MI35x base + the team's GLM-5.2 SGLang fork
  (base commit `56fae0a51`, branch `dev_glm52_0907`) + PR heads #51 `d9af16ba97`, #50 `58caad9b69`
  (round 1), #51 + #54 `1557d11a07` (round 2) + AITER fork `2c71811b32` (+ AITER PR #20 `7b02134f0a`
  in round 2). Bench harness: the in-process decode bench (`profile_decode.py` + profiling module).
- Model: GLM-5.2-MXFP4 (`glm_moe_dsa`, 78 layers, 64 attention heads, 1 NextN layer, `index_topk`
  2048, quark MXFP4 with empty `layer_quant_config`).
- Details: `items/env/environment.md`.

## Watch out

- **Silent fallback.** Only the triton branch logs a kernel choice; a tilelang/flydsl selection logs
  nothing. Absence of a line is not evidence. FlyDSL declines prove only that FlyDSL did not run.
- **Pass both DSA backend flags.** The ROCm default branch fires only when neither is set. Check
  `Set DSA backends for fp8_e4m3 KV Cache: prefill=..., decode=...` — it proves resolution, not execution.
- **Profiled TPOTs are not comparable** (p4 was the lowest number in the table). Keep
  `is_performance_measurement: false` in profile metadata.
- **Graph-ON traces miss the draft-decode graph** (1580 vs 1660 `main_kernel`): take draft phase time
  from DeviceTimer or a graph-OFF run. No graph-OFF profile was taken in this round; all draft-phase
  statements rest on the EP8 graph-OFF trace plus a code read.
- **Rank by `top_by_self_device_time_device_kernels_only`**; the plain self-time table includes
  annotation spans (`step[TARGET_VERIFY bs=32]` 836.133 ms = 94.66 %).
- **Provenance field `pinned_sglang` is a hardcoded constant** in the harness (wrong for every
  new-image run); record the real sglang/aiter heads and image id per run.
- **Tenancy**: a container outside the scheduler took the GPUs mid-series; the first p5 died with
  `KV capacity insufficient: need 2562048 tokens, available 686464`. It was re-run at the identical
  `--mem-fraction-static` (lowering it would change the configuration). Capture
  `rocm-smi --showpids --showmeminfo vram` per run.
- **Harness clobber guard**: do not `mkdir -p` the result directory before launch (killed r1/r2 of the
  first ABBA attempt). `pgrep -f` matches its own command line. A `docker exec` killed by an outer
  timeout leaves the in-container process running.
- **`--max-running-requests C` is mandatory** (default 48 -> 6 slots at dp8). Graph capture at this
  batch takes about 30 min — watch progress.
- `git apply --3way` prints `error: ... does not exist in index` for new files and still exits 0.
- Single node, single day; only #51 has repeats. Simulated acceptance: accept length is a harness
  identity gate, not a correctness statement.

## Open directions

- **Not measured**: a graph-OFF profile of the EP1 stack (draft phase directly); per-rank traces
  (only rank 0); ITV for #51; any AITER MLA performance; the 64-head shape at a head-sharded topology.
- **Flip conditions on a new model**: with attention TP instead of DPA (8 or 16 heads per rank) and
  verify tokens >= 512, #50's triton gate and the FlyDSL gate could engage and the ceiling becomes the
  97.49 % target-verify slice; with fp8 q and a Gqa row present in the AITER table, #54 could start. Re-do
  step 0 (gate read + per-rank shapes) before any GPU run.
- **Structural alternatives**: the attention kernel at 64 heads x T=192 (25 % of device time) is the
  largest target (see handoff:kf-campaign-sparse-mla); at EP1 the TP all-reduce (16.64 %) is second —
  fusion/overlap or a different EP/DPA layout (handoff:sweep-tp8-ep8-vs-ep1). Draft-path work (#51 kind)
  is bounded by the draft phases, 8.85 % of the DeviceTimer decode window (`eagle_draft` 4.95 % +
  `eagle_draft_extend` 3.90 %; wall share of graph replays, not a device-kernel share).
- **Cheap analysis before a GPU run**: read the PR's dispatch gate with LSP/serena (`forward_decode`,
  `forward_extend`, shape-gate predicates such as `_triton_sparse_mla_prefill_ok`, the q cast
  `_sparse_q_all`, and the C++ kernel-table lookup `get_heuristic_kernel_mla` in `csrc/py_itfs_cu/asm_mla.cu`);
  grep the table itself for your (qType, kvType, Gqa) row: `hsa/gfx950/mla/mla_asm.csv` in AITER.
  Upstream searches: `gh search code --repo ROCm/aiter "get_heuristic_kernel_mla"`,
  `gh search prs --repo ROCm/aiter "mla gqa 64"`, `gh search issues --repo sgl-project/sglang "sparse mla triton gfx950"`.
  Then compute the ceiling from an existing profile. If the gate cannot pass at your shape or the
  ceiling is below the noise floor (about 0.2-0.3 % here), the experiment is unnecessary.
- **Unexplained (not measured)**: the 4.9 % gap between kernel sum and DeviceTimer window seen in the
  EP8 sibling; `allgather_vec` 20 calls under graph ON (here and in the EP8 sibling) vs 890 graph OFF
  in the EP8 sibling. The measurements to take: a graph-OFF EP1 trace at the same window and a `rocprofv3 --kernel-trace`
  cross-check under graph replay (never run in this work; launch it with `DEBUG_CLR_GRAPH_PACKET_CAPTURE=0`,
  collection-only: kernel tracing SIGSEGVs HIP graph replays on ROCm 7.2.0 with packet capture on,
  ROCm/rocm-systems#14586, issue read).

## Related

- handoff:profile-ep8-c256-decode — the EP8 baseline profile, graph-OFF phase attribution used for the ceiling.
- handoff:tool-inprocess-step-bench — the bench and profiling module used here.
- handoff:profile-decode-side-prefill-shapes — shape capture when graph-ON hides shapes.
- handoff:sweep-tp8-ep8-vs-ep1 — EP8 vs EP1 sweep at this point.
- handoff:kernel-profiling-overview — the profiling method overview.
- handoff:kf-campaign-sparse-mla — KF work on the dominant attention kernel.
- pdx:decode-step-anatomy, pdx:kernels, pdx:measurement-discipline, pdx:image-provenance, pdx:node-preflight.

## Sources

- Pack-up "TP8 EP1 C256 PR51-50-54 bench and profiling" (2026-09-15): README, notes, REPRODUCE,
  environment, consolidated report §1-§7, evidence/key log lines, plan/backend gate script + self-test,
  plan/ABBA driver, plan/round-2 gate design, results/p0 node control, per-point profile metadata
  (p4, p5 rank 0) and DeviceTimer JSON.
- Pack-up "TP8 EP8 DPA C256 decode profiling" (2026-09-15) for the EP8 comparison and graph-OFF attribution.
- Research atoms T4-profiling-instances-{ep1-profile, ceiling-bound, backend-ran-gate, abba-drift,
  graph-on-misses-draft, profiled-not-perf, provenance-tenancy, generic-name-aggregate}.
