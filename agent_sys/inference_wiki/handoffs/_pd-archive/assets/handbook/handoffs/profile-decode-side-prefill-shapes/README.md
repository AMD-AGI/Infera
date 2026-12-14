# Decode-side "prefill" shapes: operator shapes and hot-op ranking of TARGET_VERIFY / DRAFT_EXTEND_V2 on the PD decode leg (GLM-5.2)

## Purpose

A worked kernel profile of the **extend-shaped forwards that an MTP/EAGLE decode leg runs** — target verify
(`TARGET_VERIFY`, draft_tokens per request) and the draft model's extend (`DRAFT_EXTEND_V2`) — captured in the
deployment's exact parallel layout, with **every hot kernel tied to its operator and tensor shapes**. On GLM-5.2 the
live decode leg resolved `speculative_attention_mode=prefill`, so these forwards go through the **prefill** attention
backend: kernels tuned for 1-token decode never see them. "Decode-side prefill" is our name for that.

Five pieces, all reusable for a new model:

1. **Shape recorder** (`items/code/shape_capture.py`): one armed iteration of nn.Module hooks, attention-backend
   wrappers, a Triton `JITFunction.run` launch recorder and named-helper wrappers, tagged with runner + ForwardBatch mode.
2. **Hot-ops table**: graph-ON time ranking (deployment mode) joined with an eager twin's launching op + Input Dims
   and the recorder's Triton args on (phase, kernel name) (`kernel_shapes.py`, `join_hot_shapes.py`).
3. **Replay-gate patch**: the bench's "graph ON" ran eager after an sglang upgrade until the renamed gate was set;
   proven by the engine's own `graph_execution_counts`.
4. **Phase-2 handoff**: the profile was turned into a flashinfer-bench workset (13 definitions / 80 workloads) over a
   batch distribution, with a per-operator share table (see handoff:workset-glm52-decode).
5. **Findings**: structure facts (indexer on 21/78 layers, MoE sees G = 4T rows, draft MoE bf16 vs target MXFP4,
   only the indexer depends on context) and the ranking that fed the KF campaigns.

Transferability: **[arch:MTP + attention-DP + MoE + sparse attention]**. The procedure is model-agnostic; the
numbers are GLM-5.2-MXFP4 on MI355X, profiled single runs (rankings, not latencies).

Takeaway for a new model: before optimising "decode kernels", write down per rank the verify/extend rows
T = draft_tokens x B, the MoE rows G = dp_size x T, which attention backend those forwards use, and which shapes
depend on context; then rank in graph mode and take shapes from an eager twin at the same B and C — and prove the
graph actually replayed.

## How to run

The commands are in `items/command` (placeholder form, faithful to what ran). Procedure:

**0. Cheap analysis first (no GPU).**
- Read the live decode server's `server-info` JSON: TP/DP/EP, spec config (steps / draft tokens / topk), KV dtype,
  page size, attention backends, captured decode graph bs list, `max_total_num_tokens`. The bench must copy these.
- Code-read (LSP/serena go-to-definition) where verify and draft-extend dispatch their attention: on GLM-5.2,
  sglang `a9fb1c3238` `deepseek_v2.py:dispatch_attn_forward_method` sends TARGET_VERIFY and DRAFT_EXTEND_V2 to the
  prefill backend when the mode is `prefill`; PD `PREBUILT` runs no forward. If your model's mode is `decode`, the
  verify kernels are the decode backend's and the "prefill" part of this handoff does not apply.
- Code-read the DP graph-replay gate the bench must set (grep `can_run_decode_cuda_graph` / `can_run_dp_cuda_graph`)
  and the DP padding rule (`dp_attention.py:DpPaddingMode.get_default_mode_in_cuda_graph` -> MAX_LEN): every rank
  pads to the max rank batch, and bs snaps up to the captured graph list.
- From the live decode log at the target concurrency: per-rank running requests (GLM-5.2: mode 3, p50 4, p90 6,
  max 15) and context per request. Pick B = p50, ISL = request p50; plan a p90-batch and a 2x-context variant.

**1. Port the bench and add the recorder** (`items/code`): port fixes for the image's sglang (no-arg
`initialize_*_config()`, `get_model().is_startup_weight_load_overlap`), the replay-gate line, and the recorder armed
at `--shape-capture-step N` on `--shape-capture-ranks 0`. Run the bench's unit tests (60/60 passed here).

**2. Smoke** (graph off, 4 steps, shape step 2): check one iteration's forwards are as expected —
here draft DECODE x4 (bs 4 / 4 tokens) -> TARGET_VERIFY (bs 4 / 24 tokens) -> DRAFT_EXTEND_V2 (bs 4 / 24 tokens,
extend 6 each).

**3. Eager shape twin(s)** (`--disable-cuda-graph`, profiler window with `record_shapes`, recorder on one later
step). Separate runs were used for module shapes (p1), Triton args + params (p3) and helper functions (p5) because
the recorder grew during the work; one run with everything armed is enough on a new model.

**4. Graph-ON ranking run** at the same B and C (profiler window of 5 iterations mid-run; recorder off).
**Gate**: `graph_execution_counts` for target / draft / draft_extend == measured iterations (30/30/30 here), every
step `target_graph=True`; `exit_code` 0; no Traceback (`grep -a`).

**5. Join**: `kernel_shapes.py` on the eager trace (kernel -> phase from the innermost `step[...]` / `draft_extend` /
`draft` annotation -> innermost host `cpu_op` with Input Dims), then `join_hot_shapes.py ON OFF shapes.jsonl
--on-iters 5 --off-iters 2`. Phase shares that survive replay come from DeviceTimer.

**6. One-axis variants**: 2x context (here ISL 240,000) and p90 batch (B = 6/rank) to learn which shapes scale with
what. Summarise module shapes per mode with `summarize_shapes.py` (layer ranges show which layers run which op).

**7. Hand off**: state T/G/C, the per-operator table with calls/iteration, the communication share, what could not
be seen, and the batch support the numbers are valid at. Phase 2 (`items/command` step 6) measured the
distribution's support points with an eager window inside each graph-ON run and generated a workset.

**Decision rules.** Keep a point only if the gate passes. Use the ranking to order kernel work; do not quote it as
latency. Re-measure at the live batch before scoring kernels (shares moved by 1-7 points between bs 4 and the
weighted 8-14 distribution: indexer +7.3, comm +3.4, MoE -2.8, o_proj -2.3, sparse MLA +1.3).

## Result

GLM-5.2-MXFP4 decode leg, TP4 / attention-DP4 / EP1, B = 4 per rank (global 16), ISL 110,000. Notation:
T = 6B = 24 tokens per rank in verify / draft-extend, G = 4T = 96 MoE rows after the DP all-gather, C = 110,080.
Evidence class: experiment (profiled single runs, rank 0) unless marked.

### A. Runs (2026-10-08)

| run | B global | ISL | graph | purpose | outcome |
|---|---|---|---|---|---|
| `smoke1` | 16 | 110,000 | off | port check, first shapes | pass; iteration structure confirmed |
| `p1_bs16_isl110k_off` | 16 | 110,000 | off | op + Input Dims (profiler steps 8-9), module shapes (step 12) | pass; ran concurrently with p2 -> no timing used |
| `p2_bs16_isl240k_off` | 16 | 240,000 | off | context dependence | pass |
| `p1g_bs16_isl110k_on_NOGRAPH` | 16 | 110,000 | "on" | ranking (intended) | **void**: graphs captured, `graph_execution_counts` 0/0/0, exit 0 |
| **`p1g2_bs16_isl110k_on`** | 16 | 110,000 | on | **time ranking** | 30/30/30 replays; profiled iterations 15-19 |
| `p3_bs16_isl110k_off_triton` | 16 | 110,000 | off | Triton launch args + weight shapes | pass |
| `p4_bs24_isl110k_off_triton` | 24 | 110,000 | off | batch dependence (p90 batch) | pass |
| `p5_bs16_isl110k_off_fn` | 16 | 110,000 | off | indexer helper-function shapes | pass |

Replay-gate evidence (same flags; both profiler-on, n = 1, so wall numbers are only a contrast):

| run | graph_execution_counts | elapsed, 30 iterations | effective token latency / user |
|---|---|---|---|
| p1g (gate missing) | target 0 / draft 0 / draft_extend 0 | 4.51 s | 39.22 ms |
| p1g2 (gate set) | 30 / 30 / 30 | 2.37 s | 20.59 ms |

### B. TARGET_VERIFY hot ops — graph ON 33,080 us/iter (rank 0), shapes from the eager twin

Full top-25 with grids and launching ops: `items/result/hot_ops_target_verify_p1g2.csv`.

| # | operator (kernel) | % verify | calls/iter | shapes (activation x weight -> out), per rank |
|---|---|---|---|---|
| 1 | MoE gemm1, aiter `fused_moe_` MXFP4 a4w4 (`gemm1_a4w4_..._ne257_bm16`) | 20.6 | 75 | x bf16[96, 6144]; w13 fp4x2[257, 1024, 3072] + e8m0 u8[257, 1024, 192]; topk [96, 9] |
| 2 | all-gather / reduce-scatter (RCCL `ncclDevKernel_Generic_1`) | 13.4 | 158 | gather bf16[24, 6144] -> [96, 6144]; scatter back; lm-head gather [96, 38720] |
| 3 | sparse MLA `_sparse_mla_split_k_kernel` (triton) | 12.4 | 78 | q_nope fp8[24, 64, 512], q_rope fp8[24, 64, 64], KV fp8[pool, 1, 576], idx i32[24, 2048] -> bf16[24, 2, 64, 512]; grid [24, 4, 2], KV_SPLITS 2 |
| 4 | MoE gemm2 (aiter MXFP4) | 10.0 | 75 | inter [96x9, 512]; w2 fp4x2[257, 6144, 256] + u8[257, 6144, 16] -> bf16[96, 6144] |
| 5 | o_proj, hipBLASLt via `aiter::gemm_a16w16` | 8.4 (+1.6 GSU tail) | 78 | bf16[24, 16384] x [16384 -> 6144] |
| 6 | q_b_proj, triton `_gemm_a16_w16` | 4.1 | 78 | bf16[24, 2048] x [2048 -> 16384] |
| 7 | indexer logits `_gluon_deepgemm_fp8_paged_mqa_logits_preshuffle` | 3.3 | 21 | q fp8[24, 32, 128]; index-K u8[pages, 64, 1, 132]; weights f32[24, 32]; block table i32[24, 1720] -> f32[24, 110080] |
| 8 | MLA absorb bmm x2 (triton `_batched_gemm_a8w8_..._prequant`) | 3.2 | 156 | W_UK bf16[24, 64, 192] x fp8[64, 192, 512]; W_UV bf16[24, 64, 512] x fp8[64, 512, 256] |
| 9 | fused_qkv_a_proj_with_mqa (aiter hgemm) | 2.5 | 78 | bf16[24, 6144] x [6144 -> 2624] |
| 10 | add_rmsnorm (+quant) | 2.3 | 156 | bf16[24, 6144] |
| 11 | sparse MLA reduce | 1.7 | 78 | [24, 2, 64, 512] -> bf16[24, 64, 512]; grid [24, 64, 8] |
| 12 | MoE router gate | 1.5 | 75 | bf16[96, 6144] x [6144 -> 256] |
| 13 | MXFP4 MoE sort + quant | 1.2 | 75 | ids/w [96, 9] -> 4720 sorted slots |
| 14 | grouped topk (biased) + shared expert append | 1.1 (+1.0) | 75 | logits bf16[96, 256] -> [96, 8] -> [96, 9] |
| 15 | fused qk-rope + cat + KV write | 1.1 | 78 | -> q fp8[24, 64, 576], 24 KV slots |
| 16 | indexer top-k `sgl_kernel::fast_topk_transform_fused` (4 kernels) | 2.4 total | 21 | f32[24, 110080] -> i32[24, 2048] |

### C. DRAFT_EXTEND_V2 (MTP layer, 1 decoder layer) — graph ON 1,518 us/iter

| operator | % | shapes |
|---|---|---|
| MoE **bf16** CK 2-stage (`ck_moe_stage1` / `stage2`) | 25.1 + 12.1 | x bf16[96, 6144]; w13 bf16[257, 1024, 6144]; w2 bf16[257, 6144, 512] |
| all-gather / reduce-scatter | 8.8 | as verify, 1 layer |
| argmax + softmax over vocab | 6.1 + 3.3 | f32[4, 154880] |
| lm-head mm | 5.9 | [96, 6144] x [6144 -> 38720] (vocab / 4 per rank) |
| sparse MLA | 3.5 | q_nope and q_rope passed **separately** here (verify passes one fp8[T, 64, 576]) |
| indexer logits | 3.4 | as verify |
| eh_proj | 2.3 | bf16[24, 12288] x [12288 -> 6144] |

Draft DECODE x4 (1 token/request, `_sparse_mla_decode_split/reduce`, G = 16 at the bf16 MoE): its graph's kernels
were **absent** from the graph-ON trace; its time (~3.6 ms per iteration, DeviceTimer minimum) came from DeviceTimer.
Phase-1 iteration kernel time ~38.4 ms (as recorded; parts: verify 33.1 + draft decode x4 ~3.6 + draft extend 1.5).

### D. Structure facts read off the capture

- DSA indexer runs on **21 of 78 layers** (0, 1, 2, 6, 10, ..., 74); the other 57 reuse `prev_topk_indices`.
- MoE sees **G = 4T** rows (attention on the local 24 tokens, MLP on all four DP ranks' 96); top-k 9 = 8 routed +
  1 fused shared expert over 257 experts; per-rank intermediate 512 at MoE TP4. Dense MLP on layers 0-2.
- Weights: target routed experts MXFP4 (packed u8 + e8m0 scales); draft MTP MoE **bf16**; every attention linear,
  indexer, router, dense MLP, o_proj bf16; MLA absorb fp8.

### E. What scales with what (three points)

| dimension | B=4, C=110,080 (p1/p3/p5) | B=4, C=240,064 (p2) | B=6, C=110,080 (p4) |
|---|---|---|---|
| verify / extend tokens T | 24 | 24 | 36 |
| MoE rows G | 96 | 96 | 144 |
| indexer logits | f32[24, 110080] | f32[24, 240064] | not captured (p4 predates the helper wrappers); indexer out i32[36, 2048] |
| index block table | i32[24, 1720] | i32[24, 3751] | not captured |
| everything else | - | identical to p1 | scales with T / G only |

Only the indexer logits, its block table and the top-k input depend on context.

### F. Phase-2 handoff and what it showed (2026-10-15 .. 10-19)

The profile was converted into a flashinfer-bench workset: **13 definitions / 80 workloads**, batch model per-rank
B ~ round(N(9, 5/3)) clamped [4, 14] (**an assumption**), bs_graph = snap_up(max over DP ranks) -> P(8/10/12/14) =
2.0 / 42.3 / 48.7 / 6.9 %. At hand-off (10-15) it was generated but not validated; later the support points were
measured and all 80 references executed (80/80 ok). Shares (full table `items/result/phase2_weighted_shares.csv`):

| operator | phase 1, bs 4, ISL 110K | phase 2, weighted over bs 8-14, ISL 155-230K |
|---|---|---|
| MXFP4 routed MoE (verify) | 27.4 % | 24.6 % |
| communication (RCCL, not a definition) | 13.7 % | 17.1 % |
| sparse MLA | 12.5 % | 13.8 % |
| DSA indexer logits + top-k | 5.1 % | 12.4 % |
| o_proj | 9.1 % | 6.8 % |
| exported definitions cover | ~73 % | 75.1 % |

Phase 2: t_iter median 52.55 / 56.64 / 61.46 / 63.18 ms at bs_graph 8 / 10 / 12 / 14; E[t_iter] 59.36 ms ->
TPOT 16.44 ms at accept 3.61 (under the assumed batch model; E[t_iter] / the deployment's simulated accept length — the
bench itself realized 3.778 per iteration at these points). Context control at bs 12: 110K -> 180K added
2.8 ms of indexer time (t_iter 58.53 -> 61.46 ms). One repeat pair: 58.53 vs 58.72 ms (0.3 %). Later live
measurement (a later stack, C56 same-node) showed per-rank decode bs mean 4.6-5.4 with bs <= 8 in 88-93 % of
samples — **the assumed batch model was wrong**; the KF campaigns had been scored on bs 8-14 (KF records;
see handoff:workset-glm52-decode).

## Environment

See `items/env/environment.md`. Summary: 1 node, 8x MI355X (gfx950), bench on GPUs 4-7; `${IMAGE}` = SGLang
v0.5.19-based ROCm image + local patches (sglang `0.5.19.dev20260917+ga9fb1c3238`, aiter `4ad99832`, triton 3.7.0,
torch `2.9.1+rocm7.2.0`); `${MODEL_DIR}` = GLM-5.2-MXFP4; in-process decode bench (tool 3) fork at bce29162 +
`items/code`. Decode flags copied from the live decode leg's server-info JSON.

## Watch out

- **Graph ON can silently be eager.** After the sglang upgrade the bench set the old gate name; graphs were captured
  and never replayed, exit 0. Gate every run on `graph_execution_counts`, not on the flag.
- **A whole graph can vanish from the trace**: draft-decode kernels were absent under graph ON (cause unknown). Count
  kernels per phase against the expected structure (calls/iter = layers x ops).
- **record_shapes is not enough**: Triton / Gluon launches and module-global helpers have no dispatcher op (the
  indexer logits kernel shows launching op "-"); `act_quant` was never captured by name.
- **Phase attribution**: the draft-extend span is named `step[DRAFT ...]`; use the enclosing `draft_extend`
  annotation.
- **Eager timings from concurrent runs are contaminated** (p1/p2 ran on two GPU halves): use eager runs for shapes only.
- **B = 4/rank is not the production batch** at higher concurrency; shares shift with B (section F). Profiled
  single runs, rank 0, synthetic KV, simulated acceptance — rankings, not latencies or correctness.
- **Measure the batch distribution** from the live log before generating a workset; keep the raw log (ours vanished).
- Weight-load straggler (one rank 2-3x slower every run; in p1/p2 three ranks ~230 s vs ~13 min, not investigated);
  670 s cold load; run points serially.
- Full list: `items/watchout`.

## Open directions

- **Not tried / not isolated**: why the draft-decode graph is invisible (a teammate later reported, second-hand,
  that `DEBUG_CLR_GRAPH_PACKET_CAPTURE=0` made live verify-graph kernels visible — 1,937 kernels per verify step;
  untested on this bench; our own model-free hipGraph probe saw no visibility change with the flag unset / 0 / 1 (n = 5),
  and the flag parses `TRUE` as off — use `0`/`1`, see handoff:profile-ep8-c256-decode); rocprofv3 `--kernel-trace`
  under hipGraph replay as a cross-check (never run on this bench; `rocprofv3 --attach` on a live server wrote nothing,
  handoff:profile-e2e-live-server; launch it with `DEBUG_CLR_GRAPH_PACKET_CAPTURE=0`, collection-only, because kernel
  tracing SIGSEGVs HIP graph replays on ROCm 7.2.0 with packet capture on, ROCm/rocm-systems#14586, issue read); the 4.9 %
  gap between kernel sum and DeviceTimer seen in the earlier TP8 profile; per-rank imbalance (only rank 0 traced);
  real MoE routing (synthetic KV); the weight-load straggler.
- **Where the GLM-5.2 picture could flip on a new model**: `speculative_attention_mode=decode` (verify then runs
  decode kernels); no attention-DP (G = T, no gather/scatter, comm share drops); dense attention instead of top-k
  sparse (attention then scales with context, not just the indexer); a2a MoE backends (rows padded to attention
  TP); deeper/shallower MTP (T = draft_tokens x B changes); custom all-reduce allowed (RCCL share changes).
- **Structural alternatives** if this path stalls: a per-module micro-bench with shape export (handoff:tool-perop-microbench,
  AKLR export gives the shape set, never time weights); live-server shape capture (the same recorder installed via
  a runtime overlay — not tried); taking shapes from the GEMM fallback logs for GEMMs (pdx:aiter-gemm-retune).
- **Cheap analysis before a GPU run**: LSP/serena on `dispatch_attn_forward_method`, the DP replay gate and the DP
  padding mode in YOUR sglang; `gh search issues/prs --repo sgl-project/sglang "speculative_attention_mode"` and
  `"can_run_decode_cuda_graph"`; read `server-info` and the decode log's per-rank running-request histogram. If the
  code read shows verify uses the decode backend and the live batch is 1-2 rows, a decode-kernel profile
  (handoff:profile-ep8-c256-decode style) answers the question and this capture is unnecessary.

## Mechanism (evidenced)

- Code read (sglang a9fb1c3238): `deepseek_v2.py:dispatch_attn_forward_method` routes TARGET_VERIFY and
  DRAFT_EXTEND_V2 to the prefill attention backend when `speculative_attention_mode=prefill`.
- Code read: `decode_cuda_graph_runner.can_run_graph` requires `forward_batch.can_run_decode_cuda_graph` under DP /
  MLP sync; the scheduler sets it in `dp_attn.py:_update_gather_batch`; a scheduler-free bench must set it itself.
- Code read: under DP attention + CUDA graph every rank pads to the max rank batch
  (`DpPaddingMode` MAX_LEN, `decode_cuda_graph_runner._max_dp_batch_size`) and bs snaps to the captured list —
  kernels see bs_graph, not each rank's B.

## Related

- handoff:kernel-profiling-overview (parent: where to profile, eager-twin attribution)
- handoff:tool-inprocess-step-bench (the bench this runs on)
- handoff:workset-glm52-decode (phase 2: the 8-step profile -> workset recipe)
- handoff:profile-ep8-c256-decode (graph-visibility probe, with_stack identity, ON vs OFF)
- handoff:profile-e2e-live-server (live-server traces; packet capture)
- handoff:kf-campaign-moe-mxfp4, handoff:kf-campaign-sparse-mla, handoff:kf-campaign-indexer (consumers of the ranking)
- pdx:decode-step-anatomy (iteration structure, live step anatomy and per-call cost model built on the same p1g2 run)
- pdx:kf-decode-overlay, pdx:kernels, pdx:tools, pdx:aiter-gemm-retune

## Sources

- Decode-side prefill shapes workspace (2026-10-08): working_process.md R0-R5; analysis "decode_side_prefill_shapes"
  §1-§7; analysis "hot_ops_joined_p1"; patches topology.graph-gate, profile_decode.port-and-shapes; scripts
  shape_capture, kernel_shapes, join_hot_shapes, summarize_shapes, run-point, container.
- Bench result files of runs p1g (void) and p1g2 (`graph_execution_counts`, `elapsed_seconds`,
  `effective_token_latency_ms_per_user`) and each run's command.txt.
- Phase-2 HANDOFF.md (2026-10-15) §1-§8; decode-workset pack-up (2026-10-19) REPORT §1-§4.
- Research notes T4 (instance I5), X-critic §1 (extraction recipe, batch-model trap), §6 (packet-capture spot check).
- Critic re-check 2026-11-02: patches apply to bce29162; shipped join reproduces the section B/C tables from the original
  traces (items/code/README.md); run settings, `graph_execution_counts`, elapsed and latency re-read from the run files.

## Public release contents

The result tables, environment and historical reproduction record preserve the
stated boundary of this experiment. Reproduction may require the pinned engine
or an equivalent public implementation. The following source artifacts were
held back during portability and provenance review.

- `items/code/profile_decode.port-and-shapes.patch` (unreleased historical overlay, diff or raw log).
- `items/code/topology.graph-gate.patch` (unreleased historical overlay, diff or raw log).

## Archived source excerpts

The following original Python source is retained as text. In the historical
command its original path ends in `.py`. These files need the original engine
and driver environment or are code excerpts rather than standalone tools. Use
the active task packages for a new run.

- [`items/code/shape_capture.py.txt`](items/code/shape_capture.py.txt)
