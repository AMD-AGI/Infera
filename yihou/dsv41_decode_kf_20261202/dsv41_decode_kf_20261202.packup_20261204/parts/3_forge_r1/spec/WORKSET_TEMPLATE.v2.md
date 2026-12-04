# Workset template for DSv4.1-Flash D-engine decode ops (SGLang 1.0 nightly 5d521f0d2a, aiter 581579ab, MI355X) (v2)

v2 (2026-12-02): corrected copy of `WORKSET_TEMPLATE.md` applying `REVIEW_workset.md` D1-D7, each re-checked first-hand
(`model_executor/runner/decode_cuda_graph_runner.py:958-964,1016-1017,1742-1744`; `model_executor/model_runner.py:1922-1932`;
`layers/attention/graph_variants.py:128-137,176-182,192`; `models/deepseek_v4.py:3034-3054,3128-3133`;
`models/deepseek_v2.py:524-531`; D log line 501). **The files under `workset_template/` are NOT changed**; the code
edits they need are listed in sec. 14. Changed text is marked **[v2]**.

Date 2026-12-02. Scope: DECODE TPOT of the PD D engine only (TP4 / attn-DP4 / EP4, DSPARK block 5, simulated accept
3.51). No GPU was used; nothing below is a measurement. [FH] = code/doc read (file:line), [inferred] = my reasoning,
ND = not determined (the item that would answer it is named). SGLang paths are relative to
`research/sgl5d5/python/sglang/`. Template files: `workset_template/` (sec. 12).

## 1. What this is
One Infera `operator_workset` per op FAMILY (all graph buckets of both B bins in one workset, N18), in the e2e-flow
layout (`workset.yaml`, `definitions/`, `workloads/`, protected `run_correctness.sh` / `run_performance.sh`,
`operators/<id>/` Forge add-on; agent-sys-kernel-forge `references/workset.md`). The workset is the claim authority;
Forge's graph timing is a search signal only (`references/workset.md` "Prepare and run"). Our deviations from the stock
e2e-flow harness are the cold-cache rotation, the per-bin gate and the anchor gate (sec. 5-8); sec. 9 states the
conflict this creates with the e2e-flow validator.

## 2. Prior failures -> template rule
| prior failure (source) | rule in this template | where enforced |
|---|---|---|
| N3 driver timed baseline vs itself (workset dir naming) | workset copied to `engine/.infera_forge_workset`, `prepare_forge_workspace.py`; `/forge_experiments/` excluded | forge/LAUNCH_CHECKLIST.md |
| N4 timed region was `torch.cat` packing, not the kernel | `entry()` = production call only, writes into preallocated outputs; no pack/convert in the graph | harness/cold_graph_bench.py, driver_skeleton.py |
| N12 zero-copy baseline still timed a harness launch | anchor gate: workset baseline per call within 10% of in-model per-call time; non-target kernels <= 2% in `--profile-run` | driver `--anchor`, checklist |
| N13 candidates moved dispatch into `run()` | `run`/`entry` delegator is a protected file (sha256); dispatch lives in the editable kernel entry | workset.yaml `protected_files` |
| N14 worksets missed the deployment's token range / variant | cases = every graph bucket of both bins from code (`cuda_graph_hook.py:614-628`) + live replay log; kernel identity per case == deployment trace | cases/buckets.py, CAPTURE_PLAN.md |
| N15 Forge KEEPs on its own 30 dB `--snr-threshold` | gate calibrated from the incumbent; launcher passes it; check `campaign_config.json` | gates.py, checklist |
| N16 GEMM worksets cache-warm (66.8 us warm vs 73-75 us rotated) | N rotated copies of every cold tensor, one graph of N calls | cold_graph_bench.rotate_copies |
| N17 Forge prepass replaced the protected driver | sha256 of protected files compared after the loop; claims only from a SEALED copy outside the Forge checkout | checklist "After the loop" |
| N18 8-case mix kept candidates that lose on other M | all buckets in one workset; per-bin occupancy-weighted gate; losing buckets excluded from dispatch | gates.bin_verdict |
| N10 concurrent starts skewed the anchor | sequential starts on `baseline_measured`; baseline measured twice, spread <= 2% | checklist |
| N5 KEEP is a search score | independent re-measure, correctness before timing | checklist |
| N11/N22 KB keyed by first kernel; brief immutable on resume | prior results + code facts in `forge_program.md` at fresh launch | checklist |
| N19 capture defect case (fewer pages) | case `cold_bytes`/`seq_lens` checked against the replay-log distribution; outlier cases marked `correctness-only` | case_schema.json |
| KB moe-mxfp4 "fix the oracle first"; KB sparse-MLA gate calibration, eager vs graph 1.07-1.42x vs 3.1x | reference proven == production before campaign; graph timing only | gates.py, driver |

## 3. Case list (per op; schema `workset_template/cases/case_schema.json`, generator `cases/buckets.py`)
- Rows per op on a rank: verify T = 6 x graph_bs (`arg_groups/speculative_hook.py:920-951`: window gamma+1 = 6), draft
  T = 5 x graph_bs (**[v2]** D log line 501 "Capture draft verify CUDA graph begin. backend=full, num_tokens_per_req=5"). Graph buckets (spec) `range(1,9) + range(10,33,2) + range(40,65,4) + ...`
  (`arg_groups/cuda_graph_hook.py:614-628`) [FH]:
  - bin S (B 1-20): graph_bs 1-8, 10, 12, 14, 16, 18, 20 -> verify rows 6-48, 60, 72, 84, 96, 108, 120 (14 cases)
  - bin M (B 21-40): graph_bs 22, 24, 26, 28, 30, 32, 40 -> rows 132-192 step 12, 240 (7 cases; B 33-40 all pad to 40)
- Pad requests have seq_len 1 (`layers/attention/deepseek_v4_backend_hip_radix.py:2528-2529`) and are computed [FH].
- **[v2] Every target-verify op** (wqkv_a, wq_b, wo_a, wo_b, shared expert, mHC, sparse attention, indexer, top-k,
  lm_head, MoE, router, collectives) replays at graph_bs = bucket(max over the 4 DP ranks of B): `require_mlp_tp_gather`
  is true (attn-DP on, `moe_dense_tp_size` None), `can_run` uses `_max_dp_batch_size` (`decode_cuda_graph_runner.py:1016-1017`),
  replay pads `bs = _pad_to_bucket(max_batch_size, capture_bs)` (`:1742-1744`), `_max_dp_batch_size` =
  `max(forward_batch.original_global_num_tokens_cpu)` (`:958-964`). So `graph_bs`, `b_bin` and occupancy weights of every
  family are keyed by the per-step max-rank B; the rank's own B only sets `real_reqs` (real vs pad requests, pads have
  seq_len 1), which matters for attention / indexer / top-k work and MoE routing values, not for rows. MoE global rows
  = 4Tp. The case grid (21 buckets, rows 6-240) is unchanged. Draft graph: keyed by LOCAL B iff the draft does not use
  compressed-KV attention (`_forward_is_dp_local`, `:882-894`) - ND which holds (DSpark draft config or a replay log).
- L-dependent ops (indexer logits layers 2,8,14 width L/2, layer 20 width L, candidate select at **[v2]** max L > 16378,
  reindex 24-36 over L only while max L <= 16378, top-k scan width) get L points per bin. **[v2]** The unfiltered rule is
  max L + 6 <= 16384 (`verify_extra_tokens` = captured_req_width = 6, `graph_variants.py:132-136,192`), so 16384 is
  already filtered (re-run: all 105 v1 indexer cases are `candidate_filtered`). Default points **[v2]**: 8192 and 16378
  (unfiltered), 65536, 131072 | 200000, 300000 (147 cases per indexer op = 21 x 7); L1 = (0, 131072], L2 = (131072, 300000]; above 300000 no case
  (original kernel). "128k" read as 131072 [inferred]. The L bin is of the batch MAX L, because the graph variant is
  chosen by it (`layers/attention/graph_variants.py:127-137`) [FH]; per-request `seq_lens` carry the real spread.
- Each line: exact shapes, dtypes, layout, graph-padded rows, real B, L vector, captured tensor file + md5, occupancy
  weight, in-model anchor, deployment kernel names. TODO(capture) slots are refused by the driver.

## 4. Capture (detail: `workset_template/capture/CAPTURE_PLAN.md`, hooks `capture/sgl_capture_hooks.py`)
- Pass A, production D engine with graphs ON: wrap `Dsv41CandidateGraphVariants.select` (`graph_variants.py:114`, host
  side before each verify replay) to log batch size, seq_lens quantiles, variant **[v2] and
  `list(forward_batch.original_global_num_tokens_cpu)`** (the exact input of `_max_dp_batch_size`); bucket = smallest
  capture bs >= its max -> occupancy weights per (bucket, L bin) + L mass. `select` runs on every target-verify replay
  (`_resolve_attention_variant` -> `select`, `decode_cuda_graph_runner.py:848-853`, called at `:1752`; the
  `select_for_max_seq_len` early path is disabled under attention DP, `:1988-2000`) [reviewer FH]. **[v2]** Do NOT log Tp
  in `prepare_mlp_sync_batch`: it is called only from `_prepare_eager_forward_batch` (`model_runner.py:1922-1932`), which
  the graph path skips.
- Pass B, in-process tool (measure/tool2_nt, graphs forced off): call-site wrappers record real args at each bucket;
  routing/indexer values from a real-text run (tool2 inputs are synthetic + balanced routing, tool2 README).
- In a graph-mode server Python wrappers only see warm-up/capture calls, never replays (KB sparse-MLA step 7) -> values
  must come from Pass B, weights/frequencies from Pass A.

## 5. Timing protocol (harness/cold_graph_bench.py, protected)
1. Build N copies of every tensor the model reads cold (weights + scales; KV / index-K pools); activations shared.
   N = max(4, ceil(2 x (256 MiB MALL + 8 x 4 MiB L2) / cold_bytes)), >= 2 when one copy exceeds the cache. Cache sizes
   [FH official]: ROCm MI350 microarchitecture page and AMD MI355X brochure (links in sec. 13).
2. Warm up all copies on a side stream (JIT/autotune outside capture); capture ONE graph of N calls (call i on copy i).
3. Guard: poison all outputs, replay once, every copy must equal its eager output (bit-equal; SNR >= gate for ops with
   atomics) -> catches empty graphs and cross-copy result reuse.
4. groups >= 5 x iters >= 10 replays (e2e-flow schema floor), CUDA events around the replays; per-call ms =
   elapsed / (iters x N); report per-group ms, median, RSD.
5. Anchor gate before any campaign: baseline per call within 10% of the in-model per-call time at that bucket; else the
   workset is invalid (N12/N16). Activations-warm is [inferred]; the anchor is what checks it.
6. One GPU per measurement; baseline and candidate interleaved in one session for claims.

Cold bytes per call (one copy) [inferred from shapes in decode_op_shapes.md; scales add 1/32 for MXFP8/MXFP4]:
| op | weight shape | bytes/copy | N |
|---|---|---|---|
| wqkv_a | 1792 x 5120 fp8 | 9.5 MB | 64 |
| wq_b | 32768 x 1280 fp8 | 43.3 MB | 14 |
| wo_a | 8 x 1024 x 4096 fp8 (**[v2]** bf16 if `is_wo_a_fp8_mxscale_supported()` is False: 67.1 MB, N = 9; ND) | 34.6 MB | 18 |
| wo_b | 5120 x 8192 fp8 | 43.3 MB | 14 |
| shared gate_up / down | 4608 x 5120 / 5120 x 2304 fp8 | 24.3 / 12.2 MB | 25 / 50 |
| router | 384 x 5120 bf16 (**[v2]** fp32 if `config.router_fp32`, `deepseek_v2.py:524-531`: 7.9 MB, N = 77; ND for this checkpoint) | 3.9 MB | 154 |
| routed MoE (target, 96 local) | per expert (4608x5120 + 5120x2304) MXFP4 | 18.8 MB per TOUCHED expert; all 96 = 1.80 GB | from captured topk_ids; 2 if >= cache |
| lm_head | 129280 x 5120 bf16 | 1.32 GB | 2 |
| sparse attn / indexer | KV 584 B/slot (V4); index-K per key ND | from captured indices / seq_lens | computed per case |

## 6. Correctness gate (harness/gates.py)
- Reference: fp32 torch from published semantics, never from the kernel source; proven == production on captured cases
  (incumbent SNR recorded) before a campaign.
- gate_db = min(family ceiling, incumbent_snr - 3 dB). Ceilings: GEMM bf16 out 45 dB (prior MXFP8 GEMM workset,
  production 55.6 dB); MoE bf16 out 30 dB (KB moe-mxfp4, pristine 46-51 dB); attention bf16 out 25 dB (KB sparse-MLA
  incumbent 26.5-27 dB; prior DSv4.1 sparse MLA 18 dB); mHC and fp32 indexer logits TODO(calibrate).
- Int outputs (top-k indices): min row recall of the top-512 set vs the incumbent on identical inputs >= 0.99
  [inferred bar] plus logits gate; no NaN/Inf anywhere; I/O precision of the seam unchanged (bf16 stays bf16, MXFP8
  stays MXFP8; N8).
- Correctness on every case before any timing; a failure skips timing.

## 7. Speedup gate (per op, per B bin, per L bin)
- s_bin = sum_c w_c t_base,c / sum_c w_c t_cand,c over the bin's cases, w_c = live occupancy (Pass A); reported "all
  cases" and "as dispatched" (buckets below 1/noise_floor run the original and count as 1.0x).
- noise_floor = 1 + 2.83 x max RSD (same rule as e2e-flow `run_performance.sh`).
- Verdict: >= 2.0x target; [1.5, 2.0) may go to e2e; < 1.5x pack and report only, not sent to e2e (user rule 11-27).
- Amdahl line in every report: op share of the D step x (1 - 1/s) [share from measure/HOT_OPS.md, TODO].

## 8. Baseline anchoring and concurrency
- Baseline measured twice per case (spread <= 2%) and anchored to the in-model per-call time (sec. 5.5).
- One campaign per GPU; the next starts only after the previous logs `baseline_measured` and its anchor matches (N10).
- crusoe: gpu-burn on idle GPUs with an ops/s watch; on a sudden ~400x slowdown stop and exclude the node (N7, N9).

## 9. Forge interaction and the e2e-flow format
- Protected: forge_driver.py, cold_graph_bench.py, gates.py, baseline_entry.py (`entry` delegator), cases, data;
  sha256 in `operators[].protected_files`. Editable: kernel source files only.
- Launch with `--snr-threshold <gate_db>` (N15). After the loop: compare protected hashes, `collect_forge_output.py`,
  then correctness + performance with the SEALED workset copy outside the Forge checkout (N17).
- Format conflict [FH]: `e2e-flow/assets/schemas/workset.schema.json` allows `protocol.timing: cuda_graph_replay`, but
  `check_workset_shape.validator/check.py:486-494` reports it as "retired", and the stock harness
  `build_workset.task/harness/run_performance.sh` captures ONE call per graph (`_graph_replay`), i.e. no rotation.
  The generated Forge driver (`agent-sys-kernel-forge/assets/workset_driver.py.in`) shells out to
  `run_performance.sh --timing cuda_graph_replay`. Decision needed (leader): (a) keep our protected harness with the
  same CLI (`--operator --shape --impl --json --timing`) so the generated driver inherits rotation, and accept the
  validator complaint; or (b) upstream a `cold_cache` rotation option to the e2e-flow harness. Template assumes (a).

## 10. Dispatch / fallback and integration (detail: `workset_template/integration/DISPATCH_CONTRACT.md`)
- New kernel iff decode-side mode, rows in the validated bucket set, (L ops) batch max L <= 300000 and in a validated L
  bin, and args match the captured layout; any exception -> original; engagement logged once per (rows, path).
- Rows are decided at graph capture (host Python per bucket) [FH]; L is NOT re-evaluated per replay, so the >300k
  fallback must be a graph-variant or a device-side guard. **[v2]** A graph variant is not "add a limit": limits are
  clamped to span (`min(limit, span)`, `graph_variants.py:180`) and the list stops at span (`:181`), and anything above
  the last limit returns `candidate_filtered` (`:136`); a ">300000 -> original" variant needs both changed plus a new
  capture label (cost [inferred]).
- Hooks [FH]: dense MXFP8 GEMM `fp8_hip.apply_dense` (fp8_hip.py:100; caller fp8.py:1410); wo_a
  **[v2]** all three module globals `_wo_a_fp8_mxscale_prequant` (call `deepseek_v4.py:3035-3042`, when `wo_a_quant_freqs`
  is set), `_wo_a_fp8_mxscale_fused_invrope` (`:3043-3054`, taken whenever bound) and `_wo_a_fp8_mxscale` (`:3128-3133`),
  bound at import (:470-498); log which one fires; routed MoE `aiter.fused_moe.fused_moe` (moe_runner/aiter.py:204,
  :336); router `deepseek_v2_hip_moe.forward_gate` (:44; callers deepseek_v2.py:1223, :1369); sparse attention
  `hip_flash_mla.aiter_sparse_decode_fwd` (:52, call :217); indexer / candidate / top-k names in
  `layers/attention/dsv4/low_ratio_backend_hip.py` (:426, :108, :676, :458, :411, :472); mHC
  `deepseek_v4_fused_mhc.hc_boundary_fused_deferred` (:492); lm_head matmul `layers/logits_processor.py:1482-1505`.

## 11. Findings from this pass (one line each, for the leader)
- lm_head on gfx950 is `torch.matmul`, not aiter `tgemm.mm`: `_use_aiter_lm_head` requires gfx1250
  (`layers/logits_processor.py:94-97`) [FH]; decode_op_shapes.md row "lm_head bf16 aiter tgemm.mm" disagrees.
- The FlyDSL MXFP8 dense route needs M >= 2048 (fp8_hip.py:125-129) [FH]: every decode GEMM case (rows <= 240) runs the
  aiter `gemm_a8w8_blockscale` route; tuned-config lookup keyed by (gfx, cu_num, M or padded M, N, K)
  (`aiter/ops/gemm_op_a8w8.py:582-625` @581579ab) [FH].
- Sparse attention never takes kv_splits=1 at our rows (threshold rows >= 1024, hip_flash_mla.py:13, :124) [FH].
- The e2e-flow validator/schema disagree on `cuda_graph_replay` and its harness cannot rotate (sec. 9).

## 12. Files written
- `prep/WORKSET_TEMPLATE.md` (this file)
- `prep/workset_template/README.md` - index and build order
- `prep/workset_template/workset.yaml.tmpl` - workset skeleton (parses as YAML; TODO slots)
- `prep/workset_template/cases/case_schema.json`, `cases/buckets.py` (CPU: emits the case grid; 21 cases per B-only op,
  105 for an indexer op at 5 L points)
- `prep/workset_template/harness/cold_graph_bench.py`, `gates.py` (CPU self-test runs), `driver_skeleton.py`
- `prep/workset_template/capture/CAPTURE_PLAN.md`, `capture/sgl_capture_hooks.py`
- `prep/workset_template/integration/DISPATCH_CONTRACT.md`, `integration/dispatch_skeleton.py`
- `prep/workset_template/forge/LAUNCH_CHECKLIST.md`

## 13. TODO slots and open items
- TODO(capture): tensors, real B, seq_lens, routing, cold_bytes, occupancy weights, anchors, deployment kernel names.
- TODO(calibrate): incumbent SNR per op; mHC and indexer ceilings; top-k recall bar (0.99 is a placeholder).
- **[v2] resolved**: `select` runs on every verify replay (sec. 4). GEMM incumbent under the aiter route: group32 path,
  Triton `gemm_afp8wfp8` with `GEMM-AFP8WFP8_A32_W32X32` JSON tiles (see GEMM_TUNE_LIST.v2.md finding 1) - confirm by trace.
- ND: whether `forward_batch.batch_size` at `select` is padded (answer: read base_graph_backend.py:109 replay path or
  log n vs n_real); which wo_a branch the image runs (log at the hook); index-K bytes per key (read fp4_indexer_hip.py
  workspace/k write :738-815); aiter-internal MoE kernel (capture call tree as cap1 did); whether Pass-A hooking
  `select` sees every verify step (true only if `select` runs per replay - answer by counting log lines vs D step count).
- Sources: https://rocm.docs.amd.com/en/latest/reference/gpu-arch/mi350.html (256 MB Infinity Cache, 4 MB L2 per XCD,
  8 XCDs x 32 CUs); https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/product-briefs/amd-instinct-mi355x-gpu-brochure.pdf

## 14. [v2] Code edits still needed in `workset_template/` (not made; this pass writes .v2.md only)
- `cases/buckets.py`: key every target-verify family (not only moe) on bucket(max-rank B); add `real_reqs`; L points
  8192 and 16378 (unfiltered) -> 147 indexer cases.
- `capture/sgl_capture_hooks.py` `install_replay_logger`: also log `original_global_num_tokens_cpu`; derive bucket.
- `capture/CAPTURE_PLAN.md`: drop the `prepare_mlp_sync_batch` hook; wo_a: hook the three globals.
- `integration/DISPATCH_CONTRACT.md` option (a): restate as clamp/fallback change + new capture label.
