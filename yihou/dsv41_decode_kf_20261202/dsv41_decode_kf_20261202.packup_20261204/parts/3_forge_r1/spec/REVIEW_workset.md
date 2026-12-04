# Adversarial review of prep/WORKSET_TEMPLATE.md (+ workset_template/)

Date 2026-12-02. Reviewer did not edit the deliverable. SGLang paths relative to
`research/sgl5d5/python/sglang/srt/`; aiter paths relative to `prep/aiter_src/` (clone HEAD
581579ab51ca26ddd4a08a6aa6aa983a78aaf276, verified with `git log -1`). Deployment log used as first-hand evidence:
`yihou/dsv41_sglang_pd_20261127/research/nightly_why/raw/s16-v187n3-2p1d4-stickyp2-mr1024-m085d084/d0/server.log`
(5d521f0d2a nightly D engine; "LOG" below). Re-runs in `prep/review_workset/` (copy of workset_template, outputs
`gemm|moe|attn|indexer.jsonl`). [FH] = code/log read here; [inferred] = reasoning only.

## Verdict
Usable as a template after D1-D3 are fixed. D1 changes the case keying/weights of every target-verify op, D2 makes
Pass A unable to produce the weights D1 needs, D3 leaves one graph variant without any case. The rest is minor.

## Defects

### D1 (HIGH) - every target-verify op, not only MoE/collectives, runs at the bucket of the MAX B over the 4 DP ranks
- Claim (sec. 3): "MoE, router, collectives: key = Tp = max over 4 DP ranks ..."; bins S/M and Pass A weights for the
  other families are per-rank B ("real B"), and `buckets.py` only gives the moe family the max-over-ranks key.
- Evidence [FH]:
  - `require_mlp_tp_gather()` returns True when attention DP is on and `moe_dense_tp_size is None`
    (`layers/dp_attention.py:1381-1395`). LOG server_args: `enable_dp_attention: True`, `moe_dense_tp_size: None`,
    `moe_a2a_backend: 'none'`, `enable_dp_lm_head: True`, `tp_size 4`, `ep_size 4`.
  - Target verify runner: `can_run` uses `cuda_graph_bs = self._max_dp_batch_size(forward_batch)` under
    `require_mlp_tp_gather` (`model_executor/runner/decode_cuda_graph_runner.py:1016-1017`); replay pads
    `bs = self._pad_to_bucket(max_batch_size, self.capture_bs)` (:1742-1744); `_max_dp_batch_size` =
    `max(forward_batch.original_global_num_tokens_cpu)` (:958-964). Comment at :833-835: "Under MLP TP gather the
    bucket follows the largest DP batch". Target runner is not dp-local (`_forward_is_dp_local` returns False for a
    non-draft worker, :882-886).
- Consequence: wqkv_a, wq_b, wo_a, wo_b, shared expert, mHC, sparse attention, indexer, top-k, lm_head all replay at
  rows 6 x bucket(max_r B_r) on every rank. A rank with B_r = 5 while another rank has B = 30 runs the B=30 graph
  (rows 180) with 25 pad requests (seq_len 1, `deepseek_v4_backend_hip_radix.py:2528-2529`).
- Correction: for every target-verify family, `graph_bs` / `b_bin` / occupancy weight are keyed by
  bucket(max over 4 ranks of B) per step; per-rank B only sets `real_reqs` (real vs pad requests), which matters for
  attention / indexer / top-k work and for MoE routing values, not for rows. Bins S/M must be read as bins of max-rank B.
  The case grid itself (21 buckets, rows 6-240) is unchanged.
- Draft graph: keyed by LOCAL B iff the draft does not use compressed-KV attention (`_forward_is_dp_local`,
  `decode_cuda_graph_runner.py:882-894`, `speculative/dspark_components/dspark_config.py:55-69`). ND which holds; answer:
  read the DSpark draft config (`uses_compressed_kv_attention`) or log the draft replay bs vs local B.

### D2 (MEDIUM-HIGH) - Pass A logger cannot recover the graph bucket; the proposed Tp hook point is eager-only
- `capture/sgl_capture_hooks.py` `install_replay_logger` logs `forward_batch.batch_size`, the local `seq_lens_cpu`
  quantiles and the label; it never logs the per-rank counts that choose the bucket (D1).
- `CAPTURE_PLAN.md` proposes logging Tp in `prepare_mlp_sync_batch` (`forward_batch_info.py:1779`) [inferred there].
  That function is called from `_prepare_eager_forward_batch` (`model_executor/model_runner.py:1922-1932`), whose
  docstring says "the cuda-graph path does the equivalent inside the runner's capture/replay, so this is skipped there"
  [FH]. In a graph-ON Pass A it would not fire on verify replays.
- Correction: in the `select` wrapper also log `list(forward_batch.original_global_num_tokens_cpu)` (the exact input of
  `_max_dp_batch_size`) and derive bucket = smallest capture bs >= max of it; weights per (bucket, L bin) from that.
- ND item resolvable now: `select` runs on every target-verify replay - `_resolve_attention_variant` ->
  `attention_graph_variants.select(forward_batch)` (`decode_cuda_graph_runner.py:848-853`), called in replay prep at
  :1752 (pre-planned path :1708); `_attention_varies_at` is True for every bs because `attention_variant_sizes` is only
  set on the megakernel branch when `attention_graph_variants is None` (:444-456) [FH]. The early-metadata path that
  bypasses `select` (`select_for_max_seq_len` at :2024-2028) is disabled under attention DP (:1988-2000) [FH].

### D3 (MEDIUM) - no case covers the `candidate_unfiltered` graph variant; "16384 (unfiltered edge)" is wrong
- `select_for_max_seq_len` adds `verify_extra_tokens` (= captured_req_width = 6 for DSpark target verify,
  `layers/attention/graph_variants.py:192`) before comparing with the 16384 limit (:132-136). Unfiltered iff
  batch max L + 6 <= 16384, i.e. max L <= 16378.
- Re-run (`prep/review_workset/indexer.jsonl`): all 105 indexer cases have `graph_variant = candidate_filtered`,
  including L=16384. `buckets.py` computes the right rule; the text in sec. 3 ("16384 (unfiltered edge)",
  "candidate select at max L > 16384", "reindex 24-36 only while L <= 16384") does not.
- Correction: thresholds read "max L > 16378" (filtered) / "max L <= 16378" (unfiltered). Add at least one L1 point
  <= 16378 (e.g. 16378, plus a short-context point) so the unfiltered path (reindex layers 24-36 over L, no candidate
  select) has cases; with 2 added points the indexer grid is 21 x 7 = 147 cases (or replace 16384 by 16378: still 105).
  Whether this variant carries step mass is ND; Pass A label counts answer it.

### D4 (LOW-MEDIUM) - wo_a hook misses live branches
- `_project_wo_a` has three fp8 branches [FH `models/deepseek_v4.py`]: prequant `_wo_a_fp8_mxscale_prequant`
  (:3035-3042, when `wo_a_quant_freqs` is set by the unified-KV FlyDSL decode, :1299-1318, :2970-2972), fused inverse-RoPE
  `_wo_a_fp8_mxscale_fused_invrope` (:3043-3054), plain `_wo_a_fp8_mxscale` (:3128-3133). Sec. 10 names only :3133;
  the SITES list omits `_wo_a_fp8_mxscale_prequant`. When the fused-invrope op is bound (:495-497), :3133 is not taken.
- Correction: hook all three module globals (bound at import, :475-498) and log which one fires.

### D5 (LOW) - cold-bytes table states two dtypes as facts
- Arithmetic re-checked: all nine N values match `rotate_copies` (CACHE = 256 MiB + 8 x 4 MiB = 301,989,888 B;
  e.g. wqkv_a 9,461,760 B -> 64; wq_b/wo_b 43,253,760 B -> 14; wo_a 34,603,008 B -> 18; gate_up 24,330,240 B -> 25;
  down 12,165,120 B -> 50; router 3,932,160 B -> 154; routed expert 18,800,640 B, 96 experts 1.805 GB; lm_head
  1,323,827,200 B -> 2).
- Router weight is fp32 when `config.router_fp32` (`models/deepseek_v2.py:524-531`): then 7,864,320 B, N = 77. ND for
  this checkpoint (no config.json found locally; answer: read the model's config.json).
- wo_a is fp8 only if `is_wo_a_fp8_mxscale_supported()` (`models/deepseek_v4.py:491`); otherwise bf16, 67,108,864 B,
  N = 9. Sec. 13 already lists the branch as ND; the table should say so.

### D6 (LOW) - citation: draft rows 5B
- `arg_groups/speculative_hook.py:920-951` only establishes verify window = gamma + 1 = 6. Draft rows 5/request: LOG
  line 501 "Capture draft verify CUDA graph begin. backend=full, num_tokens_per_req=5" (and `dspark_draft.py:603-643`
  per decode_op_shapes.md, not re-read here).

### D7 (LOW) - DISPATCH_CONTRACT option (a) is not "add a limit"
- `create_dsv41_candidate_graph_variants` clamps each limit to span (`min(limit, span)`, graph_variants.py:180) and stops
  at span (:181); `select_for_max_seq_len` returns `candidate_filtered` for anything above the last limit (:136).
  A ">300000 -> original" variant needs both changed plus a new capture label. Cost statement stays [inferred].

### D8 (INFO) - GEMM kernel identity under the aiter route
- Route confirmed: kit passes `--fp8-gemm-backend aiter` (`s3_pd_lib8.sh:140` next to LOG) ->
  `GFX95_MXFP8_AITER` (`layers/quantization/fp8_utils.py:1017-1022`) -> `aiter_mxfp8_blockscaled_linear` ->
  `gemm_a8w8_blockscale` (aiter `aiter/ops/gemm_op_a8w8.py:1289`). `SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE` defaults False
  (`environ.py:2301`) and is not in the kit, so the non-preshuffled group32 path applies: table
  `AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_GROUP32_FILE` via `get_CKGEMM_config` (:1346-1352; the lookup body cited at
  :582-625 is the generic getter). Docstring (:1306-1307): "Group32 currently supports libtype=triton, also its default
  on a config miss" -> the incumbent is likely the Triton blockscale kernel [inferred from docstring; confirm by trace].

## Claims checked and found correct
- Spec buckets `range(1,9)+range(10,33,2)+range(40,65,4)+...` (`arg_groups/cuda_graph_hook.py:617-623`); LOG capture
  list starts `[1..8, 10..32 step 2, 40, 44, ...]`. Bin S 14 buckets (rows 6-120), bin M 7 buckets (rows 132-192 step
  12, 240); 21 cases per B-only op, 105 per indexer op at 5 L points (re-run).
- Verify 6 rows/request (LOG `speculative_num_draft_tokens: 6`, `speculative_dspark_block_size: 5`).
- Pad requests seq_len 1 (`deepseek_v4_backend_hip_radix.py:2528-2529`; padding in `forward_batch_info.py:2065-2081`).
- lm_head: `_use_aiter_lm_head` requires gfx1250 (`layers/logits_processor.py:94`); bf16 branch is torch.matmul
  (:1502-1505) unless `enable_lm_head_output_fp32` in the model config (:548-550, then `torch.mm` fp32 out, :1453-1480;
  ND for this checkpoint).
- FlyDSL MXFP8 needs M >= 2048 (`fp8_hip.py:36, 125-129`); aiter sparse attention kv_splits=1 only at >= 1024 query
  tokens (`hip_flash_mla.py:13, 124-125`).
- Hook patchability: `fp8.py:1410` calls `fp8_hip.apply_dense` via module attr; `fused_moe` imported inside the
  function (`moe_runner/aiter.py:204`); DSv4 MoE is `deepseek_v2.DeepseekV2MoE` (`models/deepseek_v4.py:3304`) so
  `_hip_moe.forward_gate` applies; indexer/top-k names are module globals of `low_ratio_backend_hip.py` (imports :26-55).
- MI355X caches: 256 MB Infinity Cache, 4 MB L2 per XCD, 8 XCDs x 32 active CUs
  (https://rocm.docs.amd.com/en/latest/reference/gpu-arch/mi350.html).
- Sec. 9 format conflict: schema enum allows `cuda_graph_replay` (`e2e-flow/assets/schemas/workset.schema.json:347-352`),
  validator flags it as retired (`check_workset_shape.validator/check.py:486-494`), stock `_graph_replay` times one call
  (`build_workset.task/harness/run_performance.sh:58-59, 136`), noise floor 1 + 2.83 x max spread (:162-168), Forge
  driver shells out with `--timing cuda_graph_replay` (`agent-sys-kernel-forge/assets/workset_driver.py.in:67`).
- `gates.py` self-test runs (verdict e2e at 1.538x as dispatched); `workset.yaml.tmpl` parses; all .py compile.
- Scope: no prefill/P/TTFT/AKLR work; prefill appears only as "route to original" in DISPATCH_CONTRACT.

## Not reviewed
`prep/scripts/{add_exact_m_bounds.py,gemm_lookup_sim.py,gen_tune_inputs.py}` (not referenced by the deliverable);
`driver_skeleton.py` / `dispatch_skeleton.py` beyond compile; `forge/LAUNCH_CHECKLIST.md`.
