# Adversarial review of prep/GEMM_TUNE_LIST.md (2026-12-02)

Reviewer scope: every dispatch / shape / count / table-coverage claim of GEMM_TUNE_LIST.md and the files it
references (gemm_shapes.csv, scripts/, tune_inputs/, patches/), against SGLang 5d521f0d2a
(`research/sgl5d5/python/sglang/`, "S/" below), aiter 581579ab (`prep/aiter_src/`, "A/" below) and the nightly D log
`${OWNER_DIR}/dsv41_sglang_pd_20261127/research/nightly_why/raw/s16-v187n3-2p1d4-stickyp2-mr1024-m085d084/d0/server.log`
("LOG"). No GPU, no docker. Re-runs in `prep/review_gemm/`.

## Verdict

Usable. No high- or medium-severity defect found. The core finding (MXFP8 dense GEMMs are tuned through the Triton
`GEMM-AFP8WFP8_A32_W32X32` JSONs, not the group32 CSV), every tuned-M coverage statement, and every count in
§5 / tune_inputs reproduce. Defects are one low-severity routing omission (hash-MoE router), one wrong citation,
and one [inferred] tag that can be upgraded. Gain per row is still undetermined (no time share), as the
deliverable itself says.

## Defects

| # | Sev | Where | Claim | Evidence | Corrected value |
|---|---|---|---|---|---|
| D1 | low | §3 rows 14/15, §1 | Router gate: 4Tp <= 64 -> split-K GEMV, else aiter tgemm | The split-K GEMV cap is -1 for hash-MoE layers: `S/srt/models/deepseek_common/amd/deepseek_v2_hip_moe.py:20-26` (`and not is_hash_moe` -> return -1), and `forward_gate` skips it for `moe.is_hash` (`:50`). Hash layers still compute router logits through `self.gate` (`S/srt/models/deepseek_v2.py:1230` (else-branch of the fused-gate call), consumed by `layers/moe/hash_topk.py:142-150,225-257`); `is_hash = layer_id < num_hash_layers` (`deepseek_v2.py:729-730`). So on hash layers the router is aiter `tgemm.mm` at every M, including M = 24, 48 (bs 1, 2). | Rows 14/15 should read "non-hash layers"; add: hash layers (count = `num_hash_layers` of the Flash config, ND here; the DSv4 hidden-7168 config in `${OWNER_DIR}/dsv41_vllm_pd_20261119/source/InferenceX/operatorx/runners/common/vllm/attention_models.json:467` has 3, a different model) run A16 N=384 K=5120 at M = 24bs for all bs. Tune list unchanged: `model_configs/dsv41_bf16_tuned_gemm.csv` has exact gfx950/256 rows at M 24 and 48 for N=384 K=5120 (checked). |
| D2 | trivial | §3 row 27 | confidence head call site `deepseek_v4_dspark.py:534` | `S/srt/models/deepseek_v4_dspark.py:534` is the `def build_dspark_v4_confidence_head(` line (a builder), not the forward call. | Cite the builder as def site; the call site in the folded proposal was not located by this review (ND). No effect on the list (HIP row, no table). |
| D3 | info (upgrade) | §2 last bullet, row 28/29 "6B raw [inferred]" | eager main_proj / commit-KV at M = 6*raw B | Confirmed first-hand: under attn-DP the static/folded commit is off (`S/srt/speculative/dspark_components/dspark_worker_v2.py:476-480`, `static_mode` requires `not attn_dp_enabled`); the deferred-KV store is refused for disaggregated or attn-DP (`dspark_deferred_draft_kv.py:311-333`); so `commit_hidden` runs eagerly (`dspark_worker_v2.py:1367-1382`) with `bs = len(batch.seq_lens)` (raw, `:1082`) on `hidden.view(bs, 6, -1)` (`dspark_verify.py:405`); the graph runner slices `hidden_states[:raw_num_token]` (`S/srt/model_executor/runner/decode_cuda_graph_runner.py:2236`); all 6B rows are projected (`dspark_kv_inject.py:240-249,275-280` -> `deepseek_v4_dspark.py:856,843-846`), stacked wkv via `commit_kv_proj_fused` (`kernels/ops/speculative/dspark/dspark_draft_model.py:206-283`). | Drop the [inferred] tag: M = 6*B raw, B = this rank's running requests, not graph-padded, not max over DP. |
| D4 | info | §1 finding 1 context | (not claimed; omission) kit env `SGLANG_OPT_HIP_FLYDSL_MXFP8=1` (decode_op_shapes.md:10) | `grep` over `S/` finds no reader of `SGLANG_OPT_HIP_FLYDSL_MXFP8`; the FlyDSL MXFP8 route is gated only by `_FLYDSL_MXFP8_MIN_M = 2048` (`S/srt/layers/quantization/fp8_hip.py:36,125-129`). | No change to the chain; worth one line so a reader does not assume the env changes decode dispatch. |

## Process note (reviewer's own deviation)

Two scratch name lists were written to `/tmp/claude-100882/lognames.txt` and `srcnames.txt` (harness tmp dir, outside
`prep/`) while checking the 29-csv claim. Not deleted (path lacks the owner tag); harmless text. All other output is in
`prep/review_gemm/`.

## Claims checked and upheld (evidence)

Dispatch chain (finding 1): `S/srt/environ.py:2301` (`SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE` False);
LOG `fp8_gemm_runner_backend='aiter'`; `S/srt/layers/quantization/fp8_utils.py:1013-1022` -> GFX95_MXFP8_AITER;
`fp8_hip.py:47-57` keeps `[N,K]` weight and compact scale "one row per 32 output rows" (=> W32X32, not W1X32;
`A/aiter/ops/gemm_op_a8w8.py:1098` picks group_n 32 when `w_scale.shape[0] == ceil(N/32)`); `fp8_hip.py:124-137`;
`kernels/ops/gemm/mxfp8_aiter_gfx95.py:35-59` (`isBpreshuffled=weight_preshuffled`, False); `gemm_op_a8w8.py:1347-1358`
(CSV hit with libtype triton -> `_blockscale_triton`, `split_k` is the caller's None, not the row's) and `:1393-1396`
(miss); `gemm_a8w8_blockscale_group32.py:65-76`; `gemm_afp8wfp8.py:186-190` (`_A32_W32X32`). Group32 CSV:
1224 rows, all `libtype=triton`, cu 256, 18 (N,K) x 68 M (checked). Inertness of CSV tuning: upheld.

Triton JSON lookup (finding 2): `A/aiter/ops/triton/utils/gemm_config_utils.py:84-120`; 18 specialized W32X32 files, all
with identical 68-entry `M_BOUNDS` and every `M_LEQ_<b>` present (script check); no `<cu>cu` tree under
`configs/gfx950/` (only `gluon/`, `triton/`). Exact bounds among our Ms = {48, 80, 96, 144, 160, 192, 240}: upheld.

Draft wq_a (finding 3): no `N=1280-K=5120` file; DEFAULT.json = `any` 16x32x256, 2 warps, NUM_KSPLIT 1 (read);
`deepseek_v4_dspark.py:118` `fuse_wqa_wkv=False`; LOG: exactly 204 `not found tuned config` lines, all N=1280 K=5120,
51 distinct M = 5*bs over the 51 draft buckets (re-counted).

wo_a (finding 4): target wo_a stays fp8 (LOG "Finished streaming dequant fp8 wo_a" is printed only inside the
DeepseekV4ForCausalLMDSpark load, LOG lines 288-303 for DP0, i.e. the draft's wo_a is dequantized, the target's is not);
`deepseek_v4.py:3034-3062` -> `amd/deepseek_v4_wo_a_fp8.py:142-158` (block 32 -> bpreshuffle BMM);
`A/aiter/ops/opus/policy.py:744-789`; `dsv41_batched_..._tuned.csv` = 30 gfx1250 rows only; `dsv4_batched_..._tuned.csv`
gfx950 b=8 n=1024 k=4096 32x32 has M {1,2,4,8,16,32,48,64,...,256,288,...}; exact verify M = {48,96,144,192,240};
LOG 0 "has no MXFP8 BMM tuned row" lines (logger.info level is visible in LOG). Upheld.

lm_head (finding 5): `S/srt/layers/logits_processor.py:95` (gfx1250-only aiter), `:1500-1505` torch.matmul;
LOG `enable_dp_lm_head: True`, `deepseek_v4.py:4932` -> attn-TP group of size 1 -> full vocab 129280 per rank;
draft `models/dspark.py:129-150`, LOG `speculative_dspark_lm_head_dtype: None`, `SGLANG_DSPARK_FP32_LM_HEAD` default
False (`environ.py:629`) -> torch.matmul bf16. Upheld.

Draft wo_a (finding 6): `deepseek_v4.py:534-574` fast path needs `wo_a.shape == (2,1024,4096)` (G=2), so G=8 falls to
`:596-599` -> `amd/deepseek_v4_gfx95_dense.py:38-42,229-252` = `batched_gemm_bf16_fp8_grid`; tiles hard-coded
`kernels/ops/gemm/gfx95_batched_gemm_bf16_fp8_grid.py:20-36`, split-K T <= 64 `:296-302`. Upheld.

Same M on all DP ranks (finding 7): `S/srt/layers/dp_attention.py:1392-1395`, LOG `moe_dense_tp_size: None`,
`moe_a2a_backend: 'none'`; `decode_cuda_graph_runner.py:1741-1746`. Upheld.

Router / weights_proj / indexer: `kernels/ops/gemm/router_gemv_hip.py:14,22-34` (cap 64, needs bf16, N%16, K%512);
`kernels/ops/moe/rocm_router_gate.py:17,34` (384 experts only -> draft 128-expert router always A16);
`tiny_router_gemm_max_tokens` is CUDA-only (`deepseek_common/utils.py:229-242`), so HIP reaches
`aiter_dsv3_router_gemm` -> `tgemm.mm` (`layers/rocm_linear_utils.py:30-35`); weights_proj (quant_config None,
`dsv41_sparse.py:238-245`) M>64 -> `unquant.py:1131-1153`: `prefer_hipblaslt` shapes do not include (32,5120)
(`unquant_hip.py:19-21,72-78`), `_prefer_triton_a16w16` needs K <= 2048 or a registered exact shape (none registered
for DSv4: only `dflash.py`, `rocm_muse_spark`), so `tgemm.mm`. bf16 table coverage (gfx950/256, bias False,
bf16->bf16) for N=384/128/32 K=5120: M {1,2,4,6,8,12,16,24,32,48,64,96,128,192,256,288,384,512,768,...}. Untuned lists in
§5 (router 8+6, draft router 14+7, weights_proj 4+6 = 45 rows) reproduce. Model csv set: the 29 `*bf16_tuned_gemm*`
files in aiter_src equal the 29 merged in LOG (diffed).

Arithmetic / artefacts: `gemm_lookup_sim.py` re-run in `prep/review_gemm/` -> `sim_out.csv` byte-identical to
`prep/gemm_shapes.csv` (605 rows); `gen_tune_inputs.py` re-run -> all three tune_inputs files byte-identical
(Triton JSON 11 (N,K); BMM 16 rows; bf16 45 rows). Per-(N,K) M lists in §5 match. Header formats match aiter's
`batched_gemm_..._untuned.csv` / `bf16_untuned_gemm.csv`. Graph buckets match LOG capture list (1-8, 10..32 step 2,
40, ...; verify 6/req, draft 5/req).

Procedure (§6): CLI flags exist as written (`sweep_configs.py:61-106` `--N --K --M --gpu --runs-dir`;
`verify_configs.py` single `--M`; `base_tuner.py` `-i -o --mp -o2`; `gemm_a16w16_tune.py` `--input_file --tuned_file
--libtype --with-hipblaslt`); merge glob `*<tuned_file_name>*.csv` excluding `untuned` (`A/aiter/jit/core.py:810-831`)
picks up the proposed file names; `add_exact_m_bounds.py` + `write_best_configs.py:165-215` install one bucket per
inserted bound and leave untuned new bounds skipped by the loader (key-presence check `gemm_config_utils.py:110`).
The W32X32 sweep registration patch is untested, as the deliverable states.

Scope: no prefill / P / TTFT / AKLR content found; the FlyDSL M >= 2048 mention is dispatch context only.

## Still open (not defects; unchanged from the deliverable)
- Per-row time share in the 33.3 / 37.0 ms step (no profile yet) - decides go/no-go for every row.
- `num_hash_layers` of DeepSeek-V4.1-Flash (affects only D1 row attribution): the model's config.json.
- Router weight dtype (fp32 would route to F.linear, `deepseek_v2.py:581-582`), indexer wq_b load dtype: one D log with
  `AITER_LOG_TUNED_CONFIG=1` or a shape-dump hook.
