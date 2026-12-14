# GEMM tune list: DSv4.1-Flash PD D engine decode step (SGLang 5d521f0d2a, aiter 581579ab, MI355X) (v2)

v2 (2026-12-02): corrected copy of `GEMM_TUNE_LIST.md` applying `REVIEW_gemm.md` D1-D4, each re-checked first-hand:
D1 `srt/models/deepseek_common/amd/deepseek_v2_hip_moe.py:20-26` (split-K router cap -1 when `is_hash_moe`) and `:50`
(`not moe.is_hash`); D2 `srt/models/deepseek_v4_dspark.py:534` is `def build_dspark_v4_confidence_head(`; D3
`srt/speculative/dspark_components/dspark_worker_v2.py:476-480` (static mode requires `not attn_dp_enabled`); D4 no
reader of `SGLANG_OPT_HIP_FLYDSL_MXFP8` (reviewer grep; not re-grepped here). Tune inputs and `gemm_shapes.csv` are
unchanged (none of the defects changes a row). Changed text is marked **[v2]**.

Date 2026-12-02. Scope: decode TPOT of the D engine only (verify + draft forward + eager DSpark epilogue).
No GPU, no image run. Evidence tags: [FH] code read (file:line) or file read; [LOG] the 5d521f0d2a nightly D log
`${OWNER_DIR}/dsv41_sglang_pd_20261127/research/nightly_why/raw/s16-v187n3-2p1d4-stickyp2-mr1024-m085d084/d0/server.log`
(same kit env); [inferred] my derivation; ND = not determined. SGLang paths are relative to
`research/sgl5d5/python/sglang/`; aiter paths relative to `prep/aiter_src/` (ROCm/aiter checked out at
581579ab51ca; its 29 bf16 model csvs match the 29 the log merges [FH+LOG]).
Machine-readable list: `prep/gemm_shapes.csv` (605 rows, one per op x graph bucket, with the simulated lookup),
built by `prep/scripts/gemm_lookup_sim.py`; tuner inputs in `prep/tune_inputs/`.

## 1. Key findings (read first)

1. **The MXFP8 dense GEMMs (wqkv_a, wq_b, wo_b, shared expert, Engram wkv, indexer wq_b, all draft dense
   projections, main_proj, commit-KV) do not run from a CSV row: they run aiter's Triton
   `gemm_afp8wfp8` with the tile from the JSON family `GEMM-AFP8WFP8_A32_W32X32`.** Chain [FH]:
   kit sets no `SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE` (default False, `srt/environ.py:2301`) and
   `fp8_gemm_runner_backend='aiter'` [LOG] -> `resolve_block_fp8_mxfp8_backend` -> `GFX95_MXFP8_AITER`
   (`srt/layers/quantization/fp8_utils.py:1012-1023`) -> `fp8_hip.apply_dense` (`fp8_hip.py:124-137`; FlyDSL only for
   M >= 2048, `:36,125-129`) -> `aiter_mxfp8_blockscaled_linear` (`kernels/ops/gemm/mxfp8_aiter_gfx95.py:35-59`,
   `isBpreshuffled=False`) -> aiter `gemm_a8w8_blockscale`: group32 CSV lookup (`aiter/ops/gemm_op_a8w8.py:1347-1352`);
   a hit with libtype triton and a miss both call `_blockscale_triton` (`:1353-1358`, `:1393-1396`) ->
   `gemm_a8w8_blockscale_group32` (`aiter/ops/triton/gemm/basic/gemm_a8w8_blockscale_group32.py:65-76`) ->
   `gemm_afp8wfp8(config=None)` -> `_get_config(M,N,K,"GEMM-AFP8WFP8_A32_W32X32")`
   (`aiter/ops/triton/gemm/basic/gemm_afp8wfp8.py:186-190`). The CSV row's `kernelId`/`splitK` are not passed on;
   the group32 CSV (`model_configs/dsv41_a8w8_blockscale_group32_tuned_gemm.csv`, all 1224 rows `libtype=triton`)
   only decides whether the "not found tuned config" line is printed. **Tuning the group32 CSV changes nothing;
   the tuning surface is the Triton JSON.**
2. **Triton JSON lookup is bucketed, not exact** (`aiter/ops/triton/utils/gemm_config_utils.py:84-111`): the
   `<family>-N=..-K=...json` file (if present) is loaded, and the first `M_LEQ_<b>` with M <= b (b from the file's
   `M_BOUNDS`) is used. All 18 shipped files have the same `M_BOUNDS` = 1,2,4,8,16,32, then step 16 to 256, step 32
   to 1024, ... [FH]. A decode M that is not a bound runs the tile tuned at the next bound. In the two bins only
   M in {48, 80, 96, 144, 160, 192, 240} are exact bounds.
3. **One (N,K) has no tuned file at all: draft `wq_a` N=1280 K=5120** (DSpark attention is built with
   `fuse_wqa_wkv=False`, `srt/models/deepseek_v4_dspark.py:118`). It runs `DEFAULT.json` `any`
   (BLOCK 16x32x256, 2 warps, no split-K) at every M. [LOG] confirms: the only `not found tuned config` lines of the
   D log are N:1280 K:5120 at M = 5*bs for all 51 draft graph sizes (204 lines = 51 x 4 ranks).
4. **wo_a (verify, G=8, MXFP8 32x32) runs `batched_gemm_a8w8_mxscale_bpreshuffle`** (`srt/models/deepseek_v4.py:3034-3062`
   -> `models/deepseek_common/amd/deepseek_v4_wo_a_fp8.py:142-158,270-282`); its table
   (`model_configs/dsv41_batched_gemm_a8w8_blockscale_mxscale_bpreshuffle_tuned.csv` has gfx1250 rows only;
   the gfx950 rows come from `dsv4_..._tuned.csv` b=8 n=1024 k=4096 32x32) is looked up exact -> gl0 -> gl1
   (`aiter/ops/opus/policy.py:744-789`). [LOG] the D log merges this table (4x) and shows 0 BMM misses.
   Exact rows exist only at M in {48, 96, 144, 192, 240} of our verify Ms.
5. **lm_head (verify and draft) does not use aiter on gfx950**: `_use_aiter_lm_head` is gfx1250-only
   (`srt/layers/logits_processor.py:95`), so target logits run `torch.matmul` (`:1501-1505`); the draft base logits
   run `torch.matmul` too (`srt/models/dspark.py:150` via `deepseek_v4_dspark.py:1011`). Same for the compressor,
   indexer wk, Markov head, confidence head (torch -> hipBLASLt [inferred from TORCH_BLAS_PREFER_HIPBLASLT=1 in the
   kit env; torch's internal choice not read]). None of these has an aiter table to tune. This corrects
   `research/decode_op_shapes.md` row "lm_head bf16 aiter tgemm.mm".
6. **Draft wo_a (bf16, G=8)** runs SGLang's in-tree Triton `batched_gemm_bf16_fp8_grid` with a hard-coded tile
   table by row count (`kernels/ops/gemm/gfx95_batched_gemm_bf16_fp8_grid.py:20-36`, split-K for T <= 64
   `:296-302`) - tunable only by editing that table (code change), not by a CSV.
7. Graph M is the same on all 4 DP ranks: `moe_a2a_backend='none'`, `moe_dense_tp_size=None` [LOG] ->
   `require_mlp_tp_gather()` True (`srt/layers/dp_attention.py:1392-1395`) -> replay bucket = bucket(max B over DP
   ranks) (`srt/model_executor/runner/decode_cuda_graph_runner.py:1741-1746`). So every in-graph GEMM runs at
   M = 6*bs (verify) / 5*bs (draft) with bs = that bucket, on every rank.
8. Adjacent, not a GEMM table: [LOG] draft fused-MoE (key expert=32, topk=3 [inferred: draft 128 experts / EP4])
   prints `no tuned FlyDSL config ... using heuristic FlyDSL fallback` at padded tokens 32..8192 (8 lines each);
   target fused-MoE prints none. Tuner `csrc/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py` (not planned here).

9. **[v2]** Hash-MoE layers (`is_hash = layer_id < num_hash_layers`, `srt/models/deepseek_v2.py:729-730`) skip the
   split-K GEMV (`deepseek_v2_hip_moe.py:20-26,50`) and run aiter bf16 `tgemm.mm` N=384 K=5120 at every M including
   M = 24, 48 (bs 1, 2); exact gfx950 rows exist at M 24 and 48 (reviewer check), so the tune list is unchanged.
   `num_hash_layers` of Flash: ND - the local config `codex.dsv41.research/evidence/dsv41-checkpoint-config.json`
   has no hash key; `getattr(config, "num_hash_layers", 0)` would give 0 unless the HF config class sets a default
   [inferred; the D log's config dump or the config class answers it].
10. **[v2]** The kit env `SGLANG_OPT_HIP_FLYDSL_MXFP8=1` has no reader in SGLang 5d521f0d2a (reviewer grep); the FlyDSL
   MXFP8 dense route is gated only by M >= 2048 (`srt/layers/quantization/fp8_hip.py:36,125-129`), so it does not
   change decode dispatch.

Time share of these GEMMs in the 33.3 / 37.0 ms step is **not measured yet** (teammate `measure`, HOT_OPS.md).
Per the KB rule (gemm_retune readme, "Analysis before GPU hours"), expected gain = share x (1 - tuned/default);
decide go/no-go per op after that number exists.

## 2. Shapes and buckets

- Graph buckets in the bins [LOG: capture list 1-8, 10..32 step 2, 40..64 step 4, ...]: bin S (B 1-20): bs 1-8, 10,
  12, 14, 16, 18, 20; bin M (B 21-40): bs 22-32 step 2, 40 (B 33-40 all pad to 40).
- Verify M = 6*bs: S = 6,12,18,24,30,36,42,48,60,72,84,96,108,120; M = 132,144,156,168,180,192,240.
- Draft M = 5*bs: S = 5,10,15,20,25,30,35,40,50,60,70,80,90,100; M = 110,120,130,140,150,160,200.
- Router (gathered 4 ranks): target M = 24*bs, draft M = 20*bs.
- Eager DSpark epilogue (main_proj, commit KV): M = 6*B for raw B 1..40 (not graph-padded, this rank's B, not max over
  DP) **[v2: confirmed]**: under attn-DP the static/folded commit is off (`speculative/dspark_components/dspark_worker_v2.py:476-480`),
  `commit_hidden` runs eagerly (`:1367-1382`) with `bs = len(batch.seq_lens)` (`:1082`); the graph runner slices
  `hidden_states[:raw_num_token]` (`model_executor/runner/decode_cuda_graph_runner.py:2236`) (reviewer citations).

## 3. Every GEMM / GEMV on the D decode step

Backend codes: TRI = aiter group32 -> Triton `GEMM-AFP8WFP8_A32_W32X32` JSON; BMM = aiter mxscale BMM bpreshuffle
CSV; A16 = aiter `tgemm.mm` bf16 CSV; GEMV = SGLang Triton split-K GEMV, hard-coded tiles
(`kernels/ops/gemm/router_gemv_hip.py:14-34`, M <= 64); HIP = torch -> hipBLASLt, no aiter table; SGT = SGLang
Triton, hard-coded tiles. Status per bin = what `prep/gemm_shapes.csv` simulates (exact / nearest-tuned-M / untuned).

| # | Op (phase) | Call site (def; call) | Backend, dtype | N | K | M rule | Status S / M bin |
|---|---|---|---|---|---|---|---|
| 1 | wqkv_a (verify, 40 layers) | `models/deepseek_v4.py:1121`; `:2217` (hip multi-stream) / `:2033` / `:2312`, variant chosen `:2870-2921` | TRI, MXFP8 | 1792 | 5120 | 6bs | exact {48,96} else bucket / exact {144,192,240} else bucket |
| 2 | wq_b (verify) | `deepseek_v4.py:1144`; `:2236/:2239` or `:2383/:2387` | TRI, MXFP8 | 32768 | 1280 | 6bs | as #1 |
| 3 | wo_a batched G=8 (verify) | `deepseek_v4.py:3034-3062` -> `amd/deepseek_v4_wo_a_fp8.py:142-158,270-282` | BMM (flydsl/opus per row), MXFP8 32x32 | 1024 | 4096 | 6bs per group | exact {48,96} else gl0/gl1 padded / exact {144,192,240} else padded |
| 4 | wo_b (verify) | `deepseek_v4.py:1184`; `:3228` (mori fused wo_b+AR `:3224-3227` off by default) | TRI, MXFP8 | 5120 | 8192 | 6bs | as #1 |
| 5 | shared expert gate_up, TP1 (verify) | `models/deepseek_v2.py:907` (TP1), `:315`; call `:389/:402` | TRI, MXFP8 | 4608 | 5120 | 6bs (local rows) | as #1 |
| 6 | shared expert down, TP1 (verify) | `deepseek_v2.py:323`; `:502` | TRI, MXFP8 | 5120 | 2304 | 6bs | as #1 |
| 7 | Engram wkv (layers 1,14) | `layers/engram.py:1836`; `:1875` | TRI, MXFP8 | 25600 | 6144 | 6bs | as #1 |
| 8 | indexer wq_b (8 indexer layers) | `layers/attention/dsv4/dsv41_sparse.py:229`; `dsv4/low_ratio_backend_hip.py:162/:181` | TRI, MXFP8 [inferred: fp8 quant_config + N=4096,K=1280 present in the dsv41 tables; load dtype ND] | 4096 | 1280 | 6bs | as #1 |
| 9 | indexer weights_proj, M <= 64 | `low_ratio_backend_hip.py:163` | GEMV, bf16 -> fp32 partials | 32 | 5120 | 6bs (bs <= 10) | no table |
| 10 | indexer weights_proj, M > 64 | `dsv41_sparse.py:283-288` -> `layers/quantization/unquant.py:1131-1153` | A16, bf16 | 32 | 5120 | 6bs (bs >= 12) | exact {96} else padded / exact {192} else padded |
| 11 | indexer wk (kv-source layers 2,8,14,20) | `dsv41_sparse.py:261-264` (tiny_gemm off on HIP `:193-202`) | HIP, bf16 | 128 | 512 | <= 6bs compressed entries | no table |
| 12 | compressor wkv_gate, ratio 2 (layers 2,8,14) | `dsv41_sparse.py:162-177` -> `kernels/ops/gemm/bf16_fp32.py:105-109` | HIP torch.mm, bf16 -> fp32 | 1024 | 5120 | 6bs | no table |
| 13 | compressor wkv, ratio 1 (layer 20) | `dsv41_sparse.py:162-163` | HIP, bf16 | 512 | 5120 | 6bs | no table |
| 14 | router gate, 4Tp <= 64, **non-hash layers [v2]** | `amd/deepseek_v2_hip_moe.py:45-54` -> `layers/rocm_linear_utils.py:38-56` | GEMV, bf16 -> fp32 | 384 | 5120 | 24bs (bs 1-2) | no table |
| 15 | router gate, 4Tp > 64 (**hash layers: every M [v2]**) | `deepseek_v2.py:575-612` -> `rocm_linear_utils.py:30-35` | A16, bf16 [router_fp32 config flag ND, `deepseek_v2.py:524-531`] | 384 | 5120 | 24bs (bs >= 3) | exact {96,192,288,384} else padded / exact {768} else padded |
| 16 | lm_head verify logits | `layers/logits_processor.py:95` (aiter gfx1250-only), `:1501-1505` | HIP torch.matmul, bf16 | 129280 | 5120 | 6bs | no table |
| 17 | draft wq_a (3 layers) | `deepseek_v4_dspark.py:118` (unfused); `:194` | TRI, MXFP8 | 1280 | 5120 | 5bs | **untuned (DEFAULT any) at every M** |
| 18 | draft wkv | `deepseek_v4_dspark.py:151-153`; `:297/:308` | TRI, MXFP8 | 512 | 5120 | 5bs | exact {80} else bucket / exact {160} else bucket |
| 19 | draft wq_b | `deepseek_v4_dspark.py:196` | TRI, MXFP8 | 32768 | 1280 | 5bs | as #18 |
| 20 | draft wo_a G=8, bf16 | `deepseek_v4_dspark.py:366-373` -> `deepseek_v4.py:596-599` -> `amd/deepseek_v4_gfx95_dense.py:229-252` | SGT `batched_gemm_bf16_fp8_grid` | 1024 | 4096 | 5bs per group | no table (tiles `gfx95_batched_gemm_bf16_fp8_grid.py:27-36`) |
| 21 | draft wo_b | `deepseek_v4_dspark.py:378` | TRI, MXFP8 | 5120 | 8192 | 5bs | as #18 |
| 22 | draft shared expert gate_up | DSpark stage = V4 decoder layer (`deepseek_v4_dspark.py:573-596`) -> `deepseek_v2.py:907` [inferred same N,K] | TRI, MXFP8 | 4608 | 5120 | 5bs | as #18 |
| 23 | draft shared expert down | as #22 [inferred] | TRI, MXFP8 | 5120 | 2304 | 5bs | as #18 |
| 24 | draft router (128 experts) | `deepseek_v2.py:575-612` (split-K GEMV needs 384 experts, `kernels/ops/moe/rocm_router_gate.py:17,34`) | A16, bf16 | 128 | 5120 | 20bs | padded at every M (no exact row) |
| 25 | draft base logits | `deepseek_v4_dspark.py:1011` -> `models/dspark.py:129-150` | HIP torch.matmul, bf16 | 129280 | 5120 | 5bs | no table |
| 26 | draft Markov step, x5 sequential | `deepseek_v4_dspark.py:503-521` (bf16 by `SGLANG_DSPARK_OPT_MARKOV_W2_BF16`, `environ.py:639`) | HIP F.linear, bf16 | 129280 [inferred full vocab at attn-TP1] | 256 [from decode_op_shapes.md] | bs per step | no table |
| 27 | draft confidence head | builder `deepseek_v4_dspark.py:534` **[v2: def site, call site not located]**; `models/dspark.py:459` | HIP nn.Linear, bf16 | 1 | 5376 | 5bs | no table |
| 28 | DSpark main_proj (eager) | `deepseek_v4_dspark.py:606`; `:843-846` | TRI, MXFP8 | 5120 | 15360 | 6B raw **[v2: confirmed]** | exact at B 8,16,24,32,40 else bucket |
| 29 | DSpark commit KV, 3 stacked wkv (eager) | `deepseek_v4_dspark.py:859-874` -> `kernels/ops/speculative/dspark/dspark_draft_model.py:206-283` | TRI, MXFP8 (stacked weight) | 1536 | 5120 | 6B raw | as #28 |
| - | mHC mixing (T x 24 x 20480 fp32), hc head | Triton boundary kernels (`kernels/ops/layernorm/mhc_boundary_hip.py:622-781`, per decode_op_shapes.md) | in-kernel, no table | 24 | 20480 | 6bs / 5bs | out of table scope |
| - | routed experts (fused MoE) | `layers/moe/moe_runner/aiter.py:232-336` | aiter fused_moe, own tuned_fmoe table | - | - | 24bs / 20bs tokens | finding 8 |

## 4. aiter M lookup, per backend (581579ab)

- `getPaddedM` (`csrc/py_itfs_cu/gemm_common.cu:17-51`): gl0 = next pow2 below 16, then round up to 16 (<=256),
  32 (<=1024), 64 (<=4096), 128; gl1 = next pow2 (8192 cap when M > 8192 and N > 4096).
- group32 CSV (`aiter/ops/gemm_op_a8w8.py:578-632`, lru_cache): key (gfx, cu_num, M, N, K); exact, gl0, gl1; miss logs
  `not found tuned config` once per (process, shape). Behaviourally inert for group32 (finding 1).
- Triton JSON (`gemm_config_utils.py:29-125`): file `<arch>/<backend>/gemm/<family>/<CONFIG>-N=..-K=...json`
  (no `256cu` tree exists for gfx950 [FH]); first `M_LEQ_<bound>` with M <= bound in the file's `M_BOUNDS` and the key
  present, then `M_GEQ_*`, then `any`. A file with `DEFAULT_FALLBACK` is merged over DEFAULT.json (`:92-94`).
  Configs may carry a `packed` sub-config that overrides the launch (`gemm_afp8wfp8.py:192-199`).
- mxscale BMM (`aiter/ops/opus/policy.py:744-789`): key (gfx, cu, b, M, n, k, w_scale_block); exact, gl0, gl1; miss ->
  FlyDSL heuristic (`aiter/ops/batched_gemm_op_a8w8.py:347-445`).
- bf16 tgemm (`aiter/tuned_gemm.py:112-160`): key (gfx, cu, M, N, K, bias, dtype, outdtype, scaleAB, bpreshuffle);
  exact, gl0, gl1; miss -> default + log (`:247-317`). [LOG] 0 bf16 miss lines (all our A16 shapes hit padded rows).
- Table merging: `aiter/jit/core.py:804-831` globs `model_configs/*<tuned_file_name>*.csv` (not `untuned`), merges into
  `/tmp/aiter_configs/`, and fails on duplicate keys (`:715-723`); skipped when the `AITER_CONFIG_*` env is set.
- SGLang in-tree tables/JSONs (`srt/models/deepseek_common/amd/aiter_intree_tune.py`, `srt/utils/aiter_tuned_configs/`)
  touch DSv4 128x128 / minimax shapes only; [LOG] "aiter in-tree tables ... applied" lists no group32 / mxscale-BMM table.

## 5. Untuned (M,N,K) to tune (decode exact-M rule: every graph-bucket M not tuned exactly)

Machine form: `prep/tune_inputs/` (`triton_w32x32_exact_m.json`, `bmm_mxscale_bpreshuffle_untuned.csv` 16 rows,
`bf16_untuned_gemm.csv` 45 rows), generated by `prep/scripts/gen_tune_inputs.py` from `gemm_shapes.csv`.

Triton `GEMM-AFP8WFP8_A32_W32X32` (verify + draft Ms merged per (N,K), since one JSON serves both):

| (N,K) | ops | bin S (B 1-20) M | bin M (B 21-40) M |
|---|---|---|---|
| 1792,5120 | wqkv_a | 6 12 18 24 30 36 42 60 72 84 108 120 | 132 156 168 180 |
| 32768,1280 | wq_b + draft wq_b | 5 6 10 12 15 18 20 24 25 30 35 36 40 42 50 60 70 72 84 90 100 108 120 | 110 120 130 132 140 150 156 168 180 200 |
| 5120,8192 | wo_b + draft wo_b | same M as 32768,1280 | same |
| 4608,5120 | shared gate_up + draft | same | same |
| 5120,2304 | shared down + draft | same | same |
| 25600,6144 | Engram wkv | as 1792,5120 | as 1792,5120 |
| 4096,1280 | indexer wq_b | as 1792,5120 | as 1792,5120 |
| **1280,5120** | **draft wq_a (no file)** | 5 10 15 20 25 30 35 40 50 60 70 80 90 100 | 110 120 130 140 150 160 200 |
| 512,5120 | draft wkv | 5 10 15 20 25 30 35 40 50 60 70 90 100 | 110 120 130 140 150 200 |
| 5120,15360 | main_proj (eager) | 6B, B 1-20 except 8,16 (18 Ms) | 6B, B 21-40 except 24,32,40 (17 Ms) |
| 1536,5120 | commit KV (eager) | same as main_proj | same |

mxscale BMM bpreshuffle (b=8, n=1024, k=4096, 32x32), wo_a verify: S: 6 12 18 24 30 36 42 60 72 84 108 120;
M: 132 156 168 180.

bf16 tgemm: router N=384 K=5120: S: 72 120 144 168 240 336 432 480; M: 528 576 624 672 720 960.
draft router N=128 K=5120: S: 20 40 60 80 100 120 140 160 200 240 280 320 360 400; M: 440 480 520 560 600 640 800.
indexer weights_proj N=32 K=5120: S: 72 84 108 120; M: 132 144 156 168 180 240.

Not table-tunable (listed for completeness): GEMV router/weights_proj (M <= 64), draft wo_a (SGT), all HIP rows
(lm_head x2, Markov, confidence, compressor, indexer wk).

## 6. Tuning procedure (ready command list; NOT run)

Same image (`${IMAGE}`), aiter at `/sgl-workspace/aiter` [LOG paths], idle
MI355X GPUs, docker name `${OWNER_TAG}-dsv41-gemmtune`, runtime dirs on node-local disk (cluster A rule), work dir `${W}` under an
owner-tagged path. Order by measured share once HOT_OPS.md exists; draft wq_a (no file) first if its share is not negligible.

```bash
# W = an owner-tagged work dir holding a copy of this prep/ dir (W/prep/...)
# 0. writable copies of the three config trees (never edit the image's files in place)
A=/sgl-workspace/aiter; FAM=aiter/ops/triton/configs/gfx950/triton/gemm/gemm_afp8wfp8_a32_w32x32
docker run --rm -v ${W}:/w ${IMAGE} bash -c "cp -r $A/$FAM /w/tri_w32x32 && cp $A/aiter/ops/triton/utils/_triton/tuning/kernels.py /w/kernels.py"
cat ${W}/prep/patches/tuning_kernels_w32x32.py.txt >> ${W}/kernels.py      # registers gemm_afp8wfp8_a32_w32x32 (untested)
python3 -I ${W}/prep/scripts/add_exact_m_bounds.py ${W}/tri_w32x32 ${W}/prep/tune_inputs/triton_w32x32_exact_m.json   # add --with-eager for main_proj/commit-KV

# 1. Triton sweep, one (N,K) per invocation; GPUs 0-3 (README: round-robin candidates, final re-time on first GPU)
docker run -d --name ${OWNER_TAG}-dsv41-gemmtune --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
  -v ${W}:/w -v ${W}/tri_w32x32:$A/$FAM -v ${W}/kernels.py:$A/aiter/ops/triton/utils/_triton/tuning/kernels.py \
  ${IMAGE} sleep infinity
docker exec -w $A/aiter/ops/triton/utils/_triton/tuning -e PYTHONPATH=$A ${OWNER_TAG}-dsv41-gemmtune \
  python3 sweep_configs.py gemm_afp8wfp8_a32_w32x32 --N 1280 --K 5120 \
  --M 5 10 15 20 25 30 35 40 50 60 70 80 90 100 110 120 130 140 150 160 200 --gpu 0 1 2 3 --runs-dir /w/tri_runs
#   repeat for N,K in 1792,5120 32768,1280 5120,8192 4608,5120 5120,2304 25600,6144 4096,1280 512,5120 (M lists:
#   tune_inputs/triton_w32x32_exact_m.json "graph"); installs into the mounted copy ${W}/tri_w32x32
docker exec -w ... ${OWNER_TAG}-dsv41-gemmtune python3 verify_configs.py gemm_afp8wfp8_a32_w32x32 --M 6 --N 1792 --K 5120

# 2. wo_a mxscale BMM (16 rows); separate output file, never the shipped table
docker exec -w $A ${OWNER_TAG}-dsv41-gemmtune bash -c "HIP_VISIBLE_DEVICES=0,1,2,3 python3 csrc/bmm_a8w8_mxscale/bmm_a8w8_mxscale_bpreshuffle_tune.py \
  -i /w/prep/tune_inputs/bmm_mxscale_bpreshuffle_untuned.csv \
  -o /w/dsv41decode_batched_gemm_a8w8_blockscale_mxscale_bpreshuffle_tuned.csv \
  --libtype all --mp 4 -o2 /w/bmm_profile.csv"

# 3. bf16 tgemm (45 rows: router 384x5120, draft router 128x5120, weights_proj 32x5120)
docker exec -w $A ${OWNER_TAG}-dsv41-gemmtune python3 csrc/gemm_a16w16/gemm_a16w16_tune.py \
  --input_file /w/prep/tune_inputs/bf16_untuned_gemm.csv --tuned_file /w/dsv41decode_bf16_tuned_gemm.csv \
  -o2 /w/bf16_profile.csv --mp 4 --libtype all --with-hipblaslt
# pre-mount check (KB gemm_retune examples/gemm-retune-decode/items/code/check_tuned_csv.py)
python3 -I check_tuned_csv.py --aiter-configs $A/aiter/configs --mine /w/dsv41decode_bf16_tuned_gemm.csv \
  --shapes /w/prep/tune_inputs/bf16_untuned_gemm.csv --gfx gfx950 --cu 256
docker stop ${OWNER_TAG}-dsv41-gemmtune && docker rm ${OWNER_TAG}-dsv41-gemmtune   # own container only

# 4. serve (D only), one variable per A/B leg, read-only mounts, AITER_CONFIG_* for these tables unset:
#   -v ${W}/tri_w32x32/<each changed JSON>:$A/$FAM/<same name>:ro
#   -v ${W}/dsv41decode_batched_gemm_a8w8_blockscale_mxscale_bpreshuffle_tuned.csv:$A/aiter/configs/model_configs/<same>:ro
#   -v ${W}/dsv41decode_bf16_tuned_gemm.csv:$A/aiter/configs/model_configs/<same>:ro
```

Engagement checks: BMM / bf16 - the `merge tuned file under model_configs/` lines list the new file; no duplicate-key
error at start; bf16 `not found tuned config` stays 0. Triton JSON - no log line exists for it (the group32 CSV line is
unrelated, finding 1); verify with `verify_configs.py` inside the serving container (same loader) and the sha256 of the
mounted files. A/B per KB: same node, same point (c320, `SGLANG_SIMULATE_ACC_LEN=3.51`), D per-rank step p50/p90 +
TPOT, replicate inside ~2x noise band; status kept / neutral / rejected / void.

## 7. Open / ND (what would answer it)

- Time share of each row in the 33.3 ms step: graph-mode kernel profile of the D step at B in the two bins (measure
  teammate, tool3 / e2e profiler). Without it no row is a go.
- Whether the shipped buckets are actually slower than exact-M tiles at our Ms: the sweep's baseline record per M
  (installed config timed first) answers it per shape before any e2e run.
- indexer wq_b weight dtype as loaded, router_fp32 config flag, draft shared-expert N,K, Markov N/K, eager M = 6B raw:
  one D log with `AITER_LOG_TUNED_CONFIG=1` plus a shape dump hook (or tool2 shape export) settles them.
- Whether `sweep_configs.py` with the W32X32 entry reproduces the shipped tile timings (patch untested).
- hipBLASLt rows (lm_head 2x 129280x5120 per step, compressor, Markov): no aiter table on gfx950; offline hipBLASLt
  tuning or routing lm_head to aiter is a separate lever, not investigated here.
