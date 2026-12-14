# DSv4.1-Flash decode step on SGLang 5d521f0d2a (MI355X, D = TP4 / attn-DP4 / EP4, DSPARK block 5): op shapes

Date 2026-12-02. Read-only code reading, no GPU run. Paths are relative to
`<sglang 5d521f0d2a extract>/python/sglang/` (a `git archive 5d521f0d2a` extract of `python/sglang/{srt,kernels}`).
Evidence: [FH] code read / log read; [LOG] the nightly decode log
`d0/server.log` of run `s16-v187n3-2p1d4-stickyp2-mr1024-m085d084` (an earlier task's notes dir; not shipped)
(5d521f0d2a nightly run, same flags + kit env); [INF] my arithmetic; "ND" = not determined.

Deploy env assumed (kit `s3_pd_lib8.sh:102-111`, used by that run): `SGLANG_USE_AITER=1 SGLANG_HIP_FP4_INDEXER_ROWGROUP=1
SGLANG_HIP_DSV41_INDEX_K_PAGE8=1 SGLANG_OPT_HIP_FLYDSL_MXFP8=1 SGLANG_SHARED_EXPERT_TP1=1 SGLANG_DP_SHARED_EXPERT_LOCAL=1
SGLANG_DP_USE_GATHERV=1 SGLANG_DP_USE_REDUCE_SCATTER=1 ROCM_QUICK_REDUCE_QUANTIZATION=INT8 SGLANG_SIMULATE_ACC_LEN=3.51`.
Without these, several dispatch answers below change (SGLANG_USE_AITER defaults False, environ.py:1131).

## 0. Notation and the step
- B = running requests on this DP rank (1..40 here), L = per-request context length (grows by accepted tokens; OSL acts only through L).
- One step = (a) DSpark draft forward, (b) target verify forward, (c) eager accept + draft-KV inject. [FH, worker `speculative/dspark_components/dspark_worker_v2.py:1033-1432`]
- **Verify width is 6 tokens/request, not 5**: gamma = block 5, verify = gamma+1 (`arg_groups/speculative_hook.py:920-951`;
  [LOG] `speculative_num_draft_tokens: 6`, "Capture target verify CUDA graph ... num_tokens_per_req=6").
  T = 6B verify rows. Draft forward: Td = 5B rows ([bonus, 4 mask]; `dspark_draft.py:603-643`; [LOG] draft graph num_tokens_per_req=5).
- DP padding: decode/verify uses MAX_LEN mode (`layers/dp_attention.py:211-243`), so every MoE / collective op sees
  **Tp = max over the 4 DP ranks of T, padded to the graph bucket**, global buffer 4*Tp rows. So MoE cost depends on the
  *largest* B among the 4 ranks, not on this rank's B. Pad rows are routed and computed (`token_dispatcher/standard.py:251-258`).
- Attention TP = tp/attn_dp = 1: every rank holds all 64 heads, wq_b/wo_a/wo_b are unsharded, no attention all-reduce.

## 1. Graphs [LOG + FH]
- Verify graph (backend FULL) and draft graph captured for bs = 1-8, 10..32 step 2, 40..64 step 4, 72..256 step 8 (51 buckets;
  `arg_groups/cuda_graph_hook.py:614-628`). Verify graph tokens = bs*6, draft graph = bs*5. Prefill graph disabled.
- Two verify graphs per bs (`layers/attention/graph_variants.py:139-193`; [LOG] "Candidate indexer graph limits:
  [('candidate_unfiltered', 16384)]"): `candidate_unfiltered` when batch max(L)+6 <= 2048*8 = 16384, else
  `candidate_filtered`. Keyed on the batch MAX L: one long request switches the whole rank's batch to the filtered graph.
- In graph: whole target verify forward (all layers, lm_head logits), whole draft forward incl. folded proposal tail
  (lm_head base logits + 5-step Markov + confidence head; `SGLANG_DSPARK_FOLDED_PROPOSAL` default on, environ.py:636; [LOG]).
- Eager (outside graphs): accept/sampling (attn-DP disables DSPARK static mode, worker:476-480), Engram history update
  (worker:1323-1335), draft KV inject `commit_hidden` (main_proj + 3 wkv + store; dspark_verify.py:379-425), forward
  metadata prep (page tables, topk lengths).

## 2. Per-layer ops of the verify forward (rows T = 6B unless marked 4Tp). Class: B = shape depends on B only; L = on L; B,L = both.

Layer map (config): ratio 0 = layers 0,1 (SWA only); ratio 2 = 2-19 (full: 2,8,14; reuse others); ratio 1 = 20-39
(20 full + candidate source; 24,28,32,36 reindex; others reuse); Engram on 1, 14.

| # | Op (per layer unless noted) | Kernel / backend selected (dispatch file:line) | Shape | Class |
|---|---|---|---|---|
| 1 | mHC boundary: deferred hc_post of prev sublayer + pre-collapse + mixing partials vs hc_fn [24,20480] fp32, x2 per layer (attn + ffn) | Triton `_hc_boundary_partial_kernel` (`kernels/ops/layernorm/mhc_boundary_hip.py:622-781`; gfx950 fused boundary `models/deepseek_common/amd/deepseek_v4_hip.py:183-212`) | in [T,4,5120] bf16, partials [80,T,24]; GEMM T x 20480 x 24 fp32 | B |
| 2 | RMSNorm + reduce + Sinkhorn(20 it) + fp8-grid fake-quant (input / post-attn norm) | Triton `_rmsnorm_sinkhorn_kernel` / `rmsnorm_fake_quant_fp8` (`mhc_boundary_hip.py:388-470`; `amd/deepseek_v4_gfx95_dense.py:107-178`) | [T,5120] | B |
| 3 | wqkv_a (fused wq_a+wkv, `SGLANG_OPT_FUSE_WQA_WKV` default on environ.py:2344) | aiter `gemm_a8w8_blockscale` MXFP8 (fp8 act + ue8m0/32) via `layers/quantization/fp8_hip.py:100-137` -> `kernels/ops/gemm/mxfp8_aiter_gfx95.py:35-59`; FlyDSL MXFP8 only for M >= 2048 (fp8_hip.py:36,125-129) | M=T, N=1792 (1280+512), K=5120 | B |
| 4 | q_norm + fake-quant | Triton `rmsnorm_fake_quant_fp8` (`deepseek_v4_hip.py:91-97`) | [T,1280] | B |
| 5 | wq_b | aiter MXFP8 GEMM (as 3) | M=T, N=32768 (64x512), K=1280 | B |
| 6 | q RoPE (fused into K store on gfx950) + SWA K: kv_norm + RoPE + fp8 quant + store to SWA ring | `set_swa_key_buffer_radix_fused_norm_rope` (`mem_cache/deepseek_v4_memory_pool.py:2395-2430`), side stream for ratio 1/2 layers (`models/deepseek_v4.py:2011-2077`, gate :2754-2770) | [T,512] kv, q [T,64,512] | B |
| 7 | Compressor (only kv-source layers 2,8,14,20): bf16 GEMM, fp32 out | torch/hipBLASLt `linear_bf16_fp32` (`kernels/ops/gemm/bf16_fp32.py:135-158`; `layers/attention/dsv4/dsv41_sparse.py:162-177`) | ratio 2: T x 1024 (wkv_gate) x 5120; ratio 1: T x 512 x 5120 | B |
| 8 | Compressed-KV norm+RoPE+FP-pack+store (c1/c2 decode store, draft_len=6) | JIT `c1/c2_decode_norm_rope_store` (`kernels/ops/attention/dsv4/low_ratio_compress.py:52,135`; dispatch `layers/attention/deepseek_v4_backend.py:3738-3755,3864-3940`) | T rows -> T (ratio 1) or <= T/2 (ratio 2) new entries | B |
| 9 | Index-K (same 4 layers): wk 512->128 + k_norm + RoPE + fp4 pack + split store | `tiny_gemm_bf16` + `index_k_norm_rope_pack_store_split` (`dsv41_sparse.py:261-264`; `dsv4/low_ratio_backend_hip.py:939-955`) | T x 128 x 512 | B |
| 10 | Indexer Q (layers 2,8,14,20,24,28,32,36): indexer wq_b + head weights_proj + RoPE + fp4 pack | wq_b via indexer quant_config Linear (aiter MXFP8 if fp8; ND whether this weight is fp8 in the SGLang load); weights_proj split-K Triton GEMV `rocm_router_gemv_split_k`; FlyDSL `index_q_rope_pack_weights_flydsl` (`low_ratio_backend_hip.py:150-191`) | wq_b T x 4096 (32x128) x 1280; weights_proj T x 32 x 5120 | B |
| 11a | Indexer logits, full layers 2,8,14 (ratio 2) | aiter FlyDSL `flydsl_pa_mqa_logits_fp4` row-group (a request's 6 rows share key loads) (`kernels/ops/attention/dsv4/fp4_indexer_hip.py:538-590`; `low_ratio_backend_hip.py:423-439`) | per request 6 q x 32 heads x 128 over **L/2** keys; out [T, ~L/2] fp32 | **B,L** |
| 11b | Indexer logits, layer 20 (ratio 1, candidate source) | same kernel | 6 q x 32 h x 128 over **L** keys; out [T, L] | **B,L** |
| 11c | Candidate selection on layer 20 (filtered variant only, max L > 16384) | Triton block scores over L/8 blocks + topk v2 -> 2048 blocks (`dsv4/candidate_blocks_hip.py:322-370`) | [T, L/8] -> [T,2048] | **B,L** |
| 11d | Reindex layers 24,28,32,36 | filtered: page8 row-group logits over the 2048x8 = 16384 candidate positions only (`candidate_blocks_hip.py:553-605`; page8 env `mem_cache/deepseek_v4_memory_pool.py:1792`); unfiltered (L <= 16384): plain logits over L | filtered: [T, 16384] (L-independent); unfiltered: [T, L] | B (L only while L <= 16384) |
| 12 | Top-k 512 + page-index transform (all 8 indexer layers) | JIT HIP topk v2 `topk_transform_paged_v2` (`dsv4/topk.py:327-380`; `candidate_blocks_hip.py:19-37`) | scores [T, L/ratio or 16384] -> [T,512] int32 | **B,L** (scan width) |
| 13 | Sparse attention (all 40 layers) | KV layout V4 (584 B rec) since `SGLANG_DSV4_KV_LAYOUT` default "v4" (environ.py:2204; `mem_cache/deepseek_v4_memory_pool.py:214-246`) [INF, consistent with LOG bytes_per_full_token=1673]; HIP backend `aiter_sparse` (auto on gfx950, `layers/attention/hip_flash_mla.py:170-182`) -> aiter gluon `pa_decode_sparse` + sglang `gfx_sparse_split_reduce` with inverse RoPE folded (hip_flash_mla.py:96-150). swapab path needs 16 heads/<=8 rows -> not taken at attn-TP1 (`deepseek_v4_backend_hip_radix.py:3417-3446`). If V41 layouts were set: Gluon `compact_attention_hip` (hip_flash_mla.py:68-93) | q [T,64,512] bf16, SWA 128 slots/row (layers 0-39); + 512 compressed slots/row (layers 2-39) | B (L only when L < 128 or compressed len < 512) |
| 14 | wo_a (grouped, G=8) | aiter `batched_gemm_a8w8_mxscale` (fused inv-RoPE+quant front end when available) if `is_wo_a_fp8_mxscale_supported()` (`models/deepseek_v4.py:470-495,3034-3062`; `amd/deepseek_v4_wo_a_fp8.py:127-136`), else bf16 batched GEMM with fp8-grid epilogue (ND which one the image takes) | 8 x [T x 1024 x 4096] | B |
| 15 | wo_b | aiter MXFP8 GEMM; mori fused wo_b+AR off (`SGLANG_OPT_FUSED_WO_B_AR` default False, environ.py:2322) | T x 5120 x 8192 | B |
| 16 | Engram (layers 1,14): hash ids, ids all-gather (RCCL int), host-table gather over PCIe (Triton `engram_gather`, 1/4 row shard per rank), int32 reduce-scatter (RCCL), wkv GEMM, gate | `layers/engram.py:1192-1214,1596-1738,1764-1832`; [LOG] "Engram lookup auto -> all_reduce", host table GTT | ids [4Tp,24]; gather [4Tp,24,256]; wkv T x 25600 x 6144 FP8 | B (4Tp) |
| 17 | Shared expert (local T rows, TP1, before dispatch); NOT fused into routed experts ([LOG] "Shared experts fusion optimization is disabled" under EP; `models/deepseek_v4.py:5097-5103`) | aiter MXFP8 GEMMs (+SiLU-mul) | gate_up T x 4608 x 5120; down T x 5120 x 2304 | B |
| 18 | MoE dispatch: all-gather bf16 | aiter custom all-gather if size fits else RCCL (`distributed/parallel_state.py:1389-1440`; `deepseek_common/moe_transport.py:115-196`) | [Tp,5120] x4 -> [4Tp,5120] | B (max over ranks) |
| 19 | Router GEMM | 4Tp <= 64: Triton split-K GEMV (`amd/deepseek_v2_hip_moe.py:47-54`); else aiter `tgemm.mm` bf16 | 4Tp x 384 x 5120 | B |
| 20 | Top-6 (sqrtsoftplus + noaux bias, routed scale 1.5 folded) | aiter `topk_gating` / Triton `rocm_router_gate` (`layers/moe/topk.py:1656-1690`) | [4Tp,384] -> [4Tp,6] | B |
| 21 | Routed experts, 96 local of 384 | `aiter.fused_moe` A8W4 (MXFP8 act, MXFP4 W per-1x32), interleaved gate, swiglu limit 10, expert_mask (`layers/moe/moe_runner/aiter.py:232-336`; `models/deepseek_v4.py:3318-3320`); aiter-internal kernel ND | ~6*Tp pairs on this rank; avg M/expert = 4Tp*6/384 = Tp/16; GEMM1 [M,5120]x[5120,4608], GEMM2 [M,2304]x[2304,5120] | B |
| 22 | MoE combine: reduce-scatterv | pynccl 4 grouped `ncclReduce` (`parallel_state.py:1350-1387`; `layers/moe/utils.py:828-847`); no post-MoE all-reduce | [4Tp,5120] -> [Tp,5120] | B |

Per step (once): input-ids gather [Tp]->[4Tp] (RCCL int, `models/deepseek_v4.py:4648-4660`); embedding replicated
(`:3960-3965`) + hc broadcast to [T,4,5120]; final `mhc_combine` + norm (`:4790-4800`); lm_head bf16 aiter `tgemm.mm`
T x 129280 x 5120, full vocab per rank, no gather (dp-lm-head with attn-TP1; `layers/logits_processor.py:552-557,1426-1500`)
-> logits [6B,129280]. Aux hidden of layers 37-39 captured for DSpark (FULL capture mode).

## 3. Draft forward (3 DSpark layers 40-42, Td = 5B rows, in graph) and eager epilogue
| Op | Kernel | Shape | Class |
|---|---|---|---|
| per layer: mHC, norms, wqkv_a / wq_b / wo_a / wo_b | as rows 1-5, 14-15 (wo_a bf16 matmul in DSparkAttention, `models/dspark.py:368-379`) | M = 5B | B |
| SWA attention (ratio 0, window 128) | same HIP backend as row 13 (draft KV layout ND) | [5B,64,512] x 128 slots | B |
| draft MoE 128 experts top-3, EP like target, DP-MoE synced across ranks | aiter fused_moe (ND) after all-gather | global 4*Tpd rows (Tpd = max 5B), avg M/expert = 4Tpd*3/128 per local 32 experts | B |
| lm_head base logits | as target lm_head | 5B x 129280 x 5120 | B |
| Markov head, 5 sequential steps | bf16 GEMM | each B x 129280 x 256 (+ embedding gather 256) | B |
| confidence head (if config enables) | Linear | 5B x 1 x 5376 | B |
| eager accept (greedy/sampling) | `AcceptGreedy` / `AcceptSampling` (`dspark_verify.py:1326-1413`) | [6B,129280] logits | B |
| eager KV inject: main_proj + norm, 3 x wkv, fused norm+rope store | `dspark.py:843-904`, `dspark_kv_inject.py:172-280` | 6B x 5120 x 15360; 3 x 6B x 512 x 5120 | B |

## 4. Which shapes ISL/OSL affect
- **Depend on L (and B)**: only the DSA indexer scan: logits + top-k on layers 2,8,14 (width L/2), layer 20 (width L, plus
  L/8 block scores when max L > 16384), and layers 24-36 only while L <= 16384 (above that they score a fixed 16384
  candidates). 7-8 of 40 layers carry an L-proportional op; cost ~ 6B * 32 heads * 128 * (3*L/2 + L) in fp4 [INF].
  Metadata (page-table width) also grows with L (outside graph).
- **Graph choice depends on max L of the batch** (unfiltered <= 16384 < filtered).
- **Everything else depends on B only** (or on max B over the 4 DP ranks for MoE/collectives/Engram): attention core is
  fixed 128 SWA + 512 sparse slots per row once L >= 1024; all GEMMs, mHC, MoE, lm_head, DSpark draft are L-independent.
- ISL matters only through initial L; OSL only through L growing during decode. Engram/SWA/compressor are L-independent.

## 5. Open (ND)
aiter-internal kernel inside `fused_moe` / `tgemm.mm`; aiter custom all-gather max size; whether the image has the aiter
wo_a mxscale batched GEMM (fp8 vs bf16 wo_a); indexer wq_b dtype as loaded; draft SWA KV layout; `num_hash_layers`;
KV layout V4 is inferred from the env default and the logged 1673 B/token, not from a log line naming the layout.
