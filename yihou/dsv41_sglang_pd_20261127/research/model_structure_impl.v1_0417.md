# DSv4.1-Flash: model structure -> implementation, SGLang 6be0d75 vs llying's vLLM PD (lens a + b)

Date 2026-11-27. Code and log reads only; no GPU, no docker. Tags: **[FH]** read by me at the pointer given;
**[2H]** second-hand (earlier note, colleague doc, recipe comment) or my inference (formula shown); **[OPEN]** not established.

Abbreviations
- `S` = SGLang source of the image `lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111` = commit `6be0d75ae`, extracted with
  `git -C /home/yihou/dev/git.16-19/sglang archive 6be0d75ae python/sglang/srt ...` into
  `/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_sglang_pd_20261127/debug/sglang_6be0d75/python/sglang/`. Paths below are relative to that.
  (The older `dsv41_vllm_pd_20261119/source/sglang_6be0d75` only has 20 files; it does not contain the model.)
- `V` = `dsv41_vllm_pd_20261119/source/vllm` @ `7a62ca0`. llying's image is vLLM nightly `9c1d45c21`; `gh api compare` says
  `9c1d45c21` is an ancestor of `7a62ca0`, 15 commits behind [FH]. Those 15 commits touch `deepseek_v41/amd/{mono_decode,rocm}.py`,
  `common/engram.py`, `compressor.py`, `v1/attention/backends/mla/{indexer,rocm_paged_mxfp4_indexer}.py`,
  `layers/sparse_attn_indexer.py`, `mla_attention.py` [FH: gh api compare file list] -> V line numbers in those files may be off by a
  few lines vs llying's image; semantics not re-checked.
- `I` = Infera `240c72a4f` (llying's kit), extracted to `dsv41_sglang_pd_20261127/debug/infera_240c72a4f/`.
- `MA` = `dsv41_vllm_pd_20261119/research/model_arch.md` (checkpoint/config facts, already verified 11-19).
- `RB` = `dsv41_vllm_pd_20261119/research/llying_pd_repro_runbook.md`; `TOP4` = `dsv41_vllm_pd_20261119/results/stepD_top4_20261125/REPORT.md`.
- Logs: `PDA_P` / `PDA_D` = `/perf_apps/yihou/dsv41_vllm_pd_20261119/runs/s3a10-p4d4-c256/{p0,d0}/server.log` (our SGLang PD-A, MoRI);
  `IX` = `dsv41_vllm_pd_20261119/notes/ix/pr5034/art/14426021305/x/t/logs/mia1-p01-g37_agg_w0.out` (InferenceX #5034 CI colocated TP4 DPA4 EP4).

---

## 0. Top findings (ranked by how directly they bear on the PD gap)

1. **Decoder SWA bounded replay (CED prefill skip) is OFF on our SGLang PD prefill, ON in vLLM's.**
   - SGLang auto-resolution: enabled only if `disaggregation_mode == "null" or is_cuda` - comment "PD on ROCm has not been run with
     it" [FH: S/srt/arg_groups/deepseek_v4_hook.py:506-520]. PD-A logs: `decoder SWA bounded replay resolved to False` on P and D,
     server_args `enable_decoder_swa_bounded_replay: False` [FH: PDA_P, PDA_D]. The colocated #5034 CI run has it **True** [FH: IX
     line 24 server_args].
   - vLLM: `cache_config.swa_bounded_replay = True` by default [FH: V/vllm/config/cache.py:381-386]; llying's PD relies on it - his
     patch #6 exists because "DeepSeek-V4.1's SWA bounded replay drops the last prompt token" on the prefill leg [FH: I/examples/
     vllm_1p1d_dsv41_flash/PATCHES.md §6].
   - Cost difference per uncached prefill token: decoder layers 20-39 run on every prompt token instead of only the last 128 ->
     active GEMM params ~15.4B vs ~7.9B per token, ~1.95x [2H: MA §2 "~7.9B prefill / ~16.1B decode"; 15.4B = 40 x 377M + Engram
     wkv 0.31B, my arithmetic]. Plus layer-20 full-N indexer scan and reindex layers 24/28/32/36 over all tokens.
   - The explicit flag passes SGLang's validator for our shape: it rejects only prefill CP, a prefill CUDA graph other than
     disabled/breakable, and DP attention unless `attn_dp_size == tp_size`, CP 1 and (HIP) `moe_a2a_backend == "none"` [FH:
     deepseek_v4_hook.py:474-498]; PD-A has TP4 = DPA4, a2a `none`, prefill graph disabled [FH: PDA_P server_args]. Whether it runs
     correctly under PD on ROCm is **[OPEN]** (the code comment says it was never run). Our launcher already has the knob
     `PD_BOUNDED_REPLAY=1` [FH: dsv41_vllm_pd_20261119/scripts/sgl/s3_pd_lib.sh header].
2. **SGLang spends ~72% of each rank's KV budget on a paged SWA pool for radix "prefix tails"; vLLM keeps SWA bounded per request.**
   - PD-A P rank: `available_bytes=150.21 GB, swa_fixed=107.80 GB, full_token=27209472`; D rank: `swa_fixed=107.07 GB,
     full_token=27682816`; both `prefix_tails=12288` [FH: PDA_P / PDA_D "DSV4 memory calculation"/"DSV4 SWA sizing"].
   - Why: encoder SWA bounded replay is off (incompatible with "DP attention on ROCm" and "PD prefill on ROCm" [FH:
     deepseek_v4_hook.py:397, 400-405]), so a cached prefix is reusable only while its last window still has SWA slots
     [FH: S/srt/model_executor/pool_configurator.py:1478-1496]; cap mode reserves `prefix_tails x (window 128 + page 256)` tokens
     of SWA [FH: pool_configurator.py:1497-1519]. 12288 x 384 = 4.72M of the 4.83M SWA tokens [2H arithmetic].
   - The D side has no radix cache (`disaggregation_decode_enable_radix_cache: False` [FH: PDA_D]) but we pass
     `--swa-prefix-tails 12288` to D as well [FH: s3_pd_a_p4d4.sh], so D reserves the same 107 GB. Default would be 0 only when
     `disable_radix_cache` is set [FH: pool_configurator.py:1484-1486]; whether D's PD mode sets that flag is [OPEN].
   - vLLM: SWA is a `SlidingWindowManager` group, out of prefix caching under bounded replay, rebuilt by recomputing the last
     window on a hit [FH: V/vllm/config/cache.py:381-386; MA §3.2]; per-request SWA ~3 MB [2H: MA §3].
   - Capacity numbers: SGLang PD-A P 27.2M compressed tokens/rank (4 ranks); vLLM P "29.9M tokens per rank" GPU prefix cache
     plus UMBP host tier [2H: I/.../PATCHES.md §10, llying's text].
3. **KV byte format: SGLang runs the V4 record (584 B) for SWA and compressed caches; llying runs fp8_e4m3 plain rows (512 B).**
   - SGLang: `SGLANG_DSV4_KV_LAYOUT` default `"v4"` [FH: S/srt/environ.py:1989-1993]; V4 = 576 data + 8 scale = 584 B/token
     [FH: S/kernels/ops/attention/dsv4/kv_layout.py:19-20, 50-85]; PD-A `kv_cache_dtype: fp8_e4m3`, `dsv4_attn_backend: flashmla`
     (the generic name; HIP picks `DeepseekV4HipRadixBackend`) [FH: PDA_P; S/srt/layers/attention/attention_registry.py:209-230].
     Index-K for ratio 1/2 forced MXFP4: 64 + 4 = 68 B [FH: S/srt/mem_cache/deepseek_v4_memory_pool.py:64-68, 1815-1830, 1906-1922].
     Configurator: `bytes_per_full_token=1673.31` [FH: PDA_P]. Reproduced exactly: page-padded V4 slot = ceil(page x 584 / 576) x 576 /
     page = 585 B for both the ratio-2 (page 128) and ratio-1 (page 256) pools; 3 x (585 + 68) / 2 + (585 + 68) = 1632.5; times the
     DSpark draft inflation (40 + 1) / 40 = 1673.3 [FH: pool_configurator.py:1415-1426, 1530-1575; kv_layout.py:103-105; arithmetic mine].
     Same method gives the SWA slot: 40 x 585 x 1.025 = 23,985 B/token, = 107.80 GiB / 4,826,112 tokens [2H arithmetic on FH log values].
   - vLLM llying: `--kv-cache-dtype fp8_e4m3` + `indexer_kv_dtype: mxfp4` + `--block-size 128` [FH: RB verbatim prefill/decode cmd];
     fp8_e4m3 selects "plain per-tensor fp8 KV rows" on the AITER sparse-MLA backend [FH: V/vllm/models/deepseek_v41/amd/rocm.py:537-543,
     638-639] = 512 B -> 2.5 x (512 + 68) = 1450 B/token [2H: MA §3.2].
   - **Unused SGLang option**: on gfx950 with the default `aiter_sparse` decode kernel, `SGLANG_DSV4_KV_LAYOUT=v41` is accepted
     [FH: deepseek_v4_memory_pool.py:209-245; S/srt/layers/attention/hip_flash_mla.py:174-186]. V41 = SWA 528 B; ratio-1/2
     compressed caches default to `V41_FP4` = 256 + 32 = 288 B ("lossless for them") [FH: deepseek_v4_memory_pool.py:185-206;
     kv_layout.py]. That is the official 2.5 x (288 + 68) = **890 B/token** [2H arithmetic, = MA fact 1], 55% of the V4 bytes and 61% of
     llying's. Decode then goes through `compact_attention_hip` instead of `pa_decode_sparse` [FH: hip_flash_mla.py:72-99]. Both PD
     roles must agree on the layout (`pd_kv_layout`, "KV layout mismatch") [FH: deepseek_v4_memory_pool.py:1878-1886;
     2H: notes/ix/pr5034/sglang52053_DeepSeek-V4_1.mdx:217]. Whether V41 works with DSpark PD + DPA on HIP, and its accuracy/speed,
     is **[OPEN]**.
4. **Prefill MoE precision: vLLM P uses a4w4 (llying's R4 lever); SGLang has no DSv4.1 a4w4 switch.** SGLang V4.1 routed experts run
   aiter `fused_moe` A8W4 (MXFP8 activations x FP4 weights) in both phases [FH: S/srt/models/deepseek_v4.py:3270-3272;
   S/srt/layers/moe/moe_runner/aiter.py:316-325]. grep for `a4w4` in `S/srt` finds only Quark/Muse paths [FH]. vLLM:
   `VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1` on P only, validated model types `deepseek_v41*` [FH: V/vllm/envs.py:153,1414;
   V/vllm/model_executor/layers/fused_moe/config.py:1331-1333, 1413-1417; RB prefill cmd]. llying's gain from it: baseline c640
   463,531 -> 486,737 [2H: RB line 4].
5. **Deployment shape differs more than kernels**: vLLM P DP2 TP1 + D DP2 TP1, MoE TP-sharded over the 2 DP ranks (AllGather +
   ReduceScatter, no EP) [2H: RB line 49]; decode ~223-228 requests/rank (T p50 1368 = req x 6) [FH: TOP4 §5]. SGLang PD-A P and D
   each TP4 DPA4 EP4, `moe_a2a_backend: none`, D `cuda_graph_max_bs_decode: 64`, D running ~17.5/rank [FH: PDA_D server_args;
   2H: resume.e2e.md PD-A observation].

---

## 1. Component map

Model facts are from MA §1 (already verified against the checkpoint). "P->D" = what the PD transfer must move.

### 1.1 Attention layer types and caches
DSv4.1-Flash has **no C4 / C128 layers**: `compress_ratios` are 0 (layers 0,1 + 3 DSpark), 2 (layers 2-19) and 1 (20-39)
[FH via MA §1.2, CFG]. The C4/C128 pools in SGLang's DSv4 code are allocated only for ratios present in the model
(`if ratio in model_ratios`) [FH: deepseek_v4_memory_pool.py:1138-1156]; PD-A logs `c4_state=0, c128_state=0` [FH: PDA_P].
(The `c4=... c128=...` numbers in "DSV4 pool sizes" are configurator sizes for V4-family pools that V4.1 does not build;
`c4_logical_size` equals the c4 number in the init line [FH: PDA_P]. Whether any bytes are actually allocated for them is [OPEN];
the init path skips absent ratios.)

| Cache | Owner layers (V4.1) | SGLang 6be0d75 (HIP, PD-A config) | vLLM llying | P->D |
|---|---|---|---|---|
| SWA KV (window 128) | every layer 0-39 + 3 DSpark | Paged pool, V4 record 584 B/token/layer, page 256; sized `cap + prefix_tails x 384` tokens -> 4.83M tokens, 107.8 GB/rank [FH: deepseek_v4_memory_pool.py:1281-1295; pool_configurator.py:1497-1519; PDA_P]. Draft has its own paged SWA pool on HIP (`uses_draft_swa_ring()` is False on HIP) [FH: deepseek_v4_memory_pool.py:146-151, 1214-1217; PDA_P "worker=draft, storage=paged"] | `SlidingWindowManager`, block 32 (128 with `--block-size 128`? [OPEN]), out of prefix cache under bounded replay; record 584 B per MA, fp8_e4m3 effect on SWA record not verified [OPEN] [2H: MA §3.2] | SGLang: SWA "resume units" from `disagg_decode_prefix_len` to seq_len, target AND draft (DSpark PD requires two SWA entries) [FH: S/srt/disaggregation/prefill.py:1785-1798; disaggregation/utils.py:1897-1907]. vLLM: last 5 blocks of SWA for target+draft [2H: g3_pd_state_transfer.md §1] |
| Compressed (main) KV ratio 2 | sources 2, 8, 14 (others reuse) | One pool, `layer_num=3`, size `full/2`, page `256/2`, layout V4 584 B (V41_FP4 288 B if `v41`) [FH: deepseek_v4_memory_pool.py:1776-1787, 185-206] | `FullAttentionManager`, consumers read source cache; fp8_e4m3 512 B [2H: MA §3.2; FH rocm.py:537-543] | Both: pages of the prompt (SGLang: suffix after decode prefix len) |
| Compressed (main) KV ratio 1 | source 20 (21-39 reuse) | `layer_num=1`, size `full`, page 256 [FH: same lines] | same as above | same |
| Indexer K (MXFP4 128-d) | sources 2/8/14 (ratio 2), 20 (ratio 1); reindex 24/28/32/36 read 20's | `force_fp4=True`, 68 B/token, page `DSV41_INDEX_PAGE_SIZE` (page-8 row-group layout for ratio 1 when `SGLANG_HIP_DSV41_INDEX_K_PAGE8=1` and aiter has #6145) [FH: deepseek_v4_memory_pool.py:542-552, 1789-1830] | `indexer_kv_dtype: mxfp4` -> 68 B [FH: V/vllm/models/deepseek_v41/attention.py:183-193; RB cmd] | Both transferred (SGLang: per full page, `index_pages_per_full_page` items) [FH: deepseek_v4_memory_pool.py:1445-1468] |
| Compressor open-pair state (ratio 2) | sources 2/8/14 | fp32 `[kv, score]` ring per request slot, `ring = 2` (pow2 >= 2 + drafts under spec) [FH: deepseek_v4_memory_pool.py:71-81, 1956-1971, 1973-1996] | `CompressorStateCache` / `CircularBufferManager` ring [2H: MA §3.2] | SGLang: `DSV4_REQUEST_STATE` (request-scoped pools) [FH: deepseek_v4_memory_pool.py:1707-1726, 2092-2104; prefill.py:1853-1857]; vLLM: ring block transferred [2H: g3 §1] |
| Ratio-1 compressor | 20 | no state (plain projection) [FH: dsv41_sparse.py:125-170] | no state [2H: g3 §1] | nothing |
| Layer-20 candidate blocks | 20 -> 24..39 | per-batch scratch in the HIP indexer [FH: low_ratio_backend_hip.py imports 23-31] | per-batch scratch [2H: g3 §1] | nothing |
| mHC residual (4 x 5120) | every layer | per-token activations only; no pool [FH: no mHC entry in `get_state_buf_infos` / `get_contiguous_buf_infos`, deepseek_v4_memory_pool.py:1402-1705] | same [2H: g3] | nothing |
| Engram n-gram history | layers 1, 14 | `EngramHasher.history` per req slot, filled from scheduler-supplied rows (`forward_batch.engram_history`) [FH: S/srt/layers/engram.py:290-310, 388-428]; not in the disaggregation code (grep "engram" in disaggregation/*.py: none) [FH] | rebuilt from token ids on D [2H: g3 §1] | nothing (rebuilt) |
| DSpark draft KV | 3 draft layers (SWA only) | separate draft pool (paged SWA), 2.18 GB weights + ~7.9 GB pool/rank in IX log [FH: IX lines 215-254] | draft layers in KV config [2H: g3] | SGLang: second SWA entry [FH: utils.py:1905-1907]; vLLM: draft context KV [2H: g3] |

Per-request P->D bytes (prompt N tokens, D without prefix cache, which is the case for both stacks here):
- SGLang V4 (current): N x 1630 B + SWA tail (target 40 + draft 3 layers, >= 128 tokens x 584 B) [2H arithmetic]. At the decode
  reference context p50 173k [FH: TOP4 §5]: ~282 MB + ~3 MB.
- SGLang V41 option: N x 890 B + SWA x 528 B -> ~154 MB at 173k [2H arithmetic].
- vLLM llying fp8_e4m3: N x 1450 B -> ~251 MB at 173k + SWA [2H arithmetic].
- How much of these bytes actually limits throughput is [OPEN]; it needs per-request transfer time from the MoRI / Mooncake logs or
  counters at the scored concurrency.

### 1.2 Kernels per component and phase

| Component | SGLang 6be0d75 on gfx950 (PD-A env) | vLLM llying (gfx950) | Cost-relevant difference |
|---|---|---|---|
| Q/KV projections, `wo_a`, `wo_b`, shared experts (FP8, UE8M0 block scales) | `Fp8LinearMethod` gfx950 routes: native MXFP8, aiter MXFP8 (FlyDSL MXFP8 GEMM when M >= 2048) [FH: S/srt/layers/quantization/fp8_hip.py:36, 100-135]; optional e8m0 mxscale bpreshuffle route `SGLANG_DSV4_DENSE_MXSCALE` (default False) [FH: environ.py:2010; fp8_utils.py:128-140]; fused `wqkv_a` (`SGLANG_OPT_FUSE_WQA_WKV` True) [FH: environ.py:2100]. **Our env `SGLANG_OPT_HIP_FLYDSL_MXFP8=1` has no reader in S** [FH: grep over S finds no `FLYDSL_MXFP8` env read] | `rocm_mxfp8_block32_gemm(_quant)`, `rocm_dsv41_mxfp8_wo_a_bmm` (`bmm_a8w8_mxscale`, `flydsl_bpreshuffle_mxfp8`, `flydsl_mxpsh`) [FH: TOP4 §2-3; V/vllm/v1/attention/ops/rocm_aiter_mla_sparse.py:2281-2304] | Which SGLang route each dense GEMM takes at our shapes is [OPEN] (needs a decode/prefill profile of SGLang). vLLM decode: ~12% of step [FH: TOP4] |
| Sparse MLA decode / verify | `DeepseekV4HipRadixBackend` -> `aiter_sparse` default on gfx950 -> aiter gluon `pa_decode_sparse` (V4 layout) or `compact_attention_hip` (V41 layouts) [FH: hip_flash_mla.py:56-139, 174-186; attention_registry.py:222-230] | `triton_sparse_mla_fwd` (`_sparse_mla_fp8`) with `VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA=True`; needs `canonical_kv` on the connector to stay on this kernel with fp8_e4m3 [FH: RB cmd; I/.../PATCHES.md §8; TOP4 §2] | vLLM: 4.1-4.8% of decode step [FH: TOP4]. SGLang share [OPEN] |
| Sparse attention prefill | OPUS sparse prefill (`SGLANG_OPT_HIP_OPUS_SPARSE_PREFILL=true` in our env): bf16 dequant of the chunk's SWA + compressed history, used only if >= 1024 query tokens, ratio-1 history <= 256 rows/query, ratio-2 <= 128, workspace <= 1M rows, and **not** when `late_layer_tail` (decoder replay) or a request window is active; else falls back to the decode kernel [FH: deepseek_v4_backend_hip_radix.py:153-160, 3105-3135]. `SGLANG_OPT_FLASHMLA_SPARSE_PREFILL` forced False on HIP [FH: deepseek_v4_hook.py:150-158] | aiter sparse MLA (prefill path not traced here) [OPEN] | Enabling decoder replay turns OPUS off for the tail layers (by the gate above); net effect [OPEN] |
| Indexer (MXFP4, 32 heads x 128, top-512; layer 20 top-2048 blocks x 8) | `DeepseekV41Indexer` (projections replicated across TP, all heads per rank) [FH: dsv41_sparse.py:205-302]; HIP scoring: aiter FP4 paged MQA logits, row-group kernel default on HIP (`SGLANG_HIP_FP4_INDEXER_ROWGROUP`), candidate-block top-k (`topk_within_candidate_blocks_hip/_page8`), `topk_transform_paged_hip` [FH: environ.py:2086-2092; low_ratio_backend_hip.py:1-45, 359-470, 491-560] | `_pa_mqa_logits_mxfp4_kernel` + `radix_topk_one_block_decode_mixed_k512/k2048` [FH: TOP4 §3] | vLLM ~5% of decode step [FH: TOP4]. SGLang [OPEN] |
| Compressors (ratio 2 pooled, ratio 1 plain) | `DeepseekV41Compressor`: bf16 weights, fp32 projection `linear_bf16_fp32`, fused `wkv_gate` on gfx950, fp32 softmax pooling, fake-FP4 RoPE quant [FH: dsv41_sparse.py:110-203] | `vllm/models/deepseek_v41/compressor.py` [2H: MA §3.2] | not measured |
| mHC (hc_mult 4, Sinkhorn 20) | aiter HIP fused post+pre across the attn/MoE boundary on gfx95 (`is_cross_layer_mhc_fusion_enabled`) [FH: S/srt/models/deepseek_common/amd/deepseek_v4_fused_mhc.py:94-101; deepseek_v4.py:3293] | `mega_mhc`, mhc_pre/post (already kf-optimised) [FH: TOP4 §2] | vLLM ~4% of decode step |
| Engram (L1, L14; 202.8 GB tables) | `placement=cpu, replication=per_node, lookup=auto` (from our `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1 ... LAYOUT=shared`, deprecated env path) [FH: deepseek_v4_hook.py:79-92; PDA_P server_args] | `--engram-config '{"cpu_offload":true}'` (pinned host, UVA) [FH: RB cmd; 2H: MA §1.5] | vLLM in-place lookup 4.5-6.2 ms/step vs 0.23 ms isolated (unexplained) [FH: TOP4 §4]. SGLang cost [OPEN] |
| Routed MoE (384 experts, top-6, intermediate 2304, FP4 weights) | aiter `fused_moe` A8W4 (`fp8_activations=True` for deepseek_v41) both phases; EP4 with DP attention, a2a `none`, gather-v / reduce-scatter (our env `SGLANG_DP_USE_GATHERV=1`, `SGLANG_DP_USE_REDUCE_SCATTER=1`) [FH: deepseek_v4.py:3270-3272; aiter.py:316-344; PDA_P `ep_size: 4, moe_a2a_backend: none`]. FlyDSL MegaMoE exists but needs `moe_a2a_backend=megamoe` [FH: S/srt/layers/moe/mega_moe_flydsl.py:238-250] | Decode: FlyDSL `mfma_moe1_silu_mul_afp8_wfp4` (21%) + `gemm2_a4w4` (12%); P: a4w4 via `VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1`; MoE TP over DP2 (NCCL AG+RS 24% of decode step) [FH: TOP4 §2-3; RB] | P a4w4 missing in SGLang (finding 4). MegaMoE and decoder replay are mutually exclusive on HIP by the validator (replay requires a2a `none`) [FH: deepseek_v4_hook.py:478-490] |
| Shared expert | `--enforce-shared-experts-fusion`, `SGLANG_SHARED_EXPERT_TP1=1`, `SGLANG_DP_SHARED_EXPERT_LOCAL=1` (PoC flag in deepseek_v2.py:1379) [FH: s3_pd_lib.sh; environ.py:860; S/srt/models/deepseek_v2.py:1379] | mxfp8 dense (`flydsl_mxpsh`) [FH: TOP4] | not measured |
| DSpark (3 draft layers, 128 experts top-3, block 5) | `DeepseekV4ForCausalLMDSpark`, gamma 5, verify 6 tokens; simulated acceptance `SGLANG_SIMULATE_ACC_LEN=3.51`; DSpark PD requires static verify + Mooncake/NIXL/MoRI + DCP 1 [FH: IX line 226 (DSpark runner init); deepseek_v4_hook.py:441-465; s3_pd_lib.sh env] | `dspark`, 5 speculative tokens, D `synthetic_acceptance_length 3.51` [FH: RB] | Equivalent benchmark convention |
| Vision | not loaded? SGLang PD-A `language_model_only: False` in IX log [FH: IX line 24]; whether the ViT weights are loaded/used is [OPEN] | `--language-model-only` [FH: RB] | Weights 0.97 GB BF16 [2H: MA] - small |

### 1.3 Memory / capacity first-hand (per rank)

| item | SGLang PD-A P | SGLang PD-A D | SGLang #5034 colocated | vLLM llying |
|---|---|---|---|---|
| target weights | 83.91 GB [FH: PDA_P "Load weight end"] | 83.91 GB [FH: PDA_D] | 83.91 GB [FH: IX] | [OPEN] (no startup log read) |
| draft weights | 2.18 GB [FH] | 2.18 GB [FH] | 2.18 GB [FH] | [OPEN] |
| KV budget (`available_bytes`) | 150.21 GB | 150.21 GB | 148.25 GB | [OPEN] |
| SWA fixed | 107.80 GB | 107.07 GB | 107.80 GB | bounded per request (~3 MB/req) [2H] |
| compressed-token capacity | 27,209,472 | 27,682,816 | 25,951,232 | P "29.9M tokens per rank" [2H: PATCHES.md §10] |
| mem fraction | 0.85 | 0.85 | 0.85 | GMU 0.95 [FH: RB] |
| bounded replay (decoder / encoder) | False / False | False / False | True / False | True (one knob covers both behaviours in vLLM) [FH: V cache.py:381-386] |

---

## 2. Levers suggested by this lens (none measured yet)

| # | lever | evidence | what would show it |
|---|---|---|---|
| L1 | `--enable-decoder-swa-bounded-replay` on SGLang PD prefill (and decode, same flag both roles) | finding 1; validator passes for TP4=DPA4, a2a none [FH: hook 474-498]; colocated CI uses it [FH: IX] | P-only throughput (uncached prefill tok/s per GPU) with/without, then a FAST screen; correctness: PD token-identical smoke vs colocated |
| L2 | `--swa-prefix-tails 0` (or small) on D | finding 2; D has no radix cache [FH: PDA_D] | D startup log (`swa_fixed` -> ~0, larger `full_token`), then D-only rate test at higher running batch |
| L3 | Re-size P's SWA tails (tails vs compressed capacity) or get encoder replay on ROCm DPA | finding 2; encoder replay rejected for DPA on ROCm and PD prefill on ROCm [FH: hook 397, 400-405] | P prefix-hit rate and recompute tokens vs tails (SGLang metrics `cache_hit_rate`, uncached prefill tokens) |
| L4 | `SGLANG_DSV4_KV_LAYOUT=v41` on both roles (890 B/token) | finding 3 [FH: memory_pool 185-245, kv_layout.py] | bring-up smoke in PD + DSpark; GSM8K/needle; KV capacity in startup log; decode step time A/B |
| L5 | a4w4 prefill MoE in SGLang (port vLLM's `use_mxfp4_w4a4_dsv4` path) | finding 4; llying +5.0% from it [2H: RB] | P-only throughput A/B after a port; kernel-level `gemm1/2_a4w4` vs A8W4 at prefill M |
| L6 | Shape: fewer P-side bytes/compute per GPU (after L1), re-split P:D | PD-A P ~100% busy, D ~17.5 req/rank [2H: resume.e2e.md] | stage-time / queue counters per role (llm-pd-bottleneck-finder method) |
| L7 | Drop the no-op env `SGLANG_OPT_HIP_FLYDSL_MXFP8=1`; decide `SGLANG_DSV4_DENSE_MXSCALE` by measurement | [FH: no reader in S; environ.py:2010] | SGLang decode profile, dense GEMM family time |

---

## 3. Open questions (with the measurement that answers each)

1. Does decoder SWA bounded replay work with SGLang PD on ROCm (MoRI, DSpark, DPA4)? -> PD smoke with the flag on both roles,
   token-identical check vs colocated, then P-only throughput.
2. SGLang decode/prefill kernel breakdown at the PD-A shapes (MoE, dense GEMM route, attention, indexer, engram, comm) -> torch
   profiler on P and D (same method as TOP4) - not available today; no SGLang trace exists in our results.
3. (resolved: 1673.31 = page-padded 585 B slots x 1.025 draft inflation, see finding 3.)
4. vLLM SWA record under `fp8_e4m3` (584 or 512 B) and the block size the SWA group uses with `--block-size 128` -> read
   V attention.py SWA spec path or llying's startup log ("Available KV cache memory").
5. Does SGLang PD D set `disable_radix_cache`, i.e. would D's tails default to 0 without our explicit `--swa-prefix-tails`? -> read
   the disaggregation server-arg hook, or start D without the flag and read "DSV4 SWA sizing".
6. Is the V41 (FP4 compressed) layout supported by MoRI PD + DSpark draft pools on HIP (draft SWA layout must match) -> smoke.
7. Per-request transfer time vs bytes in PD-A (MoRI) -> per-request KV transfer latency counters / logs at c256.
