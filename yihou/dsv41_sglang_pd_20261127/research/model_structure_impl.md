# DSv4.1-Flash: model structure -> implementation, SGLang 6be0d75 vs llying's vLLM PD (lens a + b), v2

Date 2026-11-27 (v2, ~05:10Z). Code and log reads only; no GPU, no docker, no container exec.
v1 (04:17, earlier run of this lens) is kept unchanged as `model_structure_impl.v1_0417.md`; v2 re-checks it, closes four of
its open items with first-hand reads (vLLM startup log, vLLM SWA record, decode radix flag, SGLang SWA transfer granularity)
and corrects the SWA transfer size.

Tags: **[FH]** read by me at the pointer; **[2H]** second-hand or my arithmetic (formula given); **[OPEN]** not established.

Abbreviations
- `S` = SGLang commit `6be0d75ae` (= the image `lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111`), extracted with
  `git -C /home/yihou/dev/git.16-19/sglang archive 6be0d75ae python/sglang/srt python/sglang/kernels` into
  `dsv41_sglang_pd_20261127/debug/sgl6be/python/sglang/` (paths below relative to it). `gh api` confirms 6be0d75ae is a real
  sgl-project/sglang commit of 2026-11-11 [FH]. `dsv41_vllm_pd_20261119/source/sglang_6be0d75` has only 20 files, no model.
- `V` = `dsv41_vllm_pd_20261119/source/vllm` @ `7a62ca0` (2026-11-19). llying's image is nightly `9c1d45c21`, an ancestor 15
  commits behind; those commits touch `deepseek_v41/amd/{rocm,mono_decode}.py`, `common/engram.py`, `compressor.py`,
  `v1/attention/backends/mla/{indexer,rocm_paged_mxfp4_indexer}.py` [FH: `gh api repos/vllm-project/vllm/compare/9c1d45c21...7a62ca0`]
  -> line numbers in those files may drift vs the image.
- `I` = Infera repo (this checkout), `infera/engine/vllm/gem_mooncake.py` (llying's connector wrapper).
- `MA` = `dsv41_vllm_pd_20261119/research/model_arch.md`; `RB` = `.../research/llying_pd_repro_runbook.md`;
  `TOP4` = `.../results/stepD_top4_20261125/REPORT.md`.
- Logs (read-only):
  - `PDA_P`, `PDA_D` = `/perf_apps/yihou/dsv41_vllm_pd_20261119/runs/s3a10-p4d4-c256/{p0,d0}/server.log` (our SGLang PD-A, MoRI
    ionic_0..3; `cmd.txt` beside each). `COLO` = `/perf_apps/.../runs/s2o-sgl-tp4dpa4ep4-c256/server.log` (our #5034 colocated repro, openai).
  - `VLP`, `VLD` = crusoe `/shared_nfs/yihou/dsv41_vllm_pd_20261119/llying_repro/w/packed/pd1p1d-c640-r4-a4w4p-1124T1544/{prefill,decode}.log.gz`
    (our repro of llying R4, 489,954), read via `spur exec 314972 zcat | grep`.

---

## 0. Top findings

1. **CED prefill skip ("decoder SWA bounded replay") is ON in vLLM's PD prefill and OFF in our SGLang PD prefill.**
   - vLLM P and D log: `Decoder SWA bounded replay: in eager prefill steps, layer 20 writes its KV for every token, and the rest of
     it and layers 21-39 run on each request's last 128 tokens only.` [FH: VLP, VLD, `model.py:744`]. Code: V/vllm/models/deepseek_v41/amd/model.py:713-752
     (gates 1119-1158). Mooncake handles it by truncating the last prompt token on P and recomputing it on D
     [FH: V/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py:1055-1057, 1107-1114, 1150-1156].
   - SGLang: auto-resolution enables it only if `disaggregation_mode == "null" or is_cuda` ("PD on ROCm has not been run with it")
     [FH: S/srt/arg_groups/deepseek_v4_hook.py:500-520]. PD-A P and D: `decoder SWA bounded replay resolved to False` [FH: PDA_P, PDA_D].
     Our colocated #5034 repro passes the flag explicitly: `enable_decoder_swa_bounded_replay: True` [FH: COLO server_args;
     dsv41_vllm_pd_20261119/scripts/sgl/s2_ix5034_c256.sh:30].
   - No PD run of ours has had it on the prefill side: s3b6 passed `--enable-decoder-swa-bounded-replay` to D only (P resolved False)
     [FH: runs/s3b6-p6d2-dci-c256/{p0,d0}/cmd.txt + server.log].
   - The explicit flag passes the validator for PD-A's shape (attn TP 1 = DPA4, HIP a2a `none`, prefill CUDA graph disabled)
     [FH: deepseek_v4_hook.py:466-499]. SGLang implementation: tail from the last kv_source layer (20), which writes its compressed KV
     for every row, layers 20..39 on the last 128 tokens [FH: S/srt/models/deepseek_v4.py:4010-4030; S/srt/models/deepseek_v4_replay_tail.py:1-10].
   - Cost scale: active params per uncached prefill token ~7.9B with the skip vs ~16B without [2H: MA §2]. That P-side work
     difference is not measured on our stack [OPEN]; correctness under PD on ROCm [OPEN].

2. **SGLang spends ~72% of each rank's target KV pool on paged SWA "prefix tails", on D as well where it is unusable.**
   - Pool sizes (all ranks): P `full=27209472, swa=4826112`, D `full=27682816, swa=4793088`, both `mode=cap ... prefix_tails=12288`
     [FH: PDA_P, PDA_D "DSV4 SWA sizing" / "DSV4 pool sizes"]. Cap = request cap + `prefix_tails x (window 128 + page 256)`
     [FH: S/srt/model_executor/pool_configurator.py:1497-1519].
   - My byte model reproduces the logged memory: target pool = full x 1632.5 + swa x 585 x 40 = 41.37 + 105.18 = 146.54 GiB vs
     logged 192.17 -> 45.22 GiB = 146.95 GiB; draft SWA pool swa x 585 x 3 = 7.89 GiB vs logged 45.22 -> 37.33 = 7.89 GiB
     [FH log values; 2H arithmetic, `debug` python one-liner]. So SWA = 105.2 / 146.5 = 72% of the target pool.
   - D: PD decode forces `disable_radix_cache=True` unless `--disaggregation-decode-enable-radix-cache` [FH: S/srt/arg_groups/pd_disaggregation_hook.py:98-127;
     PDA_D server_args `disable_radix_cache: True`], but our D launcher passes `--swa-prefix-tails 12288` explicitly
     [FH: s3_pd_a_p4d4.sh; PDA_D `swa_prefix_tails: 12288`], which overrides the "0 when radix disabled" default
     [FH: pool_configurator.py:1478-1486]. Tails occupy 4,718,592 slots x 585 B x 43 layers = 110.5 GiB/rank on D; at 1632.5 B per
     compressed token that is ~72.7M tokens of global KV [2H arithmetic]. Whether the configurator hands all of it to the full pool
     when tails = 0 is [OPEN] (needs a D startup log).
   - vLLM: SWA is a `SlidingWindowManager` group in 32-token blocks [FH: V/vllm/models/deepseek_v41/attention.py:648-668], kept out of
     prefix caching under bounded replay [2H: MA §1.3 / V cache.py:381-386].

3. **KV record bytes: SGLang runs the V4 record (584 B, page-padded to 585) for SWA and both compressed caches; llying runs plain
   fp8_e4m3 rows (512 B); the official V4.1 FP4 record (288 B) is available in SGLang on gfx950 but not selected.**
   - SGLang `SGLANG_DSV4_KV_LAYOUT` default `"v4"` [FH: S/srt/environ.py:1989-1993]; not set by our env [FH: s3_pd_lib.sh:71-80].
     V4 = 576 data + 8 scale = 584 B [FH: S/kernels/ops/attention/dsv4/kv_layout.py:19-20, 49-96]; pool asserts it
     [FH: S/srt/mem_cache/deepseek_v4_memory_pool.py:323-339, assert at 329]. Page bytes `ceil(page x 584 / 576) x 576` -> 585 B/slot at page 128 and 256 [2H].
   - Low-ratio indexer K is forced MXFP4 (64 + 4 = 68 B) regardless of `enable_deepseek_v4_fp4_indexer` (False in PD-A)
     [FH: deepseek_v4_memory_pool.py:64-68, 1820-1831; PDA_P server_args].
   - SGLang global bytes/token = 3 x (585 + 68)/2 + (585 + 68) = **1632.5 B** [2H; matches the pool size check in finding 2].
   - Option: `SGLANG_DSV4_KV_LAYOUT=v41` is accepted on gfx950 with the default `aiter_sparse` kernel
     [FH: deepseek_v4_memory_pool.py:209-245; S/srt/layers/attention/hip_flash_mla.py:174-186]; SWA becomes V41 528 B and ratio-1/2
     caches V41_FP4 288 B ("lossless for them") [FH: deepseek_v4_memory_pool.py:185-206; kv_layout.py:84-96] -> **890 B/token** global
     [2H], 55% of current. Caveats [FH]: the HIP decode fast path `swapab_attention` and `_fold_lengths_for_aiter_sparse` are gated on
     `shape[-1] == KVLayout.V4.bytes_per_token` [FH: S/srt/layers/attention/deepseek_v4_backend_hip_radix.py:3404-3446], so V41 takes the
     generic `flash_mla_with_kvcache_entrypoint` path (3448-3466); `v41_new` raises on HIP (memory_pool:236-241); both PD roles must
     match (`pd_kv_layout`, S/srt/disaggregation/common/conn.py:1483) [FH]. Accuracy, speed and PD/DSpark support of V41 on HIP [OPEN].
   - vLLM llying: `--kv-cache-dtype fp8_e4m3`, `indexer_kv_dtype: mxfp4`, `--block-size 128` [FH: RB verbatim cmd lines 116-120];
     ROCm keeps the V4 packed record only for fp8_ds_mla; with fp8_e4m3 the SWA and compressed caches are plain `[blocks, block, 512]`
     rows [FH: V/.../deepseek_v41/attention.py:196-210, 610-616, 1244-1249, 1302-1321]; TOP4 reports the decode KV pool as
     `[626271, 32, 512] fp8` [FH: TOP4 §5]. Global = 2.5 x (512 + 68) = 1450 B/token [2H]. Keeping the aiter sparse MLA kernel with
     fp8_e4m3 under PD needs the connector to claim `only_restores_canonical_kv` (`canonical_kv: true`) [FH: I/infera/engine/vllm/gem_mooncake.py:23-31, 50-56].

4. **Per-request P->D bytes (both stacks send the whole prompt; neither decode has a prefix cache).**
   - SGLang D: radix disabled (finding 2) -> `disagg_decode_prefix_len = 0` -> all prompt pages of the compressed + indexer pools
     [FH: S/srt/disaggregation/prefill.py:1803-1822 suffix payloads]. vLLM D: `--no-enable-prefix-caching` [FH: RB decode cmd line 137].
   - SWA: SGLang sends the pages covering `[seq_len - 128, seq_len)` floored to the 256-token page, for target AND draft
     (DSpark PD requires both SWA entries) [FH: S/srt/mem_cache/static_kv_storage.py:194-250 (`begin = begin // page_size * page_size`);
     S/srt/disaggregation/prefill.py:1785-1798; S/srt/disaggregation/utils.py:1897-1907]. One page item = 149,760 B per layer
     [2H: 256 x 585] -> 1 or 2 pages x 43 layers = **6.4 or 12.9 MB/request**. vLLM clips each SWA group to
     `cdiv(128, 32) + 1 = 5` blocks [FH: mooncake_connector.py:1075-1105] -> 160 x 512 x 43 = **3.5 MB** [2H]. (v1 said "~3 MB" for SGLang: corrected.)
   - Ratio-2 pair state: request-scoped fp32 ring, 8 rows x 4096 B x 3 source layers = 98 KB [2H from S/srt/mem_cache/deepseek_v4_memory_pool.py:71-81,
     1707-1726, 1956-1971; deepseek_v4_compress_state.py:159]. Shipped as `DSV4_REQUEST_STATE` [FH: static_kv_storage.py:1046-1056].
   - Totals at the decode reference context 173k [FH: TOP4 §5]: SGLang V4 ~282 MB + 6-13 MB; SGLang V41 ~154 MB + SWA;
     vLLM ~251 MB + 3.5 MB [2H]. Whether transfer bytes/time limit PD-A is [OPEN] (needs per-request MoRI transfer timing at c256).

5. **Capacity and memory per rank, first-hand.**
   - vLLM (TP1 DP2 each leg): weights `Model loading took 150.82 GiB`; `Available KV cache memory` P 77.83 GiB / D 82.97 GiB;
     `GPU KV cache size` P 38,199,294 / D 40,722,895 tokens [FH: VLP, VLD]. Effective 2,188 B per counted token on both [2H: 77.83 GiB / 38.2M].
     vLLM decode runs ~223 req/rank x 173k = 38.6M tokens, i.e. near its logged capacity [2H from TOP4 §5 + VLD].
   - SGLang (TP4 DPA4 EP4): target weights 83.91 GB, draft 2.18 GB; target KV pool 146.95 GiB, draft pool 7.89 GiB; full tokens
     27.2M (P) / 27.7M (D) per rank; `max_running_requests=64` per rank on both [FH: PDA_P, PDA_D "Load weight end", "Memory pool end",
     "max_total_num_tokens"].

6. **Prefill MoE precision**: vLLM P uses a4w4 (`VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1`, llying's R4 lever) [FH: RB prefill env];
   SGLang V4.1 routed experts run aiter `fused_moe` with MXFP8 activations x FP4 weights (A8W4) in both phases
   [FH: S/srt/models/deepseek_v4.py:3270-3272; S/srt/layers/moe/moe_runner/aiter.py:316-326]. `grep -i a4w4` over S/srt and
   S/kernels finds only the Muse model and a generic aiter SiTU env (`environ.py:2320-2327`, `quantization/mxfp4.py:154-160`), no
   DSv4 switch [FH].

---

## 1. Component map

DSv4.1-Flash has **no C4 / C128 layers**: `compress_ratios` = 0 (layers 0, 1 and DSpark 40-42), 2 (2-19), 1 (20-39);
`kv_source_layer_ids=[2,8,14,20]`, `index_source_layer_ids=[2,8,14,20,24,28,32,36]`, candidate source 20 (2048 blocks x 8),
`engram_layer_ids=[1,14]`, `hc_mult 4`, 384 experts top-6 + 1 shared, `expert_dtype fp4`, dense fp8 block [32,32] ue8m0
[FH: /perf_apps/chaox/models/DeepSeek-V4.1-Flash/config.json, read with python]. SGLang's C4/C128 pools are built only for
ratios present in the model [FH: deepseek_v4_memory_pool.py:1129-1153 (`if ratio in model_ratios`, line 1151)]; the `c4=`/`c128=` numbers in
the pool log are configurator values for absent pools [FH: PDA_P `c4_state=0, c128_state=0`].

### 1.1 Caches, layouts, bytes, P->D

| Cache | Owner layers | SGLang 6be0d75 HIP, PD-A config | vLLM llying | P->D |
|---|---|---|---|---|
| SWA KV, window 128 | all 40 + 3 DSpark | Paged pool (`storage=paged` target and draft [FH: PDA_P]), V4 585 B/slot/layer, page 256, sized by cap mode incl. 12288 tails: 4.83M slots, 105.2 GiB target + 7.9 GiB draft [FH: memory_pool.py:1298-1311; pool_configurator.py:1497-1519; 2H bytes]. Encoder replay (request-window SWA) is rejected for "DP attention on ROCm" and "PD prefill on ROCm" [FH: deepseek_v4_hook.py:397-405] | `DeepseekV4SWACache`, block 32, plain fp8 512 B rows (fp8_e4m3) [FH: attention.py:648-668, 1244-1249] | SGLang: 1-2 pages of 256 x 43 layers, 6.4-12.9 MB; vLLM: 5 blocks of 32 x 43, 3.5 MB (finding 4) |
| Compressed KV, ratio 2 | written by 2, 8, 14; 3-7, 9-13, 15-19 reuse | one pool, `layer_num=3`, size full/2, page 128, V4 585 B (V41_FP4 288 B under `v41`) [FH: memory_pool.py:1765-1790, 185-206] | `FullAttentionManager` on kv-source layers only, plain 512 B [FH: attention.py:1295-1321] | all prompt pages (both) |
| Compressed KV, ratio 1 | written by 20 (from H_20); 21-39 reuse | `layer_num=1`, size full, page 256 [FH: same] | same as above | all prompt pages |
| Indexer K, MXFP4 128-d | 2, 8, 14 (r2), 20 (r1); 24/28/32/36 re-score 20's K | `force_fp4=True` 68 B; page 64 (`DSV41_INDEX_PAGE_SIZE`), ratio-1 pool in row-group page-8 layout when `SGLANG_HIP_DSV41_INDEX_K_PAGE8=1` (set in our env) and aiter has #6145 [FH: memory_pool.py:542-552, 1801-1831; s3_pd_lib.sh:77] | `indexer_kv_dtype: mxfp4` -> 68 B [FH: attention.py:185-193; RB] | yes, per full page (`index_pages_per_full_page`) [FH: memory_pool.py:1445-1468] |
| Ratio-2 open-pair state | 2, 8, 14 | request-scoped fp32 ring, 8 rows under DSpark (6 draft tokens) [FH: memory_pool.py:71-81, 1956-1971] | compressor state cache [2H: MA §3.2] | SGLang `DSV4_REQUEST_STATE` ~98 KB [2H] |
| Ratio-1 compressor | 20 | no state [FH: memory_pool.py:1982-1983 (`ratio in (0, 1): continue`)] | no state [2H] | none |
| Candidate blocks (layer 20 -> 24..39) | 20 | per-batch scratch in the HIP indexer [FH: S/srt/layers/attention/dsv4/low_ratio_backend_hip.py:23-52] | per-batch scratch [2H] | none |
| mHC residual (4 x 5120) | every layer | activations only; no pool entry [FH: no mHC buffer in `get_contiguous_buf_infos` / `get_state_buf_infos`, memory_pool.py:1402-1726] | same [2H] | none |
| Engram n-gram history | 1, 14 | rebuilt from token rows; no disaggregation code touches engram [FH: grep "engram" in S/srt/disaggregation: none] | rebuilt [2H] | none |
| DSpark draft KV | 3 draft layers, SWA only | separate paged SWA pool, same slot count as target SWA [FH: PDA_P second "Initialize DeepSeekV4TokenToKVPool ... c4_size=0"] | 3 `DEEPSEEK_SPARSE_SWA` layers `model.layers.[0-2]` [FH: VLP] | SGLang: second SWA entry [FH: utils.py:1905-1907] |

### 1.2 Kernels per component and phase (gfx950)

| Component | SGLang 6be0d75 (PD-A env) | vLLM llying | Notes |
|---|---|---|---|
| Attention backend | `attention_backend: dsv4` -> `DeepseekV4HipRadixBackend` on HIP [FH: S/srt/layers/attention/attention_registry.py:209-230; PDA_P]; `dsv4_attn_backend: flashmla` (CUDA default name; `flashmla_mega` needs SM100) [FH: deepseek_v4_hook.py:54-69] | `DEEPSEEK_SPARSE_SWA` for 40 + 3 layers [FH: VLP] | |
| Sparse MLA decode / verify | `aiter_sparse` (default on gfx950) -> `swapab_attention` for small batches with V4 layout, else aiter gluon sparse via `flash_mla_with_kvcache_entrypoint` [FH: hip_flash_mla.py:174-186; deepseek_v4_backend_hip_radix.py:3404-3466] | aiter Triton `_sparse_mla_fp8` (`VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA=True`) [FH: RB env; V/.../amd/rocm.py:95-98, 1524-1558; TOP4 §2: 4.1-4.8% of decode step] | SGLang share [OPEN] (no SGLang trace exists) |
| Sparse attention prefill | OPUS sparse prefill (`SGLANG_OPT_HIP_OPUS_SPARSE_PREFILL=true` in our env, default False) for >= 1024 query rows, bounded workspace [FH: environ.py:2077-2080; hip_radix.py:151-160, 3106-3135, 3326]; `SGLANG_OPT_FLASHMLA_SPARSE_PREFILL` forced off on HIP [FH: deepseek_v4_hook.py:150-158; PDA_P] | `_forward_prefill_aiter` -> same aiter Triton sparse MLA [FH: amd/rocm.py:1261-1277, 1475-1558] | |
| Indexer (32 x 128 MXFP4, top-512; L20 candidates) | HIP low-ratio indexer: FlyDSL/aiter FP4 paged MQA logits (row-group default on HIP), candidate-block top-k, `topk_transform_paged_hip` [FH: low_ratio_backend_hip.py:1-90; environ.py:2086-2092] | `_pa_mqa_logits_mxfp4_kernel` + `radix_topk_one_block_decode_mixed_k512/k2048` [FH: TOP4 §3] | vLLM ~5% of decode step [FH: TOP4] |
| Dense FP8 linears (wq_a/wkv fused, wq_b, wo_a, wo_b, shared expert) | `--fp8-gemm-backend aiter`; `SGLANG_DSV4_DENSE_MXSCALE` default False [FH: environ.py:2003-2010; PDA_P cmd]. v1 reported `SGLANG_OPT_HIP_FLYDSL_MXFP8` has no reader in S (not re-checked) | `RocmDotScaledMxfp8LinearKernel` for 250 linears [FH: VLP]; mxfp8 block-32 family 12% of decode step [FH: TOP4] | route per shape in SGLang [OPEN] |
| Routed MoE | aiter `fused_moe` A8W4 both phases; EP4 under DPA, a2a `none`, gather-v + reduce-scatter env [FH: deepseek_v4.py:3256-3272; aiter.py:316-326; s3_pd_lib.sh:76] | P a4w4, D `mfma_moe1_silu_mul_afp8_wfp4` + `gemm2_a4w4`; MoE TP over DP2 with NCCL AG+RS (24% of decode step) [FH: RB; TOP4 §2-3] | finding 6 |
| mHC | `deepseek_v4_mhc.py` (HcState / mix_stats, stats stream), kernels `kernels/ops/layernorm/mhc_*`, HIP all-reduce+mHC `kernels/ops/communication/all_reduce_mhc_hip.py` [FH: S/srt/models/deepseek_v4_mhc.py:124-361; file list] | `mega_mhc`, mhc_pre/post (kf-optimised) [FH: TOP4 §2] | vLLM ~4% of decode step |
| Engram (tables 2 x ~94 GiB) | `placement=cpu, replication=per_node`, `lookup auto -> all_reduce` [FH: PDA_P "Engram lookup auto -> all_reduce"; S/srt/layers/engram.py:981-1013]; host table "96681 MiB resident, 0 MiB in huge pages ... expect ~10x slower lookups" on the openai node [FH: PDA_P] | `cpu_offload=True`, pinned host shared across DP via /dev/shm, `use_thp=False` [FH: VLP "Engram table offloaded ... 94.42 GiB"; "Resolved Engram configuration"]; in-place lookup 4.5-6.2 ms/step vs 0.23 ms isolated [FH: TOP4 §4] | Whether SGLang's all_reduce lookup issues a TP all-reduce per engram layer under per_node tables (S/srt/layers/engram.py:1285-1303) [OPEN] |
| DSpark (block 5, 3 draft layers, 128 experts top-3) | `DeepseekV4ForCausalLMDSpark`, gamma 5, verify 6 tokens, simulated acceptance 3.51 match-expected [FH: S/srt/models/deepseek_v4_dspark.py:670; PDA_P "Initialized DSpark draft runner"; s3_pd_lib.sh:77-78]; DSpark PD requires static verify + Mooncake/NIXL/MoRI + DCP 1 [FH: deepseek_v4_hook.py:435-465] | `dspark`, 5 tokens, D synthetic 3.51 [FH: RB] | same benchmark convention |
| Unified KV (`unified_kv_triton`, used by IX's DSv4 AMD disagg recipe) | rejected for V4.1 ("DeepSeek-V4.1 does not support the unified KV layout yet") [FH: deepseek_v4_hook.py:416-433; notes/ix/dsv4_sgl_disagg/disagg-umbp-dspark.yaml:103] | n/a | not a lever for V4.1 |

### 1.3 Capacity table (per rank)

| item | SGLang PD-A P | SGLang PD-A D | vLLM P | vLLM D |
|---|---|---|---|---|
| parallel | TP4 DPA4 EP4 | TP4 DPA4 EP4 | TP1 DP2 | TP1 DP2 |
| weights (target) | 83.91 GB | 83.91 GB | 150.82 GiB | 150.82 GiB |
| KV memory | 146.95 GiB target + 7.89 GiB draft | same | 77.83 GiB | 82.97 GiB |
| global-KV token capacity | 27.2M | 27.7M | 38.2M (vLLM "GPU KV cache size") | 40.7M |
| SWA share of KV memory | 72% (tails 12288) | 72% (tails 12288, radix off) | bounded per request | bounded per request |
| decoder bounded replay | off | off | on | on |
| prefix cache | radix on, no HiCache | off | on + UMBP host tier 449 GB | off |
Sources: PDA_P/PDA_D, VLP/VLD [FH]; mem fraction 0.85 (SGLang) vs GMU 0.95 (vLLM) [FH: cmd.txt; RB].

---

## 2. Levers from this lens (none measured)

| # | lever | evidence | measurement that decides it |
|---|---|---|---|
| L1 | `--enable-decoder-swa-bounded-replay` on PD prefill (and decode) | finding 1 | PD smoke token-identical vs colocated; then P-only uncached prefill tok/s with/without |
| L2 | D: `--swa-prefix-tails 0` | finding 2 (110 GiB/rank of unusable tails on D) | D startup log `max_total_num_tokens`, then D at higher running batch (vLLM D runs ~223 req/rank) |
| L3 | P: size tails vs compressed capacity (or HiCache / host tier) | finding 2, 5 | P prefix-hit rate and recomputed tokens vs tails |
| L4 | `SGLANG_DSV4_KV_LAYOUT=v41` on both roles (890 vs 1632.5 B/token) | finding 3 | PD + DSpark smoke, accuracy check, decode step time A/B (fast path is V4-gated) |
| L5 | a4w4 prefill MoE for DSv4.1 in SGLang | finding 6 | P-only throughput A/B after a port |

## 3. Open questions
1. Does decoder bounded replay run correctly in SGLang PD on ROCm (MoRI, DSpark, DPA4)? -> smoke with the flag on both roles.
2. P-side time split (MoE / attention / indexer / dense / comm / engram) for SGLang PD-A -> torch profile of P and D; none exists.
3. With tails 0 on D, how many full tokens does the configurator allocate? -> D startup log.
4. V41 layout on HIP with MoRI + DSpark draft pools: supported, accurate, faster? -> smoke + A/B.
5. Per-request transfer time vs bytes (MoRI, c256) -> transfer timing counters/logs.
6. SGLang engram `all_reduce` lookup with per_node host table: is a TP all-reduce issued per engram layer under DPA? -> code read of
   `_owned_rows` for per_node, or a profile.
7. vLLM's 2,188 B per counted token vs 1450 B global: how the hybrid manager counts SWA/state bytes in "GPU KV cache size" -> read
   V/vllm/v1/core/kv_cache_utils.py near the size computation.
