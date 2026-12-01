# MAP: DSv4 KV-cache read/write sites, SGLang 6be0d75 vs vLLM fp8_e4m3 (DSv4.1-Flash, MI355X) - 2026-11-30

Read-only map phase (no code changed, nothing run). Tags: [FH] = line read by me; [2H] = from an earlier note or inference.
Paths: SG = sglang 6be0d75ae `python/sglang/` (copies of the read files: `kvfmt/src6be/`, same line numbers, name = path with `/`->`_`);
VL = `yihou/dsv41_vllm_pd_20261119/source/vllm` (7a62ca0). P4/P5 = `research/q20261130/attn{,_p5}/README.md`.

## 0. Headline
1. **An existing SGLang option already produces vLLM's bytes, but only behind the trtllm (NVIDIA) gate.**
   `DeepSeekV4UniformFP8KVPool` (SG srt/mem_cache/deepseek_v4_memory_pool.py:399-456) = per token 448 NoPE + 64 RoPE
   contiguous e4m3, unit (external) scale, page stride `page_size*512` with no pad. vLLM `--kv-cache-dtype fp8_e4m3` =
   `[num_blocks, block_size, 512]` float8_e4m3fn rows (VL csrc/fused_deepseek_v4_qnorm_rope_kv_insert_kernel.cu:1302-1350
   checks), scale buffers registered as `torch.ones(1)` (VL vllm/models/deepseek_v4/amd/rocm.py:165-181), RoPE inside the row
   (rope dims 448..511; kernel NOPE_DIM 448, :97-99). Row bytes therefore match [FH code read]; not yet checked byte-for-byte
   on a GPU (rounding differs: vLLM saturates fp32 -> e4m3 at +-448 (.cu:129); SGLang's Triton store rounds to bf16 first
   then casts (SG kernels/ops/attention/dsv4/kv_norm_rope_store.py:47-53), the pool's index_put store uses torch `.to(e4m3)`
   (memory_pool.py:452-456) - saturation behaviour of those two not verified).
   Gate: `self.uniform_fp8 = (not unified_kv) and dsv4_attn_backend == "trtllm"` (memory_pool.py:1110-1112);
   `select_dsv4_kv_layout` returns V4 for trtllm (:216-220); trtllm backend asserts the pool (deepseek_v4_trtllm_backend.py:163).
   Other selectable layouts are NOT vLLM-compatible: V4 default (584 B: 448 e4m3 + 64 bf16 + 7 ue8m0 + pad, :311-350), V41
   (512 e4m3 + 16 ue8m0 per token, block-split; HIP only with aiter_sparse, :224-241), unified_kv(+FP8) (bf16 rows, or fp8 nope
   + E8M0 tile scales + separate rope pool; unified_kv_gate.py:12-35, pool_configurator.py:218-245).
2. So the work is: open the uniform_fp8 path on the HIP radix backend (new env), point the HIP writers that hard-code V4 at the
   existing uniform writers, and make the HIP readers consume 512-B unit-scale rows in place with the vendored vLLM
   `_sparse_mla_fp8` (P4 `p4_vsmla/driver.py`, already takes `kv_scale=1` per-tensor e4m3 rows).
3. PD transfer and HiCache are page-byte copies that do not interpret the layout (sections 2.6/2.7); expected change there is
   small. Decode (D) has the most new code: every decode reader is V4/V41-only today.

## 1. Settings that matter [FH]
- envs (SG srt/environ.py): SGLANG_DSV4_KV_LAYOUT "v4" (:1993), SGLANG_DSV4_COMPRESSED_KV_LAYOUT "auto" (:1996),
  SGLANG_DSV4_UNIFIED_KV_FP8 False (:2002), SGLANG_HACK_FLASHMLA_BACKEND "auto" (:1184), SGLANG_OPT_USE_ONLINE_COMPRESS False
  (:2069), SGLANG_OPT_HIP_OPUS_SPARSE_PREFILL False (:2080; our containers set it true, attn_p5/results/docker_run_p5.sh).
- HIP backend = `DeepseekV4HipRadixBackend` (attention_registry.py:224-230); it borrows the CUDA backend's ratio-1/2 code
  unbound (deepseek_v4_backend_hip_radix.py:888-903).
- Request window (encoder replay) is off on HIP (memory_pool.py:150 `... and not _is_hip`), so SWA lives in `swa_kv_pool`.

## 2. Site table: SGLang writer/reader -> vLLM counterpart -> existing SGLang uniform support

### 2.1 Pool construction and sizing
| site (SG) | today (HIP) | vLLM counterpart | uniform_fp8 support in 6be0d75 |
|---|---|---|---|
| gate `uniform_fp8` memory_pool.py:1110-1117 | False (backend != trtllm) | `kv_cache_dtype=fp8_e4m3` -> `_plain_fp8_kv` (VL deepseek_v41/amd/rocm.py:627-629); dtype resolve deepseek_v41/attention.py:240-267 | exists, trtllm-only -> **needs a HIP gate** |
| SWA pool class memory_pool.py:1293-1310 | `DeepSeekV4SingleKVPool` V4 | `DeepseekV4SWACache` block 32 x 512 fp8 (kvcmp/vllm.md:83, [2H]) | exists (`kv_pool_cls = DeepSeekV4UniformFP8KVPool` :1300, asserts kv dtype float8_e4m3fn :1296-1299) |
| compressed pools memory_pool.py:1759-1777 | same `kv_pool_cls` per ratio | `MLAAttentionSpec(head 512, fp8_e4m3, block 128)` (kvcmp/vllm.md:78, [2H]) | exists (same cls; hisparse c4 asserts not uniform :1763) |
| indexer pools `_make_indexer_pool` | own fp8/fp4 layout | own indexer cache | untouched in both engines |
| bytes/token sizing pool_configurator.py:1234-1238, 1522-1526, 1579-1582 | 584 B, 576-aligned pages | 512 B, alignment 512 | `kv_bytes = attn_head_dim` and no page pad only `if dsv4_attn_backend == "trtllm"` -> **extend 3 gates** |
| `get_bytes_per_token`/`create_buffer` memory_pool.py:403-427 | - | - | exists (512 B, fp8 tensor `[pages, page_size*512]`) |
| PD layout string `pd_kv_layout` memory_pool.py:1878-1886 | "v4,c1:v4,..." | (vLLM D/P share the cache dtype) | exists ("uniform_fp8") |

### 2.2 SWA (main) cache writes
| site (SG) | today | vLLM | uniform support |
|---|---|---|---|
| model HIP fused q/kv norm+RoPE+store `fused_qk_norm_rope_swa_store` models/deepseek_v4.py:2218-2244 (multi-stream HIP) and :2425-2448 (`_forward_prepare`), enabled by `use_fused_qk_norm_rope` :1539 | writes V4 rows into `get_swa_raw_buffer` | `fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert` (VL deepseek_v41/attention.py:1265-1280; decode) and `fused_deepseek_v4_kv_rope_insert(..., fp8_scale)` (:826-837, :1183-1194) | **none** - must be bypassed (turn `use_fused_qk_norm_rope` off when uniform) or taught a 512-B e4m3 branch |
| non-fused store `_compute_kv_to_cache` models/deepseek_v4.py:1853-1895 -> `set_swa_key_buffer_radix_fused_norm_rope` memory_pool.py:2389-2420 | V4 `fused_k_norm_rope_flashmla` | same as above | exists: `if self.uniform_fp8:` -> `fused_k_norm_rope_uniform_fp8` (Triton) :2401-2412 |
| backend `store_cache` deepseek_v4_backend_hip_radix.py:3096-3104 -> `set_swa_key_buffer_radix_fused` memory_pool.py:2374-2387 (used with SGLANG_DSV4_USE_BF16_KV_QUANT_SOURCE :1868-1877, CP, verify `save_kv_cache=kv is not None` :2946) | `fused_store_cache(layout=V4)` -> triton V4 on HIP (kernels/ops/attention/dsv4/attn.py:97-102) | same | **none** - needs `if uniform_fp8: swa_kv_pool.set_key_buffer_fused(...)` (that pool method exists :441-456) |
| q buffer for uniform: models/deepseek_v4.py:2783-2795 (`is_dsv41 and not q_head_norm and uniform_fp8` -> fp8 `q_out`) | n/a | vLLM also emits unit-scale fp8 q (attention.py:1266) | exists, but hands fp8 q to the backend: P4 driver currently takes bf16 q -> either skip this branch on HIP or pass q_scale=1 fp8 q |

### 2.3 Compressed-cache writes
| site (SG) | today | vLLM | uniform support |
|---|---|---|---|
| c4/c128 core compressor `forward_unified` layers/attention/dsv4/compressor_v2.py:175-190 | fused compress epilogue V4 (:219-260, :353-357) | `rope_quant_insert(..., fp8_scale)` (VL deepseek_v41/compressor.py:445-462) | exists: `if uniform_fp8 and not is_in_indexer` -> `forward_compress_uniform_fp8` (compressor_trtllm.py:42-120; unfused compress + Triton norm/RoPE + index_put); asserts no online C128 (:63-66) |
| c1/c2 low-ratio fused decode/prefill `_low_ratio_compress_fused` deepseek_v4_backend.py:3800-3900 | JIT `c1_decode_norm_rope_store` / `c2_prefill_norm_rope_store` with layout V4 | same rope_quant_insert | layout arg already `KVLayout.UNIFORM_FP8 if pool.uniform_fp8` (:3831-3836); whether the JIT module instantiates UNIFORM_FP8 on HIP: **not verified** |
| c1/c2 unfused `_low_ratio_write_group` deepseek_v4_backend.py:4000-4036 | `_rope_fq4` latent -> `set_extra_key_buffer_fused` | same | exists (pool `set_key_buffer_fused` = unit-scale index_put) |
| indexer K writes (`set_index_k_fused/fp4`, `store_index_k_split`) | indexer pools | own | not KV-format related |

### 2.4 Reads, prefill (P)
| site (SG) | today | vLLM | uniform support |
|---|---|---|---|
| OPUS / P3 / P4 / P5 prefill `_forward_prefill_opus` hip_radix.py:3168-3224 + `_opus_compressed_inputs` :3226-3264 (ratios 0,1,2; DSv4.1-Flash = 18 r2 + 2 r0 layers per forward, P4 README) | `dequantize_k_cache_paged_dsv4` of SWA rows and of the top-k compressed history into bf16 workspaces (:3197-3203, :3246-3252); P4 then casts both into ONE fresh e4m3 buffer (p5 overlay :3236-3240) | `_plain_fp8_sparse_mla` reads SWA cache and compressed cache **in place**, unit scale (VL deepseek_v4/amd/rocm.py:184-215; deepseek_v41/amd/rocm.py:1540-1553) | dequant has no UNIFORM branch (dequant_k_cache.py:49-53 routes non-V4 to the v41 kernel, which asserts V41/V41_FP4 :115) -> **new code**: pass `kv_buffer.view(-1,1,512)` + global row ids (`swa_token_ids[csr]`, `flat_token_ids[csr]`) to the P4 driver; ADDR64 needed for compressed buffers > 2^31 B (vLLM launches ADDR64=1, P5 README sec. 6) |
| generic sparse read `_forward_attention` -> `flash_mla_with_kvcache_entrypoint` hip_radix.py:3336-3471 (late-layer tail rows: 20 x 38 us `_sparse_mla ... FP8_DSV4_MLA`, P4/P5 README; any c4/c128 layer) | `aiter_sparse_decode_fwd` (hip_flash_mla.py:56-152): V41 -> `compact_attention_hip`, else `pa_decode_sparse` on V4 rows | same `_sparse_mla_fp8` | view reshape already uses `kv_cache_total_dim` (:3355-3375) and `get_swa_key_bytes_per_token` has a uniform branch (memory_pool.py:2221-2227), but **no HIP kernel reads 512-B unit-scale rows** -> route to P4 driver (CSR from the folded -1-padded index lists) |
| swapab decode fast path hip_radix.py:3402-3432 | gated on `shape[-1] == V4.bytes_per_token` | - | auto-skips for 512-B rows (gate) |

### 2.5 Reads/writes, decode (D) only
| site | today | vLLM | uniform support |
|---|---|---|---|
| decode / target-verify / draft-extend attention (same `_forward_attention` path, swapab or pa_decode_sparse) | V4 only | `_forward_decode` -> `_aiter_sparse_mla` with ragged indices, same kernel (VL deepseek_v41/amd/rocm.py:1214-1229) | **new code** (as 2.4 row 2) + cuda-graph capture of the Gluon kernel (not verified) + MTP draft worker pools (3 draft SWA layers) |
| decode SWA store (fused qk-norm-rope) and c1/c4/c128 decode stores | as 2.2 / 2.3 | as 2.2 / 2.3 | as 2.2 / 2.3 (online C128 unsupported by the uniform compressor) |
| cuda-graph buffers: `UnifiedKvMetadata`/`DSV4AttnMetadata` index buffers, `init_cuda_graph_state` hip_radix.py:2470-2495; fp8 asm decode plan :2539 | index tensors only, layout-free; pool pointers captured by address | vLLM graphs | layout-free except the kernel choice |

### 2.6 PD transfer (Mooncake) [FH]
| site | behaviour | uniform |
|---|---|---|
| `get_contiguous_buf_infos` memory_pool.py:1402-1500 / `get_state_buf_infos` :1671-1700 | registers each per-layer 2D page buffer, `item_len = buf[0].nbytes` (SWA as state, page-sized) | layout-agnostic; uniform pool is 2D fp8 `[pages, page_size*512]` -> works unchanged (expected; not run) |
| layout handshake prefill.py:367 / decode.py:839 `kv_args.kv_layout = get_pd_kv_layout(pool)`; check common/conn.py:1475-1484 | P and D must report the same string | exists ("uniform_fp8"); both roles must enable the new env |
| item-len match mooncake/conn.py:958-1000 | P/D item lens must match | follows from same page_size and layout |

### 2.7 HiCache host pool (P) [FH]
| site | behaviour | uniform |
|---|---|---|
| host pools from `paged_buffer_info` hybrid_pool_assembler.py:871-930 (`item_bytes=page_bytes`) | page-row copies (`transfer_kv_all_layer_mla`, memory_pool_host.py:535-560) | layout-agnostic for whole pages |
| `_dsv4_region_page_aligned_only` hybrid_pool_assembler.py:579-582 | token-granular copy only for "v4"/"index_fused"/"pa_nd" | uniform -> page_aligned_only=True -> a non-page-multiple backup/load raises (memory_pool_host.py:516, :635). Whether such transfers happen in our P config: not checked. Fix if needed is small (a token = one contiguous 512-B range). |
| L3 storage keys hicache_storage.py:882 "TODO: include KV dtype and stored layout in keys" | keys carry no layout | only matters with an L3 backend holding V4 pages |

## 3. Change-set estimate (lines are [2H] guesses, not measured)
Minimal, P prefill-only in-process (tool2 prefill, extend, no graph capture):
| # | change | where | size |
|---|---|---|---|
| A1 | env `SGLANG_DSV4_VLLM_KV=1`: `uniform_fp8` True on HIP radix (no unified_kv), require `--kv-cache-dtype fp8_e4m3` (must map to OCP float8_e4m3fn on gfx950 - not verified) | memory_pool.py:1110-1117 | ~5 |
| A2 | sizing gates 512 B/no pad | pool_configurator.py:1234, 1525, 1581 | ~3 |
| A3 | SWA store: disable `use_fused_qk_norm_rope` under uniform (falls to existing Triton uniform store) or add uniform arm; `set_swa_key_buffer_radix_fused` uniform arm | models/deepseek_v4.py:1539; memory_pool.py:2374 | ~10 |
| A4 | q dtype: keep bf16 q on HIP (skip :2783-2795 branch) or feed fp8 q with q_scale=1 to the driver | models/deepseek_v4.py:2783 | ~3 |
| A5 | compressed stores: c4/c128 existing; c1/c2 JIT UNIFORM_FP8 on HIP - verify, else use the unfused `_low_ratio_write_group` arm | deepseek_v4_backend.py:3831 | 0-20 |
| A6 | prefill read in place: drop dequant+cast, P4 driver on pool views with global row ids (SWA + compressed), ADDR64 | hip_radix `_forward_prefill_opus`/`_opus_compressed_inputs` (+ P5 overlay) | ~40-60 |
| A7 | late-tail / non-OPUS read: route 512-B rows to the P4 driver (indices -> CSR) | hip_radix.py:3434-3471 | ~30 |
| A8 | op check vs P5 path + fp32 ref; deterministic prompts / needle via infer_engine | research kvfmt/ | test code |
Additional for D decode + PD + HiCache:
| B1 | decode/verify/draft-extend reads on the P4 driver (CSR from fixed-width lists), MTP draft pools, cuda-graph capture of the Gluon kernel | hip_radix.py:3402-3471, hip_flash_mla.py | ~60-100 + graph validation |
| B2 | decode stores: SWA fused decode store arm; online C128 must stay off (uniform compressor asserts) | models/deepseek_v4.py; compressor_v2 | ~10 |
| B3 | PD: enable env on P and D; no transfer code expected (page bytes, layout string check exists) | prefill.py:367, decode.py:839 | 0 |
| B4 | HiCache: allow token-granular 512-B copies if unaligned transfers occur; L3 key layout tag if L3 is used | memory_pool_host.py:516/635; hybrid_pool_assembler.py:579 | 0-20 |

## 4. Open items (not verified)
- byte-for-byte equality of a SGLang uniform row vs vLLM's insert for the same bf16 kv (saturation, bf16 pre-rounding, RoPE pair
  convention: SGLang Triton uses interleaved pairs 448+2i/449+2i, kv_norm_rope_store.py:30-46; vLLM cos||sin cache, .cu:26-27).
- whether `--kv-cache-dtype fp8_e4m3` in this SGLang image yields float8_e4m3fn (not fnuz) on gfx950.
- whether the c1/c2 JIT store and the torch index_put store compile/run on HIP for UNIFORM_FP8.
- whether the vendored `_sparse_mla_fp8` is graph-capturable and handles -1 padded index lists (needed for D).
- capacity effect: 584 -> 512 B per token per layer (-12.3% of main+compressed KV bytes) - arithmetic only.
