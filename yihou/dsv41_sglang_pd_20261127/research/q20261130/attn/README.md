# P4: vLLM's gfx950 fp8 sparse-MLA prefill kernel in SGLang (DSv4.1-Flash, MI355X) - 2026-11-30

Result [FH, one run each, n04-29 GPUs 0,1]: tool2 prefill ISL 16,384/rank (EP1 nofuse a4w4, TP2 DPA2), P3 -> P4:
TTFT 371.5 -> 350.1 ms (-21.4 ms, -5.8%); `attn.<rest>` 65.35 -> 41.73 ms (-23.6 ms). Prefill sparse-attention kernel
time per forward 46.8 ms (18 x 2,501 + 2 x 899 us) -> 23.4 ms (20 x 1,172 us); vLLM reference 21.1 ms (20 x 1,057 us).
Op error vs an fp32 reference is at parity with P3 (both fp8: rel-Frobenius ~4.2%; OPUS bf16 0.19%).

## 1. vLLM call chain [FH, code read: vLLM source 7a62ca066 at dsv41_vllm_pd_20261119/source/vllm, aiter in the image]
- Env: `VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA=True` (presets dsv41.env) -> `rocm_aiter_ops.is_triton_sparse_mla_enabled()`
  (`vllm/_aiter_ops.py:2708`, needs AITER on + gfx950) -> `_aiter_sparse_mla_enabled()` (`models/deepseek_v41/amd/rocm.py:95`;
  off with a foreign KV writer / KV connector). llying's preset runs `--kv-cache-dtype fp8_e4m3` -> `self._plain_fp8_kv`
  (rocm.py:627) + unit q/kv scales `_register_plain_fp8_kv_scales` (`models/deepseek_v4/amd/rocm.py:165`).
- `forward_mqa` (rocm.py:1001) -> `_forward_prefill` (1261) -> `_forward_prefill_aiter` (1475; SWA ragged indices + compressed
  top-k ragged indices via `_prefill_topk_ragged`, global slot ids, no padding) -> `_aiter_sparse_mla` (1524) ->
  `_plain_fp8_sparse_mla` (`deepseek_v4/amd/rocm.py:184`) -> `rocm_aiter_ops.triton_sparse_mla_fwd` (`_aiter_ops.py:4059`; FlyDSL
  sparse MLA only if VLLM_ROCM_USE_AITER_FLYDSL_SPARSE_MLA, which is off) -> `aiter.ops.triton.attention.sparse_mla.sparse_mla_fwd`
  (aiter 0.1.29) -> branch `arch==gfx950 and fmt=="fp8_scalar" and fp8_dots and not has_invalid and kv_lora_rank==512 and
  qk_rope_head_dim in (0,64) and heads in (8..128)` -> `_sparse_mla_fwd_gfx950_fp8` -> Gluon kernel `_sparse_mla_fp8`
  (`aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla_fp8.py`).
- Arguments vLLM passes: q = fp8 e4m3 [T, 64, 512] with unit q_scale (written by `_C::fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert`,
  `deepseek_v41/attention.py:1265`); kv_buffer = paged SWA cache (main list), extra_kv = paged compressed cache (extra list), both
  per-tensor e4m3 rows of 512 B (RoPE inside the row, `qk_rope_head_dim=0`), one kv scale (=1); `has_invalid=False`; attn_sink [H];
  `dot_precision="fp8"`; prefill also passes `inv_rope_positions` + `cos_sin_cache` and `out_mxfp8` (inverse RoPE + MXFP8 quant of
  the output run in the kernel's store epilogue).
- Kernel-name parameters [FH, driver + kernel source]: `BLOCK_H` heads per program (64 when C x H/64 >= #CUs, `_fp8_plan`);
  `ROPE_TAIL` = row bytes after the 512 latent bytes (0 = rope inside the row); `LAZY_LOG2=8` = a score may exceed the running max
  by up to 2^8 before the max (and the accumulator rescale) moves, P is scaled into e4m3 range with that headroom; `ADDR64` = 64-bit
  gather offsets when a cache view is >= 2 GiB (vLLM 1, SGLang workspace 0); `HEAD_BLOCKS` = H / BLOCK_H programs per row, scheduled
  back to back on one XCD. Both caches in one allocation + one scale -> one index loop from the lower base (`_fp8_paged_map` maps slot
  -> row via row0 / page stride / log2 block); otherwise a two-loop variant. bf16 q is quantized in-kernel per head (amax/448).
- SGLang image aiter (0.1.26.dev144+g285579b62, /sgl-workspace/aiter) has `sparse_mla.py` but NOT `sparse_mla_fp8.py` nor the gfx950
  fp8 branch [FH, grep in yihou-inproc-sgl-p3]; P3 therefore runs the generic `_sparse_mla ... MAIN_FMT_FP8_SCALAR` kernel.
  Triton is 3.8.0 in both images; the vendored Gluon kernel compiles and runs in the SGLang image [FH].

## 2. Files (local `overlays/p4_vllm_smla/`, node `/data/yihou/moefix_20261130/attn/p4_vllm_smla/`)
| file | md5 | what |
|---|---|---|
| deepseek_v4_backend_hip_radix.py | 9d5ba336 | P3 overlay (687f8eb5) + `_p4_vllm_sparse_prefill`, env-gated |
| p4_vs_p3.diff | d3184c04 | diff vs the P3 overlay (76 lines) |
| p4_vsmla/driver.py | 7334741a | verbatim aiter 0.1.29 host driver subset (`_fp8_plan`, `_fp8_paged_map`, `_sparse_mla_fwd_gfx950_fp8`, `_mla_num_splits`, `_check_out`, `_launch_splits`, `_check_epilogue`) + new `sparse_mla_fp8_fwd()` |
| p4_vsmla/sparse_mla_fp8_gluon.py | 3cdda146 | verbatim `sparse_mla_fp8.py` (orig md5 9224a367), one import re-pointed |
| p4_vsmla/sparse_mla_gluon.py | 9d2cad75 | verbatim vLLM-image gluon `sparse_mla.py` (orig ded70b32; `_epilogue_store`, `_sparse_mla_reduce`) |
Licence headers (MIT, AMD) kept; source wheel `amd_aiter-0.1.29` (sha256 6c0a638d...) of image infera-vllm-dsv41:0007cd8087f1-nightly-9c1d45c2.

P4 path (`SGLANG_DSV4_P4_VLLM_SPARSE_PREFILL=1`, precedence P4 > P3 > OPUS in `_forward_prefill_opus`): same bf16 workspaces as P3;
both are clamped to +-448 and cast into ONE e4m3 buffer (main = compressed top-k rows, extra = SWA rows) so the kernel takes the
one-loop, BLOCK_H 64 variant like vLLM; q stays bf16; kv_splits from the kernel plan (`SGLANG_DSV4_P4_KV_SPLITS` overrides).
Falls back to P3 (one warning) if the vendored import fails or the kernel cannot address the call. Inverse RoPE stays with the caller.

## 3. Op-level check [FH] (`op_test_p4.py`, md5 a8bb9c69; GPU 0 of yihou-inproc-attn-sgl; results/attn/op_test_p4_t16k*.json)
Synthetic: one 16,384-token request, H 64, d 512, SWA 128, top-k 512 uniform random, q/kv N(0,1) bf16, sink N(0,1), scale 512^-0.5.
Reference = fp32 attention+sink on 129 sampled rows. us/call: CUDA events, 20 iters, includes P3/P4 workspace casts; p4k = kernel only.
| kind | opus us | p3 us | p4 us | p4k us | rel_fro vs ref opus / p3 / p4 | max_abs vs ref p3 / p4 | p4 vs p3 all rows rel_fro |
|---|---|---|---|---|---|---|---|
| r2 (8,192 hist, 18 layers) | 3,240 | 2,251 | 1,129 | 1,075 | 0.0019 / 0.0413 / 0.0422 | 0.149 / 0.215 | 0.047 |
| r0 (SWA only, 2 layers) | 1,296 | 789 | 616 | 599 | 0.0020 / 0.0456 / 0.0466 | 0.152 / 0.158 | 0.047 |
| r1 (16,384 hist, synthetic) | 3,285 | 2,280 | 1,164 | 1,088 | 0.0020 / 0.0417 / 0.0432 | 0.160 / 0.158 | 0.047 |
| r2, q x4 (sharper softmax) | 3,299 | 2,249 | 1,166 | 1,107 | 0.0020 / 0.0846 / 0.0862 | 0.686 / 0.683 | 0.082 |
No NaN. The fp8 error level is that of P3 (already the serving path); P4 adds no measurable error over it on these inputs. r1 in the
real model runs only on the late-layer tail rows (20 x 38 us `_sparse_mla ... FP8_DSV4_MLA`, not through this path); the r1 row is a
shape check only. Real q/kv distributions and indexer picks were not used.

## 4. In-process A/B [FH] (`round_p4.sh`; container yihou-inproc-attn-sgl, ROCR 0,1, overlay + p4_vsmla mounted ro)
Same preset/env as s_ep1_a4w4_nofuse_p3_p16k + `SGLANG_DSV4_P4_VLLM_SPARSE_PREFILL=1`. Points: `s_ep1_a4w4_nofuse_p4_p16k` (reps 10),
`s_p4_trace_p16k` (--trace, TTFT 350.3 ms) under /data/yihou/moefix_20261130/work/iterations/. No P4 fallback warning in runtime.log.
| row | P3 | P4 |
|---|---|---|
| TTFT | 371.5 ms | 350.1 ms |
| attn.<rest> (norm+rope+wo_a+kv write+sparse attn) | 65.35 | 41.73 |
| attn.wq_b / wo_b / sources / wqkv_a | 16.49 / 14.64 / 3.59 / 2.95 | 16.55 / 14.33 / 3.60 / 2.95 |
| c2+kvsrc+indexer layer attn.<rest> (per layer) | 3.488 | 2.150 |
Kernel table lines (P4 trace): `23.4394 20 1171.97 _sparse_mla_fp8_BLOCK_H_64_ROPE_TAIL_0_LAZY_LOG2_8_ADDR64_0_HEAD_BLOCKS_1`
(P3: `45.0208 18 2501.15 _sparse_mla_BLOCK_M_64...FP8_SCALAR` + `1.7973 2 898.65 _sparse_mla_BLOCK_M_16...`); unchanged:
`0.7649 20 38.25 _sparse_mla_BLOCK_M_32..._FP8_DSV4_MLA` (late tail), `0.3044 40 aten::clamp`, `0.2480 38 float8_copy`,
`0.1807 23 _dequantize_k_cache_paged_kernel`. Single run per arm: run-to-run spread not measured.

## 5. Enable in serving (s3_pd_lib3.sh)
Copy the overlay dir to the node (e.g. /data/yihou/.../p4_vllm_smla), then
```
D=/sgl-workspace/sglang/python/sglang/srt/layers/attention
PD_VOLS="$O/deepseek_v4_backend_hip_radix.py:$D/deepseek_v4_backend_hip_radix.py $O/p4_vsmla:$D/p4_vsmla"   # lib adds :ro
PD_P_ENV="-e SGLANG_DSV4_P4_VLLM_SPARSE_PREFILL=1 -e SGLANG_DSV4_P3_FP8_SPARSE_PREFILL=1 ..."              # P3 = fallback
```
PD_VOLS mounts on D as well; without the env the overlay behaves as the P3 overlay (OPUS unless P3 env), so D is unaffected.
Not yet run in PD serving; first compile of the Gluon kernel happens on the first prefill (cache under TRITON_CACHE_DIR).

## 6. Remaining attention differences (kernel tables, 16k/rank, one forward) [FH tables; mapping = code read]
- vLLM fuses inverse RoPE + MXFP8 output quant into the sparse-MLA store (`inv_rope_positions`, `out_mxfp8`); SGLang runs
  `aiter::inverse_rope_group_quant` separately: 40 x 159 us = 6.4 ms (P4 trace). The vendored kernel supports that epilogue
  (`sparse_mla_fp8_fwd(inv_rope_positions=, inv_rope_cos_sin_cache=)`, MXFP8 not wired) - not done, not measured.
- q/KV side: vLLM `fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert` 40 x 189 = 7.6 ms vs SGLang
  `fused_k_norm_rope_flashmla` 40 x 51 = 2.0 ms (+ q norm/rope elsewhere, e.g. `_rmsnorm_fake_quant_fp8` 0.73 ms, `masked_fill_`
  41 x 35 = 1.44 ms SGLang-only).
- SGLang still dequantizes the fp8 caches to bf16 workspaces and re-casts to e4m3 (P4 cast cost ~55-75 us/call from p4 - p4k;
  `_dequantize_k_cache_paged` 0.18 ms, clamp 0.30 ms, float8_copy 0.25 ms per forward); vLLM reads the paged caches in place.
- Kernel itself: SGLang 1,172 vs vLLM 1,057 us/call (bf16 q quantized in-kernel vs fp8 q; ADDR64 0 vs 1; synthetic op test shows
  1,075 us) - cause not isolated.
- Indexer: SGLang `pa_mqa_logits_fp4_prefill_kernel` 3 x 300 = 0.90 ms + `topk_main_kernel` ~1.12 ms vs vLLM `_pa_mqa_logits_mxfp4`
  0.85 ms + `radix_topk_one_block` 1.02 ms (similar totals). Late-layer tail sparse MLA: SGLang 20 x 38 us vs vLLM 20 x 20.5 us
  (`_sparse_mla_fp8_BLOCK_H_32 ... HEAD_BLOCKS_2`) - the tail path could also take P4 (not done).
- SGLang-only non-attention-kernel lines seen near attention: `hc_boundary_prefill_kernel` 38 x 607 us = 23.1 ms (mHC, not attention).

Container yihou-inproc-attn-sgl (ROCR 0,1, sleep infinity) was left running; stop with `docker stop yihou-inproc-attn-sgl` when done.
