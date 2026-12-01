# P6: SGLang DSv4.1 KV cache in vLLM's fp8_e4m3 format, read in place (prefill, in-process) - 2026-11-30

Overlay `overlays/p6_vllm_kvfmt/` (on top of P5; env `SGLANG_DSV4_VLLM_KV_LAYOUT=1`, P5 path unchanged without it).
n04-29, GPUs 2,3, container yihou-inproc-kvfmt-a. Tags: [FH] measured or read by me, [2H] inferred.

## Result
- Format [FH]: SWA and compressed (c1/c2) caches are now 512-B float8_e4m3fn rows per token (448 NoPE | 64 RoPE, unit
  per-tensor scale, no in-cache scales, no page padding). That is vLLM `--kv-cache-dtype fp8_e4m3`'s row, and SGLang's
  existing `DeepSeekV4UniformFP8KVPool` (upstream gates it to the trtllm backend). The prefill sparse MLA reads the pools
  in place: the vendored `_sparse_mla_fp8` uses global row ids, with no dequant and no re-cast.
- In-process tool2 prefill ISL 16,384/rank (TP2 DPA2 EP1 nofuse a4w4, reps 10), same container, P5 control =
  env unset:

| point | arm | TTFT ms |
|---|---|---|
| k_p5ctl_p16k / k_p5ctl_p16k_r2 | P5 | 347.3 / 347.0 |
| k_p6b_p16k / k_p6b_p16k_r2 / k_p6b_trace_p16k (reps 3) | P6 | 346.6 / 346.8 / 346.5 |
| k_p6_p16k (first P6 version, generic-path CSR built per layer) | P6 | 347.9 |

  P6 minus P5 is -0.4 ms (-0.1%), about the size of the run-to-run spread (0.3 ms), so there is no measurable TTFT
  change. The P5 README's 345.0 ms was measured on GPUs 0,1. These runs use GPUs 2,3, and their P5 control is 347.0-347.3.
- Model-level sanity [FH] (infer_engine generate, greedy, eager, 3 prompts + a 5,099-token needle): P5 and P6 give
  the same answers (391; 2,3,5,7,11,13...; "Il fait beau aujourd'hui et nous irons au parc."; needle 48213). The text
  diverges after 44-269 chars. The two P6 runs (s_p6, s_p6b) also differ from each other. Run-to-run determinism of P5
  itself was not measured.

## Kernel table, one forward (kernels_chunk0.tsv, P5 k_p5ctl_trace_p16k -> P6 k_p6b_trace_p16k) [FH]
```
P5  24.899 20 1245 us  _sparse_mla_fp8 BLOCK_H_64 ADDR64_0                      (18 r2 + 2 r0 OPUS layers)
P6  23.479 18 1304 us  _sparse_mla_fp8 BLOCK_H_64 ADDR64_1   (r2: one loop over SWA+compressed via span view)
P6   1.497  2  749 us  _sparse_mla_fp8 BLOCK_H_64 ADDR64_0   (r0)
P5   0.769 20   38 us  _sparse_mla ... MAIN_FMT_FP8_DSV4_MLA  (late tail, generic) -> P6 0.464 20 23 us _sparse_mla_fp8 BLOCK_H_32
gone: _dequantize_k_cache_paged 0.18, clamp 0.29 + float8_copy 0.25 (+aten::clamp 0.30 host-side)
same: fused_k_norm_rope_flashmla<..., KVLayout 0 (V4)> 2.018 ms -> <..., KVLayout 3 (UNIFORM_FP8)> 2.011 ms (40 calls)
sum of device kernels (excluding hip*/aten:: rows): 439.56 -> 438.66 ms
```
The r2 call costs +59 us (+4.7%): ADDR64_1 (the span is > 2^31 B) against ADDR64_0 on P5's fresh small buffer. That
cancels most of the ~1 ms removed by dropping the dequant and cast. vLLM's call is 1,057 us (also ADDR64_1, P5 README),
so the remaining 1,304 vs 1,057 us/call gap is NOT explained by the KV format. P5 README (c) lists the remaining
launch differences: bf16 q, quantized in-kernel, vs vLLM's fp8 q. Not isolated here.

## What changed (overlay files; node `/data/yihou/moefix_20261130/kvfmt/p6_vllm_kvfmt/`, identical md5s)
| file (mount target under sglang/) | md5 | change |
|---|---|---|
| srt/mem_cache/deepseek_v4_memory_pool.py | 91948ee9 | `dsv4_vllm_kv_layout()` env gate; `uniform_fp8` also on with it (HIP); unit-scale store saturates (clamp +-448 before `.to(e4m3fn)`); `set_swa_key_buffer_radix_fused` uniform arm; `..._fused_norm_rope(q=...)` uniform arm = ROCm JIT K-norm-RoPE + q-RoPE with `KVLayout.UNIFORM_FP8` (the path this model takes: `use_fused_qk_norm_rope` is False here). Base 6be0d75 = image (a31f97c6) |
| srt/model_executor/pool_configurator.py | 8e5f5308 | kv_bytes 512 and no page pad under the env (low-ratio padding estimate left at V4, conservative). Base 89b10153 |
| kernels/ops/attention/fused_qk_norm_rope_store.py | 34c29082 | `uniform_store=True` arm in the Triton fused q/kv norm+RoPE+store (for configs with `use_fused_qk_norm_rope`; not taken in this preset). Base ebde4407 |
| srt/models/deepseek_v4.py | 259bb07e | P5 file + `uniform_store=` at the two fused-store calls; skip the fp8-q-out branch for uniform pools on HIP (the vendored kernel takes bf16 q) |
| srt/layers/attention/deepseek_v4_backend_hip_radix.py | b7419010 | P5 file + `_p6_forward_prefill_opus` (pool views `[rows,1,512]`, CSR remapped to global ids via `swa_token_ids` / `flat_token_ids`, cached per forward, P5 MXFP8 epilogue kept) and `_p6_forward_generic` (late tail / short extends / eager decode: -1-padded lists + lengths -> CSR with `combined_to_csr`, cached per forward, dropped with `_drop_opus_topk_csr`). With the env there is no V4 fallback (the pool is uniform): it raises if the kernel cannot address the call |
| srt/layers/attention/p4_vsmla/driver.py | 2adcafd4 | `span_alloc`: two caches in different allocations, read as one list in one loop through a uint8 view over the device range from the lower base (`__cuda_array_interface__`, no copy). Falls back to two loops if the bases are not whole rows apart or the span exceeds int32 rows. `SGLANG_DSV4_P6_SPAN=0` forces two loops |
Diffs: p6_vs_p5_backend.diff (b53c9a65), p6_vs_p5_model.diff (5cf07146), p6_vs_p5_driver.diff (8706f566),
p6_vs_6be_{deepseek_v4_memory_pool (a485f6af), pool_configurator (ab5f5b77), fused_qk_norm_rope_store (64e3c476)}.diff;
bases in `base6be/`. The c1/c2 compressed stores needed no change: the JIT c1/c2 stores take
`KVLayout.UNIFORM_FP8` from `pool.uniform_fp8` and compile and run on HIP (kernel table: `flash_c2_decode_kernel<..., KVLayout 3>` 3 calls, `flash_c1_decode_kernel<..., KVLayout 3>` 1 call).
`--kv-cache-dtype fp8_e4m3` is already SGLang's DSv4 default (log: "Setting KV cache dtype to fp8_e4m3").

## Op-level check [FH] (op_test_p6.py, results/kvfmt/op_test_p6_t16k_final.json; T 16,384, H 64)
| check | result |
|---|---|
| store (Triton fused, uniform vs V4): q_out | identical |
| store K vs fp32 norm+RoPE ref, rel_fro V4 / uniform | 0.0266 / 0.0266 (uniform RoPE lanes now e4m3: 0.027 vs bf16-exact in V4; max_rel 0.098 vs 0.059: no per-64 scale, small values lose precision) |
| JIT K-norm-RoPE + q-RoPE (the model's path), UNIFORM vs V4 | q identical; K vs fp32 0.0266 / 0.0264; bytes = Triton uniform store 99.66%; 526 vs 528 us |
| index_put store (compressed / non-fused) vs Triton uniform store | bytes 100% equal |
| attention r2 / r0 / r2big (compressed pool 2.36 GB, ADDR64) vs fp32 ref, P5 / P6 | 0.0767 / 0.0767, 0.0763 / 0.0763, 0.0767 / 0.0767; P6 vs P5 all rows rel_fro 0.0017-0.0018; no NaN |
| us/call (P5 = 2 dequants + cast + kernel; P6 = kernel in place) | r2 1,205 -> 1,146; r0 658 -> 613; r2big 1,196 -> 1,147. Two-loop P6 (no span, first run): r2 1,539 |
Attention error is the same in both arms because P5 already re-casts to unit-scale e4m3 before the kernel.
Saturation was not exercised (no |K| > 448 in these inputs). In decode, P5 reads V4 (per-64 scales, bf16 RoPE), so
P6 changes decode numerics to vLLM's.

## Still needed for e2e (PD serving)
- D (decode): reads go through `_p6_forward_generic` (eager only, as in the sanity run). Graph capture of it and of
  the vendored kernel was not tried. MTP / DSpark draft pools, and `swapab` (auto-skipped for 512-B rows), not
  covered. The dspark model files have their own `uniform_fp8` branches (deepseek_v4_dspark.py:273/862), not checked.
- Transfer: P and D must both set the env (`pd_kv_layout()` returns "uniform_fp8" and the handshake compares it).
  The Mooncake page copies are layout-agnostic by code read (MAP 2.6). Not run.
- HiCache: `paged_buffer_info` reports layout "uniform_fp8", so `_dsv4_region_page_aligned_only` is True and a
  non-page-aligned backup/load raises (memory_pool_host.py:516/635). With mandatory HiCache on P this needs a check
  or a token-granular 512-B copy (MAP 2.7). Not run.
- Capacity: pool sizing now uses 512 B/token (was 584 + page pad). Token-capacity change not measured.
- Container yihou-inproc-kvfmt-a (ROCR 2,3) left running. To start it, yihou-inproc-gemm-a and -gemm-b were stopped
  (not removed). Nothing deleted.

Files: op_test_p6.py (1da7142c), round_p6.sh (92f9cc5b), sanity_p6.sh (179c50b4), sanity_prompts.txt (e90d56e3),
results/docker_run_kvfmt.sh (46bd33e6), results/kvfmt/{op_test_p6_t16k*.json, round_p6.status, sanity/*/result.json},
results/work/iterations/*/kernels_chunk0.tsv. Run points under node /data/yihou/moefix_20261130/work/iterations/k_*.
