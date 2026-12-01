# P5: P4 + vLLM's fused inverse-RoPE + MXFP8 store epilogue in SGLang's prefill sparse MLA (DSv4.1-Flash, MI355X) - 2026-11-30

Result [FH, n04-29 GPUs 0,1, container yihou-inproc-attn-p5]: tool2 prefill ISL 16,384/rank (EP1 nofuse a4w4, TP2 DPA2):
TTFT P4 350.1 ms (README run, and a same-container P4 control 350.1) -> P5 345.0 / 345.1 ms (two reps-10 runs; trace run
344.9): -5.0 ms (-1.4%). Kernel table: `aiter::inverse_rope_group_quant` 40 -> 20 calls (6.37 -> 0.10 ms/forward; the 20
remaining are the 5 us late-tail calls); `_sparse_mla_fp8` 1,172 -> 1,241 us/call (+1.4 ms/forward for the epilogue).
Op-level: P5's wo_a operands equal P4 + inverse_rope_group_quant to 0.31% rel-Frobenius (99.99% of E8M0 bytes, 99.7% of
e4m3 codes identical); error vs an fp32 reference is unchanged (5.0% both, r2). (b) is not feasible without a KV format
change (section 5). (c)/(d) not attempted.

## 1. What changed and why it is exact-semantics [FH, code read of 6be0d75ae + the vendored kernel]
- SGLang today (P4, wo_a fp8 with 32x32 blocks, DSv4.1): `_hip.attention_inv_rope(..., wo_a_applies_inv_rope=True)` returns
  None, so the backend returns bf16 [T, 64, 512] still RoPE'd; `_project_wo_a` -> `apply_wo_a_fp8_mxscale_fused_invrope` ->
  `aiter.inverse_rope_group_quant(o, positions, cos_bf16, sin_bf16, num_groups=8, quant_group_size=32)` -> (e4m3 [T, 8, 4096],
  E8M0 [T, 8, 128] row layout) -> `_wo_a_bmm` (= `batched_gemm_a8w8_mxscale_bpreshuffle`).
- vLLM (`deepseek_v41/amd/rocm.py` `_forward_prefill_aiter` -> `_aiter_sparse_mla(..., positions, output_mxfp8)` ->
  `sparse_mla_fwd(inv_rope_positions, inv_rope_cos_sin_cache, out_mxfp8)`) does the same two steps in the kernel's store
  epilogue (`_epilogue_store` in the vendored `sparse_mla_gluon.py`): round to bf16, inverse GPT-J RoPE on the last 64 lanes
  with an fp32 `cos | sin` [P, 64] table, E8M0 = clamp(ceil(log2(amax/448)) + 127) per 32 lanes, e4m3 codes; then
  `rocm_mxfp8_wo_a_bmm` on [T, G*K] / [T, G*K/32].
- P5 wiring (`SGLANG_DSV4_P5_FUSED=1`, needs `SGLANG_DSV4_P4_VLLM_SPARSE_PREFILL=1`):
  - model (`deepseek_v4.py` overlay): `_p5_wo_a_request` builds `{positions, cos_sin}` only when inv_rope is None, wo_a fp8
    with the fused-invrope front end bound, wo_a block == 32, extend mode, not under any graph capture, kernel heads ==
    local heads (no head padding / tp_slice), rope dim 64, head dim 512, seq_lens_cpu known. cos_sin = fp32 cos|sin of the
    layer's own `freqs_cis` (base or compressed YaRN rope), first max(64k, pow2 >= max seq_len) rows, cached per table
    (the full 1M-row table would be 256 MB per rope). Passed to the backend as kwarg `p5_wo_a_mxfp8`.
  - backend (`deepseek_v4_backend_hip_radix.py` overlay): `_forward_attention` -> `_forward_prefill_opus` (full-row layers
    only; late-tail layers never reach it) -> `_p4_vllm_sparse_prefill(..., p5=...)` -> `driver.sparse_mla_fp8_fwd(...,
    out_mxfp8=(codes [T, H*512] e4m3, scales [T, H*16] uint8), inv_rope_positions, inv_rope_cos_sin_cache)`; returns the
    (codes, scales) tuple.
  - model `_project_wo_a`: a tuple goes straight to `_wo_a_bmm(codes.view(T,G,-1), W, scales.view(T,G,-1), Ws)`
    (same GEMM, same [T, G, D/32] row scale layout as inverse_rope_group_quant's; scale dtype uint8 vs aiter's
    float8_e8m0fnu, same bytes). `o[:, tp_slice]` is skipped for the tuple.
- Fallbacks: no P5 env, P4 env off, any request condition false, P4 kernel import failure or "cannot address" -> the
  backend returns bf16 and the unchanged inverse_rope_group_quant path runs (code read; the in-process P4 control run is
  the "P5 env unset" case with the P5 overlay mounted: 350.1 ms, identical to P4).

## 2. Files (local `overlays/p5_vllm_smla_fused/`, node `/data/yihou/moefix_20261130/attn_p5/p5_vllm_smla_fused/`, same md5s)
| file | md5 | what |
|---|---|---|
| deepseek_v4_backend_hip_radix.py | 73e6a7cc | P4 overlay (9d5ba336) + P5 hunks |
| p5_vs_p4_backend.diff | ac24b173 | diff vs the P4 backend overlay (41 lines) |
| deepseek_v4.py | 8e6ddcd7 | sglang 6be0d75ae `models/deepseek_v4.py` (4d9c4219, = image file) + P5 hunks |
| p5_vs_base_model.diff | b78c2543 | diff vs 6be0d75ae (75 lines) |
| p4_vsmla/driver.py | 8536d455 | P4 driver (7334741a) + `out_mxfp8` forwarded by the new `sparse_mla_fp8_fwd` (vendored code unchanged) |
| p4_vsmla/sparse_mla_fp8_gluon.py, sparse_mla_gluon.py, __init__.py | 3cdda146, 9d2cad75, 4bdff66d | unchanged from P4 |
Research dir (`research/q20261130/attn_p5/`): op_test_p5.py (4f1a08bd), round_p5.sh (b1044e78), results/ (op JSONs,
round_p5.status, docker_run_p5.sh = how yihou-inproc-attn-p5 was started: attn-sgl's flags/env, P5 overlay mounted ro).

## 3. Op-level check [FH] (op_test_p5.py, GPU 0 of yihou-inproc-attn-p5; results/op_test_p5_t16k*.json)
Inputs as P4's op test (T 16,384, H 64, d 512, SWA 128, top-k 512 uniform random, q/kv/sink N(0,1) bf16, same seeds) +
positions 0..T-1, compressed-layer YaRN rope (base 160000, factor 16, orig 65536), random fp8 wo_a [8, 1024, 4096] with
power-of-two 32x32 block scales converted by `wo_a_weight_scale_to_e8m0`. Arms: p4q = P4 kernel + inverse_rope_group_quant
(current path), p5 = fused, opusq = OPUS bf16 + inverse_rope_group_quant. Reference: fp32 attention + sink + fp32 inverse
RoPE on 129 sampled rows; act = dequantized MXFP8 activation, woa = `_wo_a_bmm` output vs fp32 ref @ dequant(W).
| kind | rel_fro act vs ref opusq / p4q / p5 | rel_fro woa vs ref opusq / p4q / p5 | p5 vs p4q all rows act / woa | E8M0 equal / code equal | us p4q / p5 / p4 only / opusq |
|---|---|---|---|---|---|
| r2 | 0.0267 / 0.0499 / 0.0499 | 0.0268 / 0.0500 / 0.0500 | 0.0031 / 0.0036 (woa max_abs 0.0039) | 99.988% / 99.695% | 1,440 / 1,129 / 1,094 / 3,534 |
| r0 | 0.0267 / 0.0537 / 0.0537 | 0.0268 / 0.0539 / 0.0539 | 0.0031 / 0.0037 | 99.990% / 99.696% | 931 / 659 / 595 / 1,569 |
| r2, q x4 | 0.0267 / 0.0909 / 0.0909 | 0.0267 / 0.0911 / 0.0911 | 0.0031 / 0.0036 | 99.985% / 99.692% | 1,477 / 1,170 / 1,131 / 3,580 |
No NaN; E8M0 differences are at most 1 exponent step. The p5-vs-p4q difference was not attributed; candidates the code
shows are the fp32 (P5) vs bf16 (current) cos/sin tables and the exponent rule, not measured separately. Synthetic
inputs only; no model-level accuracy check (same open item as P4).

## 4. In-process A/B [FH] (round_p5.sh; preset dsv41_p2_tp2_dpa2_ep1_nofuse.args, env SGLANG_USE_AITER_MOE_GU_ITLV=0
SGLANG_DSV4_P3_FP8_SPARSE_PREFILL=1 SGLANG_DSV4_P4_VLLM_SPARSE_PREFILL=1 [+ SGLANG_DSV4_P5_FUSED=1]; points under
/data/yihou/moefix_20261130/work/iterations/)
| point | container | P5 env | reps | TTFT ms | attn.<rest> ms |
|---|---|---|---|---|---|
| s_ep1_a4w4_nofuse_p4_p16k (P4 README) | attn-sgl (P4 overlay) | - | 10 | 350.1 | 41.73 |
| s_ep1_a4w4_nofuse_p4ctl_p5ctr_p16k | attn-p5 (P5 overlay) | - | 10 | 350.1 | 41.78 |
| s_ep1_a4w4_nofuse_p5_p16k | attn-p5 | 1 | 10 | 345.0 | 41.54 |
| s_ep1_a4w4_nofuse_p5_p16k_r2 | attn-p5 | 1 | 10 | 345.1 | 41.58 |
| s_p5_trace_p16k | attn-p5 | 1 | 3 (trace) | 344.9 | 40.15 |
The tool2 roll-up's `attn.<rest>` barely moves although the inverse_rope_group_quant kernel time is gone; where the roll-up
attributes the wo_a front end was not checked. No "[P4 vllm sparse prefill]" fallback warning in the P5 runtime.logs.
Kernel lines, one forward (P4 `s_p4_trace_p16k` -> P5 `s_p5_trace_p16k`, kernels_chunk0.tsv):
```
P4  23.4394 20 1171.97 _sparse_mla_fp8_BLOCK_H_64_ROPE_TAIL_0_LAZY_LOG2_8_ADDR64_0_HEAD_BLOCKS_1
P5  24.8249 20 1241.24 _sparse_mla_fp8_BLOCK_H_64_ROPE_TAIL_0_LAZY_LOG2_8_ADDR64_0_HEAD_BLOCKS_1
P4   6.3679 40  159.20 aiter::_inverse_rope_group_quant_kernel   (trace: 20 x ~313 us full layers + 20 x 5 us tail)
P5   0.0979 20    4.89 aiter::_inverse_rope_group_quant_kernel   (tail layers only)
P4  11.8459 40  296.15 aiter::batched_gemm_a8w8_mxscale_bpreshuffle  -> P5 11.5484 40 288.71 (wo_a GEMM, same kernel)
unchanged: 0.76 20 x 38 us _sparse_mla_..._FP8_DSV4_MLA (tail); aten::clamp 0.31; float8_copy 0.25; _dequantize_k_cache_paged 0.18
```
vLLM reference (v_trace_p16k_c): `21.1405 20 1057.02 _sparse_mla_fp8_BLOCK_H_64 ... ADDR64_1_HEAD_BLOCKS_1` with the same
epilogue on (no inverse_rope_group_quant equivalent in its table), so the per-call kernel gap is now 1,241 vs 1,057 us.

## 5. (b) Feeding the fp8 caches in place: not feasible without a KV format change [FH code read]
- The preset sets no SGLANG_DSV4_KV_LAYOUT, so `select_dsv4_kv_layout` (mem_cache/deepseek_v4_memory_pool.py) gives
  `KVLayout.V4` (default "v4", attention backend not flashmla_mega on HIP): per token 448 e4m3 NoPE values with one ue8m0
  scale per 64 values + 64 bf16 RoPE values (576 data B + 8 scale B, data rows then scale rows per page, page stride padded
  to 576). The late-tail kernel line `MAIN_FMT_FP8_DSV4_MLA` is this format. V41 (the other layout) is 512 e4m3 with 16
  ue8m0 scales per token.
- The vendored `_sparse_mla_fp8` reads only `fp8_scalar` rows: 512 uniform e4m3 bytes (RoPE inside the row or a ROPE_TAIL)
  under ONE per-tensor scale (vLLM `--kv-cache-dtype fp8_e4m3` `_plain_fp8_kv`). Neither SGLang layout has a per-tensor
  scale, and V4 stores RoPE in bf16, so the kernel cannot read them; SGLang's `uniform_fp8` layout (512 e4m3, unit scale) is
  the trtllm backend's pool and asserted incompatible with other layouts. Reading in place needs either a block-scale fp8
  variant of the kernel or a different KV format (and the P/D KV transfer format with it). Not done.

## 6. (c)/(d) not attempted
- (c) kernel 1,241 (P5) vs 1,057 us/call (vLLM, both with epilogue). Differences visible in the launch: SGLang q bf16
  (quantized in-kernel) vs vLLM fp8 q; ADDR64 0 vs 1. Not isolated.
- (d) late tail 20 x 38 us (generic `_sparse_mla` on the V4 paged cache) vs vLLM 20 x 20.5 us; porting it to
  `_sparse_mla_fp8` hits the same cache-format wall as (b). Total at stake 0.35 ms/forward.

## 7. Enable in serving (s3_pd_lib3.sh)
Copy `overlays/p5_vllm_smla_fused/` to the node (e.g. /data/yihou/.../p5_vllm_smla_fused = $O), then
```
S=/sgl-workspace/sglang/python/sglang/srt
PD_VOLS="$O/deepseek_v4_backend_hip_radix.py:$S/layers/attention/deepseek_v4_backend_hip_radix.py $O/p4_vsmla:$S/layers/attention/p4_vsmla $O/deepseek_v4.py:$S/models/deepseek_v4.py"   # lib adds :ro
PD_P_ENV="-e SGLANG_DSV4_P5_FUSED=1 -e SGLANG_DSV4_P4_VLLM_SPARSE_PREFILL=1 -e SGLANG_DSV4_P3_FP8_SPARSE_PREFILL=1 ..."
```
PD_VOLS also mounts on D; without SGLANG_DSV4_P5_FUSED the model overlay never builds a request (code read), and D's decode
modes never satisfy it anyway (extend only). The model overlay is a full copy of 6be0d75ae's deepseek_v4.py: it is only
valid with that image (lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111, file md5 4d9c4219). Not yet run in PD serving;
extra memory per P rank: the fp32 cos|sin tables (2 ropes x max(64k, pow2 >= max seq_len) x 256 B; 32 MB at <= 64k).

Container yihou-inproc-attn-p5 (started by this work, ROCR 0,1, sleep infinity, P5 overlay mounted ro) was left running for
follow-up runs; stop with `docker stop yihou-inproc-attn-p5`. yihou-inproc-attn-sgl was not used and not touched.
