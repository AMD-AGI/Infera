# mHC (+ Engram) kernels: vLLM vs SGLang on DSv4.1-Flash prefill (MI355X gfx950), and how to port

Date 2026-11-29. Tags: [FH] = I read the code line / trace / file named; [2H] = arithmetic, inference, second-hand.
Constraints carried: HiCache stays ON on SGLang P, KV transfer stays Mooncake; nothing below touches either. No MoRI.
Scripts/outputs: `kernels/scripts/mhc_calls.py` (per-(kernel, grid) calls inside full 16k steps, p50/min/max),
`kernels/scripts/sgl_tp0_mhc.txt`, `kernels/scripts/vllm_dp1_mhc.txt` (both include the per-call sequence of step 2).
Code roots: S = `debug/sglang_6be0d75/python/sglang`, V = `../dsv41_vllm_pd_20261119/source/vllm` (7a62ca0),
A = vLLM-image aiter 0.1.29 copy `../dsv41_kf_20261120/decode_top4/source/usr/local/lib/python3.12/dist-packages/aiter`
and `../dsv41_kf_20261120/workset/source_extract/aiter_ops_mega_mhc.py.txt`.

## 0. Bottom line
- vLLM P runs every 16k-row mHC seam (post of the previous sublayer + gate GEMM + 20-iter Sinkhorn + collapse with the
  carried pre-mix + RMSNorm + optional MXFP8 of the next GEMM input) as ONE stock aiter HIP launch,
  `aiter::mega_mhc_kernel<5120, 11 ("large"), ...>`, ~428 us/call, 40 calls/step [FH trace + code].
- SGLang P runs the same seam as TWO launches: `sglang::mhc_boundary_hip::hc_boundary_prefill_kernel<true>` (post +
  collapse + split-K mixing partials) 580 us, then Triton `_rmsnorm_sinkhorn_kernel` (split-K reduce + Sinkhorn +
  RMSNorm + fp8 operand) 204 us = 784 us/seam [FH trace + code].
- Gap at matched load: ~+14.7 ms per 16k step (seam level 40 x ~356 us) [2H on FH numbers]; Engram adds ~+0.7 ms.
- The prefill mega path in llying's stack is stock aiter: KernelForge mHC work was 1.00-1.01x at T16384 and the decode
  overlay was dropped [FH KF SUMMARY/notes]. So the port target is stock `aiter.ops.mega_mhc`.
- SGLang's own mega path exists but is CUDA-only (DeepGEMM `mega_mhc`, gated `is_sm100`); upstream SGLang main (local
  fetch, 2026-11-20) has no ROCm mega_mhc [FH git]. Whether the SGLang image's aiter (285579b62, 2026-10-17) ships
  `aiter/ops/mega_mhc.py` is NOT settled (no container access in this task) -> first measurement.

## 1. vLLM implementation (llying R5 lineage, our repro trace)

### 1.1 Trace, per full 16k step (DP1 10 steps; DP0 3 steps agrees within 2%) [FH `vllm_dp1_mhc.txt`, `E_scripts/vllm_dp0.txt`]
| kernel (demangled template) | calls/step | p50 us | ms/step | role [2H unless noted] |
|---|---|---|---|---|
| `mega_mhc_kernel<5120,11,b0,b1,b0,16,3584,2>` grid 1024 | 20 | 425 | 8.49 | FFN seams L0-L19, post, bf16 out |
| `mega_mhc_kernel<5120,11,b1,b1,b0,16,3584,2>` grid 1024 | 18 | 431 | 7.73 | attn seams L1-L20 with post, MXFP8 out |
| `mega_mhc_kernel<5120,11,b1,b0,b0,32,0,2>` grid 512 | 2 | 236 | 0.47 | attn seams of Engram layers 1, 14 (no post), MXFP8 out |
| `aiter::mhc_post_kernel<bf16,4,4,1024,true>` | 2 | 255 | 0.52 | separate post before Engram injection |
| `mhc_pre_big_fuse_tilelang` + `hc_prenorm_gemm_block_m_tilelang` | 1 + 1 | 233 + 277 | 0.51 | L0 attn seam (2-D embedding input) |
| `_hc_head_reduce_store_kernel` | 1 | 193 | 0.19 | final hc head |
| mega_mhc var 1/4/8/9 (tails) + small mhc_post | ~40 | 9-32 | ~0.8 | decoder layers L20-39 on short tails |
| **mHC total** | | | **~18.7** | E bucket: 18.5-18.6 |
- Variant 11 = "large" (index into `_STREAM_VARIANTS`; `_select_stream_variant` returns "large" for T > 2048) [FH A
  mega_mhc.py `_STREAM_VARIANTS`, `_select_stream_variant`]. The stream variants run only when `sinkhorn_repeat == 20`
  (else "generic") [FH same file, `mega_mhc()`], so the model runs 20 Sinkhorn iterations [2H from variant id].
- Reading of the template bools as (mxfp8, has_post, identity_pre): consistent with 20 FFN + 18 + 2 attn seams and the
  code's `attn_seam_mxfp8` / `ffn_seam_mxfp8` choice [2H; the .cu source was not read].
- All mHC kernels on the main stream (stream 6), i.e. serial with the step [FH trace stream ids].
- Isolated stock kernel (KF workset, graph replay, T16384): bf16 0.349 ms, MXFP8 0.376 ms [FH
  `../dsv41_kf_20261120/results/r4fin_20261125/SUMMARY.md` "Kernel-only ms"]; in-model 0.42-0.43 ms [FH trace].

### 1.2 Selection logic and code pointers [FH]
- `V/vllm/models/deepseek_v41/amd/model.py:327-339`: `fuse_seam_norm = HAS_AITER_MHC_FUSED_POST_PRE_DELAYED_RMS_NORM`;
  `use_mega_mhc = fuse_seam_norm and hc_mult == 4 and not use_ubatching (DBO) and rocm_aiter_ops.is_mega_mhc_available()`.
- `:355-379` `process_weights_after_loading`: packs `hc_attn_fn` / `hc_ffn_fn` with `rocm_aiter_ops.mega_mhc_pack_fn`
  (= `aiter.ops.mega_mhc.mega_mhc_shuffle_fn`, fp32 fn -> bf16 hi/lo MFMA layout); sets `attn_seam_mxfp8 =
  takes_rocm_mxfp8_input(attn.fused_wqa_wkv)`, `ffn_seam_mxfp8` only with MegaMoE.
- `:429-436` picks `mhc_pre_delayed_mxfp8` for the attn seam when `attn_seam_mxfp8`; `:439-560` the seam calls with
  `pre_mix` carried from the previous sublayer, `sublayer_out/post_layer_mix/comb_res_mix` for the fused post; Engram
  layers do `mhc_post` -> `engram` -> pre without post (`:480-503`).
- `V/vllm/model_executor/layers/mhc.py:64-76` gfx950 gate; `:313-460` `MHCPreDelayedOp.forward_hip` -> mega when
  `fn_packed` and bf16 norm weight, else aiter Triton `mhc_fused_post_pre_delayed_rmsnorm`.
- `V/vllm/models/deepseek_v41/amd/mhc.py:167-230` `mhc_pre_delayed_mxfp8`.
- `V/vllm/_aiter_ops.py:2843-2853` `is_mega_mhc_available` (= AITER enabled and CDNA4); `:5495-5501` pack;
  `:5504-5602` bf16 / mxfp8 seam wrappers; `:5604-5676` `_mega_mhc_seam` -> `aiter.ops.mega_mhc.mega_mhc(...,
  w_preshuffle_bf16=True, out_dtype, scale_row_major=out_dtype=="mxfp8")`; `:5678-5709` `mega_mhc_prepare_stream`
  (per-stream split-K scratch must exist before graph capture).
- Env: no dedicated flag; on with `VLLM_ROCM_USE_AITER=1` on gfx950 [FH `prefill.cmd`, `_aiter_ops.py:2843`].
- aiter op contract [FH A mega_mhc.py docstring]: residual (T,4,H) bf16, fn packed int32 (H/32,4,3,4,16,4), hc_scale (3,),
  hc_base (24,), norm_weight (H,) bf16, pre_mix (T,4) fp32 or None (= stream 0), optional sublayer_out/post (T,4)/comb
  (T,4,4); returns (residual_out, post (T,4,1), comb (T,4,4), norm (T,H) [or (norm, q e4m3 (T,H), e8m0 uint8 (T,H/32)
  row-major on gfx950)], next_pre (T,4)). "RMS/gates and MFMA accumulation use FP32; activation/weight operands use BF16
  hi/lo". MXFP8 scale = ceil_pow2(max(amax,1e-10)/448) of the rounded bf16 norm.

## 2. SGLang implementation (image 6be0d75, aiter 285579b62)

### 2.1 Trace, per full 16k step, rank 0 (ranks 1-3 within 2%) [FH `sgl_tp0_mhc.txt`, `E_scripts/sgl_tp1.txt`]
| kernel | grid | calls/step | p50 us | ms/step | role |
|---|---|---|---|---|---|
| `sglang::mhc_boundary_hip::hc_boundary_prefill_kernel<true>` | (80,16) | 38 | 580 | 22.06 | post + collapse + split-K mix partials [FH code] |
| `_hc_boundary_partial_kernel` (Triton wide tile) | (512,80) | 2 | 551 | 1.11 | Engram-layer attn seams (no post, with combine) [2H: HIP kernel only takes (post,combine) in {(T,T),(F,F)}, `mhc_boundary_hip.py:612-619`] |
| `hc_boundary_prefill_kernel<false>` + `_hc_broadcast_kernel` | | 1 + 1 | 290 + 163 | 0.45 | L0 (stats only) + embedding broadcast |
| `_rmsnorm_sinkhorn_kernel` | (32768) = M norm rows + M Sinkhorn rows | 41 | 204 | 8.49 | reduce + Sinkhorn + RMSNorm + fp8 operand [FH code] |
| `aiter::mhc_post_kernel<...,true>` | (16384) | 2 | 263 | 0.52 | post before Engram |
| tails: partial (4,80) + sinkhorn (256) + small post/combine | | ~82 | 6-12 | ~0.76 | decoder L20-39, bounded replay |
| **mHC total** | | | | **~33.4** | E bucket 33.0-34.2 |
- All on the main stream [FH trace stream ids]; the "deferred" Sinkhorn is not overlapped, it is hosted by the norm launch.
- Not mHC, excluded: `_mxfp8_quant_kernel` grid (256,256) 20 x 152 us = wo_b input (K 8192) [2H from grid] -> quant /
  sparse-MLA category; `_rmsnorm_fake_quant_fp8_kernel` 20 x 31 us = q_norm for wq_b [2H, `deepseek_v4_gfx95_dense.py:100-118`].

### 2.2 Code path [FH]
- `S/srt/models/deepseek_common/amd/deepseek_v4_hip.py:185-187`: `layer.hc_boundary_fused = gfx95 and
  hc_pre_from_prev_sublayer and hc_mult == 4` -> `S/srt/models/deepseek_v4.py:4368` -> `forward_layer_fused_boundary`
  (`S/srt/models/deepseek_v4_platform_stage.py:603-643`, defers the FFN post into the next layer's attn boundary unless
  the next layer has Engram/DSpark capture).
- `forward_hc_pre_from_prev_fused_boundary` (`platform_stage.py:666-740`): attn seam = `make_amd_hc_boundary`
  (`S/srt/models/deepseek_common/amd/deepseek_v4_fused_mhc.py:469-497` -> `hc_boundary_fused_deferred`,
  `S/kernels/ops/layernorm/mhc_boundary_hip.py:714-781`) then `layer._input_norm(..., coefficients=...)` ->
  `input_norm_fake_quant` -> `rmsnorm_with_sinkhorn(emit_fp8=wqkv_a native consumer)`
  (`S/srt/models/deepseek_common/amd/deepseek_v4_gfx95_dense.py:121-152`; `mhc_boundary_hip.py:388-475`); FFN seam =
  same boundary then `post_attention_norm` (`gfx95_dense.py:155-180`, emits MXFP8 for the shared expert's gate_up when
  `_ffn_norm_emits_mxfp8`).
- `_hc_boundary_partials` (`mhc_boundary_hip.py:622-711`): HIP JIT kernel `deepseek_v4/mhc_boundary_gfx95.cuh` for
  M >= 1024 (`_HC_BOUNDARY_PREFILL_MIN_M`, :589), `ctas = max(6, min(16, cdiv(m,16)//64))` per hidden slice, 80 slices
  (H/64); built with `-ffp-contract=off`, documented as bitwise equal to the Triton kernel per row (:588-606). Mixing dot in
  IEEE fp32 (":22-23 CDNA has no tf32").
- The mega path is CUDA-only: `S/srt/models/deepseek_v4_mhc.py:705-710` `_can_use_mega_mhc` = env
  `SGLANG_OPT_DSV41_MEGA_MHC_PREFILL` and `is_sm100`; it calls `deep_gemm.mega_mhc` in
  `S/kernels/ops/layernorm/mhc_mega.py:15-80`, whose contract (carried `pre`, post, comb, fn, scale, base, norm weight,
  eps, Sinkhorn iters -> updated residual, normed rows, next (pre, post, comb), optional MXFP8 pair) is the same seam as
  aiter's. The HIP fused-boundary layers never reach `_post_fusion` anyway.

## 3. Gap per 16k step at matched load
- Matching: both engines run 16,384 query rows per GPU per full step and 41 full-row seams (SGLang 38+2+1, vLLM
  20+18+2+1 incl. L0); mHC cost is per row and does not depend on context, so the vLLM peer rank's smaller batches do not
  enter (only full 16k steps were used on both sides) [FH counts; 2H "context-independent" from the op definition].
- Seam level: SGLang (38 x 580 + 2 x 551 + 40 x 204) = 31.3 ms vs vLLM (38 x ~428 + 2 x 236) = 16.7 ms -> +14.6 ms;
  L0 +0.14 ms; tails ~0 -> **mHC ~+14.7 ms/step** (E bucket +15) [2H on FH].
- Roofline reading [2H]: one seam moves ~1.9 GB at T16384 (read residual 0.67 GB + sublayer_out 0.17, write residual
  0.67 + norm 0.17 + fp8 0.08); mega at 0.43 ms is ~4.5 TB/s; SGLang's boundary pass alone is ~2.9 TB/s and the second
  launch re-reads y and writes norm+fp8 (~0.42 GB at ~2 TB/s). Gate GEMM 2*16384*20480*24 = 16 GFLOP is not the limit.
  Unverified by counters (measurement: rocprof FETCH/WRITE_SIZE on both kernels).
- Engram: SGLang `_engram_gather_kernel` 2 x 2.25 ms + `_engram_gate_kernel` 2 x 0.45 + hash 0.01 = 5.4 ms vs vLLM
  `_engram_lookup_kernel` 2 x 1.95 + `_fused_engram_post_wkv_kernel` 2 x 0.42 = 4.7 ms -> +0.7 ms [FH traces]. Code:
  S `kernels/ops/embeddings/engram_gather.py:76,166`, `engram_gate.py:12`; V `vllm/models/deepseek_v41/common/engram.py:536,
  1423`. Table placement differs (SGLang host table under DPA; vLLM cpu_offload + HIP VMM) [FH model_structure_impl.md:150,
  llying_latest.md:53]; whether the gather time is host-memory bound was not measured.

## 4. Port options

### P1. Call stock aiter `mega_mhc` from SGLang's HIP fused boundary (recommended first)
- How: in `forward_hc_pre_from_prev_fused_boundary` (`platform_stage.py:666-740`), for rows >= 1024 (eager full-row
  seams; keep the existing path for tails/graphs at first), replace each pair
  `make_amd_hc_boundary(...)` + `_input_norm(...)` / `_gfx95_dense_post_attention_norm(...)` by one
  `aiter.ops.mega_mhc.mega_mhc(residual, fn_packed, scale, base, rms_eps, hc_eps, hc_eps, 2.0 (post mult, as in
  mhc_mega.py), sinkhorn_iters, pre_mix=prev_pre (None = copy 0, same convention as SGLang's pre_prev None),
  sublayer_out=x, post_layer_mix=post, comb_res_mix=comb, norm_weight, norm_eps, residual_out=empty,
  w_preshuffle_bf16=True, out_dtype="mxfp8" when the consumer takes native MXFP8 (wqkv_a; shared gate_up when
  `_ffn_norm_emits_mxfp8`) else "bf16")`. Wrap outputs as a materialized coefficients object (pre=next_pre, post, comb;
  `HcCoefficients.materialized=True`, or a small dataclass with `.pre/.post/.comb/.tensors()`), and the MXFP8 pair as
  `Mxfp8Activation(q, scales)` (SGLang's own operand is (M,K) e4m3 + (M,K/32) uint8 row-major, `mhc_boundary_hip.py:417-
  428`; aiter gfx950 writes the same shapes). Engram-layer attn seam: sublayer_out=None (post already applied). Pack
  `hc_attn_fn` / `hc_ffn_fn` once after weight load with `mega_mhc_shuffle_fn` (in `init_decoder_layer` /
  process-weights hook, like V model.py:355-366). Gate with a new env (e.g. `SGLANG_OPT_HIP_MEGA_MHC`, default off).
- Availability: vLLM image aiter 0.1.29 has `aiter/ops/mega_mhc.py` (+ `ops/flydsl/mega_mhc_kernels.py`) [FH A]. SGLang
  image aiter 285579b62: unknown. If absent: (a) overlay only `aiter/ops/mega_mhc.py` + its csrc (`mega_mhc*.cu`) + JIT
  recipe into `/sgl-workspace/aiter` (aiter `compile_ops` JIT, gfx950 build); (b) vendor the HIP source into SGLang's
  `load_jit` like `mhc_boundary_gfx95.cuh`. A full aiter upgrade is not advised: SGLang's MoE/MLA/indexer paths pin aiter
  APIs of 285579b62 [2H].
- Expected: up to ~14.6 ms/step (~2.9% of a 510 ms step), if in-model mega time matches vLLM's ~428 us [2H hypothesis].
- Effort: ~1-2 days code + JIT bring-up; small surface (one function + weight pack + env).
- Risks: (1) numerics: aiter uses bf16 hi/lo operands with fp32 accumulate, SGLang's boundary is IEEE fp32 and documented
  bitwise-stable per row -> not bitwise equal, batch-invariant mode must keep the old path; vLLM ships it in production
  (accuracy not checked by us). (2) MXFP8 scale rounding: SGLang `fp8_grid_quant` source is not in our partial copy
  (`kernels/ops/quantization/mxfp8_amd_gfx95.py` missing) -> compare bytes. (3) DSv4.1 ordering: collapse must use the
  carried pre-mix (both contracts say so). (4) Bounded replay: tail seams run inside the replay graph; if mega is used
  there, its per-stream scratch must be prepared on the capture stream first (V `_aiter_ops.py:5678-5709`); start
  eager-only (M >= 1024). (5) HiCache/Mooncake: mHC state is activations only, no pool entry [FH
  model_structure_impl.md:135] -> no interaction expected [2H]. (6) DPA idle ranks: 0-row batches must skip (CUDA path has
  the same guard, upstream #43993).
- Test: (i) op microbench in the SGLang image at T=16384, H=5120, hc=4, real layer weights: current pair
  (hc_boundary_fused_deferred + rmsnorm_with_sinkhorn emit_fp8) vs mega_mhc bf16 / mxfp8, with and without post; outputs
  compared (residual_out, post, comb, next_pre max-abs / SNR; norm and MXFP8 bytes). Also T=1024/4096 and 0 rows.
  (ii) single-node e2e A/B on the same node (synthetic P forward at 16k/rank or colocated bench), env on/off; read the mHC
  bucket from a P trace with `kernels/scripts/mhc_calls.py` and the step time.

### P2. Tune SGLang's existing HIP boundary (no new dependency)
- How: sweep `ctas` (`mhc_boundary_hip.py:654`, now max(6, min(16, ...)) -> 16 at T16384, grid 80x16) and tile/LDS
  settings in `mhc_boundary_gfx95.cuh`; keep bitwise behaviour.
- Expected: bounded by ~580 -> ~350 us on the boundary pass (memory floor estimate) = up to ~9 ms, does not remove the
  204 us second launch [2H]. Effort small (sweep) to medium (kernel edits). Risk low. Test: same microbench.

### P3. Fold Sinkhorn + RMSNorm + MXFP8 into the HIP boundary kernel (in-tree "mega" for ROCm)
- How: needs a cross-CTA split-K completion (counter, last CTA reduces 80 slices, Sinkhorn, then a second pass over the
  row for collapse+norm) - this is what aiter mega_mhc already implements. Expected ≈ P1; effort high (weeks); keeps
  SGLang's numerics if written in IEEE fp32. Only worth it if P1 numerics are rejected.

### P4. aiter Triton `mhc_fused_post_pre_delayed_rmsnorm` (vLLM's non-packed fallback)
- `aiter.ops.triton.fusions.mhc_fused_post_pre_delayed_rmsnorm` [FH V `_aiter_ops.py:5444-5492`]. Availability in
  285579b62 unknown; speed at T16384 never measured by us or in the vLLM trace (not used there). Microbench only if P1 is
  blocked.

### P5. Engram (~0.7 ms)
- Port vLLM's `_engram_lookup_kernel` + `_fused_engram_post_wkv_kernel` structure, or just compare gather bandwidth.
  Low value; list only. Table placement (HIP VMM) is a host-memory/allocator change and separate from kernels.

## 5. Open questions / measurements
1. Does the SGLang image's aiter 285579b62 contain `aiter/ops/mega_mhc.py` and the gfx950 "large" stream kernel?
   `python -c "import aiter.ops.mega_mhc"` in a GPU-less throwaway container of
   `lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111` (as done for `research/aiter_read/`).
2. aiter commit that introduced mega_mhc and the vLLM image's exact aiter SHA (only `__version__ = '0.1.29'` read).
   WebSearch was unavailable in this run (org policy error), so no upstream PR/issue was read; only the local sglang git
   (origin/main up to 2026-11-20): no ROCm mega_mhc, latest AMD mHC commits #50196 (gfx942 aiter mHC), #48065 (weight
   orientation fix), neither in 6be0d75.
3. Accuracy of mega_mhc vs SGLang's IEEE-fp32 boundary on DSv4.1 (user decision; perf phase has no gates).
4. Template bool meaning of `mega_mhc_kernel<...>` (read `mega_mhc*.cu` in the vLLM image).
5. Whether SGLang's `fp8_grid_quant` scale equals aiter's ceil_pow2(amax/448) (read `mxfp8_amd_gfx95.py` in the image).
6. Byte counters for the roofline claim (rocprof on hc_boundary_prefill_kernel vs mega_mhc_kernel at T16384).
7. Engram gather: device vs host-table bound (rocprof / trace of PCIe traffic).
