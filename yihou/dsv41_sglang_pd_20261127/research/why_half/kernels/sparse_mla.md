# Sparse MLA prefill: vLLM vs SGLang on MI355X (DSv4.1-Flash P, 16k-token steps), port options

Date 2026-11-29. Read-only research; nothing run on a GPU. Tags: [FH] = trace / code / file read by me at the pointer;
[2H] = arithmetic, inference, second-hand. Builds on `../comm/E_noncomm_gap.md` §3 (not redone; refined here).
Paths: `S` = SGLang 6be0d75 `debug/sglang_6be0d75/python/sglang/`; `V` = `../../../../dsv41_vllm_pd_20261119/source/vllm` (7a62ca0);
`VA` = vLLM-image aiter dump `dsv41_kf_20261120/decode_top4/source/usr/local/lib/python3.12/dist-packages/aiter/` (`__version__ = '0.1.29'`).
Scripts (new): `kernels/scripts/attn_seq.py` (per-step attention kernel sequence), `kernels/scripts/layer_groups.py`
(full-layer calls split L0-1 / L2-19); outputs `kernels/scripts/{sgl_tp0,vllm_dp1}_attn_seq.txt`.
WebSearch was unavailable in this session (org policy error), so upstream PR status is from the local sglang git
(`/home/yihou/dev/git.16-19/sglang`, origin/main fetched to 2026-11-20) only.

## 0. Summary
- vLLM P: aiter Gluon `_sparse_mla_fp8_BLOCK_H_64_ROPE_TAIL_0_LAZY_LOG2_8_ADDR64_1_HEAD_BLOCKS_1`, reached via
  `rocm_aiter_ops.triton_sparse_mla_fwd` -> `aiter.ops.triton.attention.sparse_mla.sparse_mla_fwd` on a plain
  per-tensor (unit-scale) fp8_e4m3 KV cache, fp8 QK/PV dots, inverse RoPE + MXFP8 output fused into the store.
  Full layers: L0-1 ~0.52 ms, L2-19 ~1.17-1.19 ms, **22.3-23.2 ms per 16k step** (both ranks) [FH traces].
- SGLang P: aiter OPUS `opus_mla_v4_prefill_a16w16_16mx8_32nx1_kernel` (bf16 q, bf16 KV dequantized into a workspace),
  L0-1 ~1.39 ms, L2-19 ~3.76-3.82 ms, **70.4-71.6 ms per 16k step** (4 ranks), plus a separate
  `aiter::inverse_rope_group_quant` 6.1 ms/step [FH traces].
- Gap at matched load (both 16,384 query tokens per step; per-token work context-independent, §3): **~+48 ms/step
  kernel-for-kernel, up to ~+55 ms if the separate inverse-RoPE+quant is also removable** [2H].
- The vLLM kernel needs an `fp8_scalar` KV source (plain 512-wide e4m3 rows incl. RoPE, one f32 scale). SGLang's pool
  is the V4 packed record. Least invasive port: keep SGLang's pool and its per-layer gather, but gather into an e4m3
  unit-scale workspace instead of bf16, then call aiter `sparse_mla_fwd(..., dot_precision="fp8")` (option P3 below).
  Closest-numerics alternative: aiter OPUS a8w8 v4 (`pa_sparse_prefill_fp8_opus`), which SGLang 6be0d75 already calls
  in its (DSv4.1-blocked) unified_kv path (option P2). Speeds of both at the 16k shape are unmeasured.

## 1. vLLM implementation

### 1.1 Kernels and times (trace `comm/vllm_traces/dp{0,1}*.pt.trace.json.gz`, steps = `execute_context_N(16384)_generation_0(0)`, dur > 100 ms)
| kernel | role | DP1 (10 steps) | DP0 (3 steps) |
|---|---|---|---|
| `_sparse_mla_fp8_BLOCK_H_64_ROPE_TAIL_0_LAZY_LOG2_8_ADDR64_1_HEAD_BLOCKS_1` | encoder L0-19 on all 16,384 tokens | L0-1 523 us, L2-19 1173 us (1033-1277); **22.34 ms/step** | L0-1 529 us, L2-19 1191 us; **23.20 ms/step** |
| same kernel, extra 20 calls in multi-request steps | decoder tail L20-39 when tail rows reach the kernel's prefill path | only in `execute_context_4/5` steps | all 3 steps (`execute_context_3`) |
| `_sparse_mla_fp8_BLOCK_H_32_..._HEAD_BLOCKS_2` + `_sparse_mla_reduce_BLOCK_M_1_HEAD_SIZE_512_NUM_SPLITS_8` | decoder tail L20-39 (128 tokens, single-request steps), split-K | 20 x (8.2 + 4.5) us = 0.25 ms | - |
| `_compute_swa_indices_and_lens_kernel` | SWA index build | 9 calls, 0.10 ms | |
[FH: `kernels/scripts/layer_groups.py`, `attn_seq.py`, `comm/E_scripts/vllm_dp{0,1}.txt`]
- Correction to E §3's "DP0 40 calls x 0.58 ms": DP0's steps are 3-request steps whose 20 tail calls also run the
  BLOCK_H_64 kernel; the 20 full-layer calls cost the same as DP1's (1.19 ms at L2-19) [FH layer_groups.py output].
  Both vLLM ranks run 16,384-token steps in these windows (`execute_context_3(16384)`, `execute_context_1(16384)`) [FH].
- No separate inverse-RoPE kernel and no separate attention-output quant appear between attention and wo_a in the vLLM
  sequence (`attn_seq.py` output) [FH]; the attention store does both (§1.2).

### 1.2 Code path and selection
- Launch flags: `VLLM_ROCM_USE_AITER=1`, `VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA=True`, `--kv-cache-dtype fp8_e4m3`,
  `--block-size 128` [FH `comm/vllm_traces/prefill.cmd`].
- `V/vllm/models/deepseek_v41/amd/rocm.py:627` `self._plain_fp8_kv = kv_cache_torch_dtype == torch.float8_e4m3fn`;
  `:1540` -> `_plain_fp8_sparse_mla` (`V/vllm/models/deepseek_v4/amd/rocm.py:184-226`) [FH].
- `_plain_fp8_sparse_mla` calls `rocm_aiter_ops.triton_sparse_mla_fwd(q, swa_k_cache, ..., kv_lora_rank=512,
  qk_rope_head_dim=0, q_scale=ones, kv_scale=ones, attn_sink, extra_kv_buffer=compressed_k_cache, extra indptr/indices
  (top-k), has_invalid=False, dot_precision="fp8", inv_rope_positions=positions, inv_rope_cos_sin_cache, out_mxfp8)`
  [FH]. Unit q/kv scales are registered by `_register_plain_fp8_kv_scales` (`rocm.py:165-181`, `torch.ones(1)`) [FH].
- `V/vllm/_aiter_ops.py:4059-4157`: FlyDSL is skipped when inverse RoPE / MXFP8 out is requested, so it lands in
  `aiter.ops.triton.attention.sparse_mla.sparse_mla_fwd` [FH]. Gate `is_triton_sparse_mla_enabled` (`:2708-2723`) needs
  `VLLM_ROCM_USE_AITER` and gfx950 [FH].
- aiter side (`VA/ops/triton/attention/sparse_mla.py`): `fp8_scalar` = flat fp8 rows + one f32 scale, "the only format that
  runs dot_precision='fp8'" (docstring, ~:735-760); with an extra segment both must be `fp8_scalar` block caches (:845-873);
  `fp8_dsv4_mla` / `fp8_g64` / bf16+extra route to `_forward_paged` -> `pa_decode_sparse` with bf16 dots (:880-900);
  `_resolve_dot_precision` rejects fp8 dots on a bf16 cache (:234-254) [FH]. Kernel: `VA/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla_fp8.py` [FH import at :15].
- Throughput [2H]: L2-19 work = 2 x (512 + 512) x (128 SWA + 512 top-k) x 64 heads x 16,384 = 1.37 TFLOP; at 1.17 ms
  = 1.17 PFLOP/s.

## 2. SGLang implementation

### 2.1 Kernels and times (trace `traces_v3190/*TP-{0..3}*`, HiCache OFF, bounded replay ON, 16,384 tok/rank/step)
| kernel | role | per call | ms/step |
|---|---|---|---|
| `opus_mla_v4_prefill_a16w16_16mx8_32nx1_kernel<...traits<16,32,512,8,bf16>>` | encoder L0-19 | L0-1 1367-1412 us, L2-19 3755-3818 us (3535-4180) | **70.4 / 71.4 / 71.6 / 70.9** (r0-r3) |
| `aiter::inverse_rope_group_quant_kernel<bf16,bf16,512,64,32,...>` | inverse RoPE + group-32 fp8 quant of attn out, before wo_a | ~150 us (L0-19 ~300 us, tail small) | 6.1 |
| `_dequantize_k_cache_paged_kernel` | V4 record -> bf16 workspace (SWA rows per layer ~8.6 us; compressed history per kv source ~41.7 us) | 8-42 us | 0.26-0.33 |
| `_sparse_mla_BLOCK_M_32_BLOCK_K_64_HEAD_SIZE_512_SPLIT_K_0_MAIN_FMT_FP8_DSV4_MLA_ROPE_SEPARATE_0` | decoder tail L20-39 (128 tokens), aiter `pa_decode_sparse` packed path | 37 us | 0.62-0.75 |
| `_combine_topk_swa_indices_kernel`, `_build_swa_token_ids_kernel`, CSR builder | metadata | | ~0.15 |
[FH: `comm/E_scripts/sgl_tp*.txt`, `kernels/scripts/sgl_tp0_attn_seq.txt`, `layer_groups.py`]
- Throughput [2H]: 1.37 TFLOP / 3.78 ms = 0.36 PFLOP/s at L2-19 (vLLM 1.17). L0-1 (128 SWA keys only): SGLang 1.39 ms vs
  vLLM 0.52 ms (2.7x); L2-19 (640 keys): 3.2x.

### 2.2 Code path
- `SGLANG_OPT_HIP_OPUS_SPARSE_PREFILL` (`S/srt/environ.py:2080`, default False; set true in our s3_pd_lib env per E §3).
- `S/srt/layers/attention/deepseek_v4_backend_hip_radix.py`:
  - `_forward_attention` :3270-3470: `store_cache`, then `_opus_prefill_applies` -> `_forward_prefill_opus`; otherwise
    `flash_mla_with_kvcache_entrypoint(backend=resolve_hip_flashmla_backend())` (`aiter_sparse` on gfx950 =
    `pa_decode_sparse`, `S/srt/layers/attention/hip_flash_mla.py:56-152, 174-186`) [FH].
  - `_opus_prefill_applies` :3106-3134: ratio in {0,1,2}, not draft, extend-without-spec, q >= 1024 rows
    (`_OPUS_PREFILL_MIN_TOKENS`), q bf16 [T,H,512], gfx95, no request_window, **`late_layer_tail is None`** (so decoder
    bounded-replay tail layers never take OPUS), no CP, and history rows <= min(128 x T for ratio 2 / 256 x T for ratio 1,
    2^20) [FH]. Above that cap a forward falls back to the aiter_sparse path (speed at 16k not measured).
  - `_forward_prefill_opus` :3168-3224: builds `SparsePrefillChunkCache` once per forward, `dequantize_k_cache_paged_dsv4`
    of the SWA rows (every layer) and of the compressed history (once per kv-source layer, cached in `_OpusPrefillState`),
    CSR via `combined_to_csr`, `opus_sparse_prefill`, then `_apply_inverse_rope` [FH].
- `S/kernels/ops/attention/dsv4/opus_sparse_prefill_hip.py:72-101` -> `aiter.ops.pa_sparse_prefill_opus.pa_sparse_prefill_opus`
  (bf16 q, bf16 kv, two CSR sources, sink) [FH]. In `VA` that is a deprecated wrapper over
  `mla_sparse_prefill._opus_sparse_prefill` -> `opus_mla_v4_prefill_a16w16_gfx950_fwd` (`VA/ops/pa_sparse_prefill_opus.py:1-28,80-107`,
  `VA/ops/mla_sparse_prefill.py:347-408`) [FH].
- KV record: V4 = 448 fp8 NoPE + 64 bf16 RoPE (576 B) + 8 B UE8M0 (7 scales per 64 + pad), block-split page
  (`S/kernels/ops/attention/dsv4/kv_layout.py:19-110`) [FH]. Dequant to bf16 of this record is exact; the precision of
  SGLang's attention dots equals bf16 of the stored fp8 values [2H].

### 2.3 aiter in the SGLang image
- Image `lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111`, aiter @ 285579b62 (2026-10-17) [FH `../../aiter_moe_tuning.md:3`].
  The local aiter clone (`/home/yihou/dev/git.16-19/aiter`, last 2026-07-21) lacks that commit, no extracted copy exists on
  crusoe NFS (`find /shared_nfs/yihou -maxdepth 6 -name mla_sparse_prefill.py` empty) [FH], so the presence of
  `mla_sparse_prefill_v4/_v41`, `pa_sparse_prefill_fp8_opus`, `ops/triton/attention/sparse_mla.py` and the Gluon
  `sparse_mla_fp8` kernel in that image is **not verified**.
- Indirect [2H]: SGLang 6be0d75 imports `pa_sparse_prefill_fp8_opus` (`S/kernels/ops/attention/dsv4/unified_kv_kernels/runtime.py:901`)
  and `pa_decode_sparse` (`hip_flash_mla.py:102`), and upstream sglang #50997 says "Ported from aiter 285579b62"
  (local git `8d72d2ea11`), consistent with the image aiter carrying OPUS fp8 prefill. No SGLang file imports
  `aiter.ops.triton.attention.sparse_mla` [FH grep].

## 3. Gap per 16k step at matched load
- Matching: both engines' windows are 16,384 query tokens per GPU per step [FH step names]. Per-token sparse-MLA work is
  fixed once context >> 1024 (top-k capped at 512 compressed rows + 128 SWA rows; ratio-0 layers 128 SWA rows) [2H, model
  facts `../L5_model.md` §1]; SGLang per-call time is flat across ranks with ~6x different context [FH E §3], and vLLM
  per-call time is the same on both ranks [FH §1.1]. So kernel time per 16k step is compared directly.
- Full-layer kernel: SGLang 70.4-71.6 vs vLLM 22.3-23.2 -> **+48 ms/step** [2H from FH numbers].
- Tail: 0.62-0.75 vs 0.25 -> +0.4-0.5 ms [2H]. Gather/dequant: +0.3 ms (vLLM reads in place) [2H].
- Inverse RoPE + quant: SGLang 6.1 ms has no separate vLLM kernel [FH]. But E's "kv_write/rope" bucket is at parity
  (SGLang 8.2 = 6.1 inverse_rope_group_quant + 2.0 fused_k_norm_rope_flashmla; vLLM 8.0 = 7.75
  `fusedDeepseekV4FullCacheKernel` x 40 + compress) [FH `comm/E_scripts/*.txt`, `ebucket.py:14`]; what vLLM's 194 us
  fused-cache kernel does relative to SGLang's 50 us one is not established here, so the removable part of the 6.1 ms is
  OPEN. Range: **+48 to +55 ms/step** [2H].
- Every DP rank runs the same attention work, so a reduction lands on all ranks and is not absorbed by rank skew [2H].

## 4. Port options into SGLang (all keep HiCache ON, Mooncake, no MoRI; expected savings are hypotheses)

### P0. Already-in-tree A/B: `SGLANG_OPT_HIP_OPUS_SPARSE_PREFILL=false`
- How: env only. Full layers then take `flash_mla_with_kvcache_entrypoint(backend="aiter_sparse")` -> `pa_decode_sparse`
  on the V4 record, bf16 dots (same kernel family as the tail) [FH :3326-3466].
- Expected: unknown. The tail kernel does 128 tokens in 37 us; any extrapolation to 16k is not evidence. The code comment
  at :151-153 implies OPUS was chosen over this path for >= 1024 rows [FH comment; 2H reading].
- Effort none; risk none (existing path). Test: op microbench at 16k first (it is the same aiter call); e2e only if it beats OPUS.

### P1. bf16 Gluon `_sparse_mla` on SGLang's existing bf16 workspace (no numerics change)
- How: in `_forward_prefill_opus`, replace `opus_sparse_prefill(...)` with `aiter.ops.triton.attention.sparse_mla.sparse_mla_fwd(
  q, kv_buffer=swa_ws.view(R,1,512) ..., qk_rope_head_dim=0, kv_lora_rank=512, dot_precision="bf16", attn_sink,
  extra_kv=compressed_ws.view(R2,1,512), extra_indptr/indices = SGLang's CSR, inv_rope_positions=positions,
  inv_rope_cos_sin_cache=...)`. SGLang's `combined_to_csr` already yields int32 (indices, indptr[T+1]) ragged lists,
  the same contract [FH opus_sparse_prefill_hip.py:46-69; VA sparse_mla.py docstring]. Caveat: with an extra segment a
  bf16 main cache routes to `_forward_paged` (pa_decode_sparse), not the flat `_sparse_mla` kernel (VA :880-886) [FH] -
  so P1 really measures pa_decode_sparse on bf16 rows; the flat bf16 kernel is reachable only without an extra segment.
- Expected: unknown; low priority unless the microbench says otherwise.

### P2. aiter OPUS a8w8 v4 (`pa_sparse_prefill_fp8_opus` = `mla_sparse_prefill_v4`) - closest to current numerics
- How (`S/srt/layers/attention/deepseek_v4_backend_hip_radix.py:3168-3264`, new helper in
  `S/kernels/ops/attention/dsv4/opus_sparse_prefill_hip.py`):
  1. Replace the two `dequantize_k_cache_paged_dsv4(..., out=bf16 rows)` calls (:3196-3203, :3240-3247) with a repack
     kernel that writes the two-pool form the kernel reads: NoPE row 512 B = 448 fp8 + 14 B E8M0 (each of the 7 per-64
     scales twice) + 50 B pad, and a [rows, 64] bf16 RoPE tensor (`S/kernels/ops/attention/dsv4/unified_kv_kernels/layout.py:17-24`
     documents that byte layout and aiter's `pack_v4_nope_scale`) [FH]. The values are copied, not requantized: same
     per-64 scales as the stored record [2H].
  2. Quantize q's 448 NoPE dims to fp8 with per-64 E8M0 in the same 512 B row; keep q RoPE bf16 [FH aiter docstring
     `VA/ops/mla_sparse_prefill.py:690-705`]. A q packer exists for SGLang's DSv4 unified fp8 prefill
     (`S/srt/models/deepseek_v4.py:2737-2800`, `unified_fp8_prefill` branch) [FH] - reuse or adapt.
  3. Call `pa_sparse_prefill_fp8_opus(q_nope, q_rope, comp_nope, comp_rope, topk_csr..., swa_nope, swa_rope, swa_csr..., sink, scale)`
     exactly as `runtime.prefill_fp8_2buff` does (`runtime.py:865-970`) [FH]. Keep `_apply_inverse_rope`.
- Availability: kernel `opus_mla_v4_prefill_a8w8_gfx950_fwd` with an H=64 tile fit `("gfx950","v4_a8w8_16mx8_32nx1")` in
  `VA` (`mla_sparse_prefill.py:268-275`) [FH]; in the SGLang image aiter: expected from the indirect evidence in §2.3, not verified.
- Why not the existing unified_kv path: DSv4.1 rejects "the unified KV layout" (`S/srt/arg_groups/deepseek_v4_hook.py:418-433`) [FH].
- Expected: the kernel time at 16k is unknown; fp8 MFMA rate is 2x bf16 on gfx950, which bounds the dot part only [2H].
  Plausible range 0-35 ms/step saved [2H, unanchored]; the microbench sets it.
- Effort: ~1-2 days (repack + q-pack Triton kernels, plumbing). Risk: q quantization is the only numerics change [2H];
  workspace holds fp8+bf16 rope (smaller than today's bf16); HiCache/Mooncake/KV pool untouched; tail unaffected
  (`late_layer_tail` gate).

### P3. vLLM's kernel on an e4m3 workspace (no KV-pool change) - most direct port of the measured 1.17 ms/layer
- How (same function): gather the V4 record rows into an `fp8_scalar` workspace `[rows, 1, 512]` e4m3 with unit scale
  (dequant V4 -> fp32 -> e4m3, RoPE included), i.e. a variant of `dequantize_k_cache_paged_dsv4` with an fp8 output; then
  `sparse_mla_fwd(q_bf16, swa_ws, swa_indptr, swa_indices, scale, kv_scale=ones(1), q_scale=ones(1), kv_lora_rank=512,
  qk_rope_head_dim=0, dot_precision="fp8", has_invalid=False, attn_sink=sink[:H], extra_kv=comp_ws, extra_indptr/indices=topk_csr,
  inv_rope_positions=positions, inv_rope_cos_sin_cache=cos_sin, out=bf16)` - the argument set vLLM uses
  (`V/vllm/models/deepseek_v4/amd/rocm.py:203-226`) [FH]. CSR must hold no -1 (SGLang's builder drops them,
  `opus_sparse_prefill_hip.py:30-41`) [FH]. Then drop `_apply_inverse_rope`.
- Second step (optional): `out_mxfp8=(data, scale)` to replace `aiter::inverse_rope_group_quant` (6.1 ms) - only if
  SGLang's wo_a fp8 path (`deepseek_v4_wo_a_fp8.py`, aiter e8m0 batched GEMM) can take the MXFP8 tensor and scale layout;
  not checked.
- Availability: `aiter/ops/triton/attention/sparse_mla.py` + `_gluon_kernels/gfx950/attention/sparse_mla_fp8.py` exist in
  `VA` [FH]; in the SGLang image aiter: unknown. If absent: overlay those Python/Gluon files (plus `pa_decode_sparse`
  helpers they import, `VA` :17-23) from aiter 0.1.29, which requires the image's Triton to compile Gluon gfx950 (unknown).
- Expected: if the kernel runs as in vLLM, 70.9 -> ~22.5 ms: **~-48 ms/step**, plus up to -6 ms with the MXFP8 store [2H].
  The fp8 gather adds what the bf16 dequant costs today (0.3 ms) or less [2H].
- Numerics: unit-scale e4m3 of the latent incl. RoPE, fp8 dots, as llying's vLLM; differs from SGLang's per-64-scaled
  NoPE + bf16 RoPE. Values beyond e4m3 range saturate; accuracy effect not measured (perf phase skips gates; user decision).
- Effort ~1 day for the call swap + fp8 gather. Risk: Triton/Gluon availability in the image; correctness of index
  semantics (global row ids into the workspace, `[nb, block=1, 512]` view, VA :47-75); HiCache/Mooncake/KV pool untouched;
  bounded-replay tail unaffected.

### P4. Full vLLM-style plain fp8 KV pool on HIP (read in place) - needs user decision
- How: SGLang already has a `UNIFORM_FP8` pool (512 e4m3, unit scale) with a Triton writer `fused_k_norm_rope_uniform_fp8`
  (`S/kernels/ops/attention/dsv4/kv_norm_rope_store.py:57`), but only for `--dsv4-attn-backend trtllm`
  (`S/srt/mem_cache/deepseek_v4_memory_pool.py:1109-1117`, `select_dsv4_kv_layout` :210-245) [FH]. Enable it on HIP with
  aiter_sparse, read SWA + compressed caches in place with `sparse_mla_fwd` fp8_scalar (as P3 without the gather), and
  make D's decode read the same pool (today `swapab_attention` / `_fold_lengths_for_aiter_sparse` are gated on the V4
  record, :3404-3446 [FH]).
- Changes the KV bytes Mooncake moves (584 -> 512 B per row) and the HiCache host layout on both P and D: **flag for
  the user**, per the constraints. Expected beyond P3: the ~0.3 ms gather, plus KV capacity [2H]. Effort high.

### P5. OPUS v4.1 (`mla_sparse_prefill_v41`, a8w8 or a8w4 NVFP4 prefix)
- Needs V41 rows (512 fp8 + 16 E8M0 per 32, or NVFP4 prefix) [FH `VA/ops/mla_sparse_prefill.py:13-17, 770-800`]: either
  `SGLANG_DSV4_KV_LAYOUT=v41` (KV format change on P and D, Mooncake bytes, swapab gate; accepted on gfx950 with aiter_sparse,
  `deepseek_v4_memory_pool.py:226-241` [FH]) or a V4->V41 requant in the workspace (RoPE goes to fp8). No SGLang caller
  exists [FH grep]. Availability in the image aiter unknown. Listed for completeness; P2/P3 come first.

### Upstream status (local git only)
- No sglang commit after 6be0d75 on origin/main (to 2026-11-20) changes the gfx950 DSv4 sparse prefill: `git log
  6be0d75..origin/main -- .../dsv4/ .../deepseek_v4_backend_hip_radix.py .../hip_flash_mla.py` shows #48064 (aiter Gluon
  paged prefill for **gfx1250** only), #50512 (extend slot gather), #41382 (gfx1250 retune), CUDA items [FH]. #50997
  (gfx950 sparse MLA prefill for DSA) is H <= 16, 656 B rows - not DSv4's 64 heads [FH `git show 8d72d2ea11`].
  Newer PRs after 11-20: not checked (WebSearch unavailable).

## 5. Tests
1. Op microbench, SGLang image, one MI355X GPU, shape: q [16384, 64, 512] bf16, sink [64] fp32, scale as model;
   case A ratio 0: 128 SWA rows/token from ~16.5k SWA rows; case B ratio 2: 128 SWA + 512 top-k into ctx/2 compressed
   rows, ctx in {64k, 128k, 214k}; random top-k. Candidates: current a16w16 OPUS (expect ~1.4 / ~3.8 ms per the trace),
   P0 pa_decode_sparse V4 record, P1, P2 a8w8 v4 (+ repack + q pack), P3 Gluon fp8 (+ fp8 gather; target ~0.52 / ~1.17 ms),
   P5 if importable. Report kernel time and the pre/post kernels (gather, q pack, inverse RoPE/quant), and output error vs
   the bf16 reference (fp32 torch) for P2/P3. First command in the image:
   `python -c "import aiter; from aiter.ops.pa_sparse_prefill_opus import pa_sparse_prefill_fp8_opus; from aiter.ops.triton.attention.sparse_mla import sparse_mla_fwd"`.
2. Single-node e2e A/B, same node, same image, SGLang P with HiCache ON, Mooncake, bounded replay ON: baseline env vs the
   option flag; metric = P step time per 16k (torch trace, same `layer_groups.py`) and prefill tok/s/GPU; 2 repeats each
   (pd-agentx-tuning noise rule). Only options that pass step 1 by a clear margin go here (KF hand-off bar 1.5x per op).

## 6. Open questions
- Does the SGLang image aiter (285579b62) export `pa_sparse_prefill_fp8_opus` / `mla_sparse_prefill_v4/_v41` and
  `aiter.ops.triton.attention.sparse_mla` with the Gluon fp8 kernel, and can its Triton compile Gluon for gfx950? (one
  import line in the image, §5).
- Kernel times at the 16k shape of P0/P1/P2/P3/P5 (only the vLLM kernel inside vLLM and OPUS a16w16 inside SGLang are measured).
- Accuracy of unit-scale e4m3 KV + fp8 dots (P3/P4) on DSv4.1 vs SGLang's current numerics (user decision; no gate in perf phase).
- Whether SGLang's wo_a fp8 GEMM can consume the kernel's MXFP8 output (would remove the 6.1 ms inverse_rope_group_quant),
  and what vLLM's `fusedDeepseekV4FullCacheKernel` (7.75 ms/step) covers vs SGLang's `fused_k_norm_rope_flashmla` (2.0 ms).
- How often a production P step exceeds the OPUS history cap (n_req x max_seq/2 > 2^20 rows for ratio 2) and falls back to
  aiter_sparse; needs a P log/trace with HiCache ON at c768.
- vLLM's tail runs split-K decode-style kernels (0.25 ms/step) vs SGLang's 0.75 ms; small (<0.5 ms), not pursued.

### P6 (added 2026-11-29 12:20Z). aiter Gluon `sparse_mla_fwd` KIND="fp8_dsv4_mla" read in place from SGLang's V4 pool
Code read, first-hand:
- SGLang V4 pool (`SGLANG_DSV4_KV_LAYOUT=v4`, the HIP default): one uint8 row per page,
  `[num_pages, ceil(page_size*584/576)*576]` [FH: S/srt/mem_cache/deepseek_v4_memory_pool.py:311-343].
  Within a page: token t's 576 B data row at `t*576` (448 fp8 nope then 64 bf16 rope), then the scale region at
  `page_size*576`, 8 B per token (7 UE8M0 per-64 scales + 1 pad) [FH: S/kernels/ops/kvcache/dsv4_main_kv_store.py:88,
  156-175 (`s_offset_nbytes_in_page = page_size*(nope_dim + rope_dim*2)`, PADDED_SCALE_ELEMS_PER_TOKEN = 7+1)].
- aiter image `sparse_mla.py` KIND "fp8_dsv4_mla": "576 B data rows + an 8 B UE8M0-per-64 trailer after the block's rows
  (7 scales + 1 B pad)"; scale address `blk*cs0 + (TOK_U8 << SHIFT) + pos*SCL_TRAILER_U8` with page stride cs0 taken from
  the tensor, BLOCK_SIZE required to be a power of two [FH: aiter_img_src/ops/triton/_gluon_kernels/gfx950/attention/
  sparse_mla.py:25-28, 1732-1760].
- Page size 256 on the SWA pool [2H: 149,760 B/page item = ceil(256*584/576)*576, model_structure_impl.md:91].
=> The byte layouts match (page padding is absorbed by cs0): no repack, no workspace dequant, no KV-pool/Mooncake/HiCache
change, and the numerics stay the cache's own fp8+UE8M0 (no extra quant step). This removes P3's e4m3 workspace pass.
OPEN, to settle by op bench at the 16k-row P shape before any e2e use: (a) whether the kernel's index/indptr form and the
extra_kv (SWA window) segment map onto SGLang's top-k indices + window for the encoder full layers; (b) compressed-pool
layers (c4/c128 pages = 64/2 tokens) - same KIND or not; (c) dot_precision bf16 vs fp8 accuracy vs the OPUS bf16 path
(op-level max/mean error vs the current kernel output, then GSM8K-200); (d) speed vs vLLM's 1.17 ms/layer.
- **Correction 12:40Z: P6 == P0.** `sparse_mla_fwd` routes fp8_dsv4_mla to `pa_decode_sparse` (aiter_img_src/ops/triton/
  attention/sparse_mla.py:81-85, 640-660), and SGLang already calls `pa_decode_sparse` directly on the V4 pool view
  (`k_cache.view(uint8).squeeze(2)`, single split for large n) [FH: S/srt/layers/attention/hip_flash_mla.py:102-140]; P0
  (`SGLANG_OPT_HIP_OPUS_SPARSE_PREFILL=false`) is exactly that path for the full layers. The byte-layout match above only
  confirms why that path needs no workspace. The next action is P0's op bench / same-node A/B, not a new port.

### P0 result (2026-11-29 14:50Z, first-hand trace; e2e score pending)
- s12-v3184-p0nopus (SGLANG_OPT_HIP_OPUS_SPARSE_PREFILL=false) P trace vs s12-v3248b-base P trace (same image, 8 x 16,384-token
  steps; scripts/analysis/mlacmp.py): full-layer kernel OPUS `opus_mla_v4_prefill_a16w16_16mx8_32nx1` 70.8 ms/step ->
  Gluon `_sparse_mla_BLOCK_M_64_BLOCK_K_64_HEAD_SIZE_512_SPLIT_K_0_MAIN_FMT_FP8_DSV4_MLA` 66.0 / 65.2 ms/step (TP0/TP1)
  + BLOCK_M_16 variant 2.9 -> ~-2.5 ms/step. vLLM full layers ~22.5 ms/step: P0 closes ~5% of the ~48 ms gap.
- GSM8K-200 0.865 vs base 0.885 (4/200, within noise).
- Reading [2H]: the bf16-dot Gluon kernel on V4 records runs at OPUS speed; vLLM's speed comes with fp8 dots on a plain e4m3
  workspace/pool (P3/P4). Next candidate is P3 (e4m3 workspace + dot_precision fp8), op bench first.

### P3 op bench (2026-11-29 15:40Z, first-hand, v3-184, image aiter; scripts/analysis/p3_opbench.py, results NFS runs/p3_opbench_v3184/)
Synthetic: 16,384 queries, top-k 512 (main) + window 128 (extra segment), sink, 262,144 rows per segment, 20 iters.
| heads | A bf16 ws, bf16 dots | B e4m3 fp8_scalar ws, fp8 dots | C e4m3 ws, bf16 dots | B rel-L2 vs A |
| 64 | 3.35 ms | 2.35 ms (-30%) | 2.79 ms | 3.8% |
| 32 | 2.37 ms | 1.57 ms (-34%) | 1.82 ms | 3.8% |
- With the inverse-RoPE epilogue, B/C are refused by the image aiter: "the inverse-RoPE / MXFP8 output epilogue needs a
  DeepSeek-V4 cache, got fp8_scalar" -> P3 in this image needs a separate inverse-RoPE pass (SGLang already has one,
  `aiter::inverse_rope_group_quant` 6.1 ms/step) or a newer aiter (vLLM's 0.1.29 passes inv_rope with fp8_scalar).
- x20 full layers at H=64: ~67 -> ~47 ms/step (-20 ms) [2H arithmetic]; traces today 69-71. vLLM ~22.5 ms/step is not
  shape-matched (its heads/tokens per call unverified), so the rest of the gap is OPEN. Error is on random data only.

### P3 in the engine (2026-11-29 17:20Z, first-hand, same job v3-059 339336)
- Overlay overlays/p3_fp8 (md5 687f8eb5) + SGLANG_DSV4_P3_FP8_SPARSE_PREFILL=1, confirmed in the P container.
- P traces, 8 x 16,384-token steps (mlacmp.py): base OPUS 69.7 ms/step -> P3 `_sparse_mla_BLOCK_M_64_..._MAIN_FMT_FP8_SCALAR` 46.6/45.9
  + BLOCK_M_16 1.8 = 48.4/47.7 ms/step (-21.5); whole step 501.0 -> 482.5/481.8 ms (-3.8%, includes the e4m3 cast cost).
- GSM8K-200 0.88 (176) vs base 0.91 (182): within noise. E2E score pending. Remaining gap to vLLM's ~22.5 ms/step: ~25 ms (OPEN:
  shapes not matched; candidates: kv_splits policy, BLOCK_M, the separate inverse-RoPE pass 6.1 ms, cast pass).
- Remaining-gap candidates from vLLM's call site [FH code: V/vllm/models/deepseek_v4/amd/rocm.py:184-226 `_plain_fp8_sparse_mla`;
  effect sizes unmeasured]: (1) segment order - vLLM main = SWA (window), extra = compressed top-k; P3 keeps OPUS's order (main =
  compressed). (2) kv_splits - vLLM uses aiter's occupancy default; P3 forces kv_splits=1. (3) epilogue - vLLM fuses inverse RoPE +
  MXFP8 store (out_mxfp8), P3 keeps SGLang's separate pass (image aiter refuses the epilogue on fp8_scalar). (4) vLLM reads its fp8
  caches in place (no gather/cast pass). Next op bench: p3_vs_opus.py variants for (1) and (2) - no new code path, minutes on 1 GPU.
