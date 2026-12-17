# patches-fp4dispatch: MXFP4 dispatch + one packed all-gather per MoE layer (decode)

Port of vLLM fork #15/#16 (`VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH[_PACK]`) to SGLang 22b626be16 for GLM-5.2-MXFP4
on MI355X, decode role only. Switch: `SGLANG_HIP_DP_ROUTED_MXFP4_GATHER=1` (default off). Config:
`config/B0bestixpggdf-fp4idx-tk-fp4d.env` (= tk + 4 decode mounts + the switch; no container path mounted twice).

## What AITER (581579ab51) does with the W4A4 MoE input

* Quark MXFP4 MoE -> aiter runner -> `aiter.fused_moe` (Silu, `per_1x32`, fp4x2 weights, gate_mode SEPARATED).
  Activation quant = MXFP4: e2m1 packed 2/byte (low nibble = even element), one e8m0 per 32, **RoundUp** scale
  `ceil_pow2(amax/6)` (amax floored at 1e-10), RNE elements; scales unshuffled per token, then sorted/swizzled by
  `mxfp4_moe_sort` (`fused_dynamic_mx_quant_moe_sort`: fused quant+sort for M <= 227, else `per_1x32_mx_quant_hip` +
  sort).
* Kernels by gathered M (glm5_fp4_tuned_fmoe.csv): M 2..128 -> block_m 16 `flydsl_mxmoe_g1_a4w4_*_f16in` (reads bf16,
  quantizes **inline**; aiter rejects fp4 input for them); M 256..1024 -> `flydsl_moe1_afp4_wfp4_*` (pre-quantized
  A). For the latter `fused_moe_2stages` already has a passthrough: fp4x2 hidden + `a1_scale` -> only
  `mxfp4_moe_sort_fwd` on the scales. SGLang's aiter pre-permute already forwards an fp4x2/e8m0 pair as `a1_scale`
  with bf16 output. **No aiter / runner change needed.** One SGLang blocker: `FusedMoE.forward_impl` slices its
  output to `hidden_states.shape[-1]` (= H/2 for fp4x2), so fp4 rows go through `run_fp4_experts` (same dispatch /
  run_moe_core / combine, no slice).

## Design (routed_mxfp4_gather.py)

MAX_LEN decode/verify, every MoE layer except NextN:
1. route the local rows with the same router forward_normal uses (`_gate_and_topk`; smallm GLM router only when the
   gathered batch would have used it) -> ids int32 [R,9] (incl. fused shared slot 256), weights fp32;
2. `dynamic_per_group_scaled_quant` (the MoE's own quant) writes fp4 + scales **directly into the registered aiter
   AG pool**; `_stage_meta_kernel` adds ids/weights and blanks pad rows (zero fp4/scale, ids 0..8, weight 0);
3. one `all_gather_reg` of the chunk `[fp4 R*H/2 | e8m0 R*H/32 | ids R*36 | w R*36]` (3,336 B/row vs 12,288);
4. `unpack_rows`: **fp4 mode** (fp4 + e8m0 into fused_moe) when aiter's own `get_2stage_cfgs` lookup says the bf16
   and fp4 calls select the same pre-quant kernels; else **bf16 mode** (rows dequantized exactly to bf16 for the
   inline-quant kernels; RoundUp makes re-quantization value-identical - tests/ proves it on 20k groups).
Collective layout does not depend on the mode; all skip decisions use rank-uniform state.

Shared expert: GLM fuses it (`num_fused_shared_experts=1`, expert 257th slot, TP-sharded like the routed experts) so it
rides along as top-k slot 9; `SGLANG_DP_SHARED_EXPERT_LOCAL` (runs a *separate* TP1 shared MLP on local rows) is a
no-op for GLM and not required; a separate non-local shared expert is skipped.

Skipped with a one-time warning: SUM_LEN / extend batches, NextN draft layer, attn TP/CP, EP>1, world DP gather,
hash / vision routing, gluon backend, non-aiter runner, MXFP8 activations, non-MXFP4 weights, non-SiLU/clamped act.
`SGLANG_HIP_DP_ROUTED_MXFP4_PREQUANT=0` forces bf16 mode everywhere.

## Hook point (fixed 12-08 after the first gate)
The first version hooked only `moe_transport.MoeRowTransport`, which only DeepSeek-V4 uses. GLM-5.2 runs
`DeepseekV2DecoderLayer` (no row transport): its FFN entry under attention DP is
`layer_boundary/prepare._reduce_update_read_dp_gather` -> `layer_boundary/ops.dp_gather` -> plain
`dp_gather_replicate`. So the gate never reached the patch and logged nothing. (The same holds for
`SGLANG_HIP_DP_FUSED_PAD_GATHER`: `dp_gather_replicate_zero_pad` is called only from moe_transport, so it does
nothing for GLM; `SGLANG_HIP_DP_MASK_PAD_TOPK` only acts with EP > 1.) Now the decoder layer wraps
`ffn_boundary.prepare` in `ffn_moe_scope(self.mlp)`, and `ops.dp_gather` takes that pending MoE and, when
`routed_mxfp4_gather_applies`, does the routed MXFP4 gather and returns the MoE input. A prepare that does not go
through `ops.dp_gather` logs once. Visibility: INFO at import when enabled, INFO "routed MXFP4 gather active on
layer N" on first use, INFO "<M> gathered rows -> fp4/bf16 mode" per M, a one-time WARNING for each skip reason,
including `dp_padding_mode is None`.

## Files (package-relative; whole files)
* `srt/layers/layer_boundary/ops.py` (22b626be16 + `dp_gather` hook)
* `srt/models/deepseek_common/amd/routed_mxfp4_gather.py` (new)
* `srt/models/deepseek_common/moe_transport.py` (22b626be16 + MXFP4 branch before the MXFP8 one; DSV4 transport only)
* `srt/models/deepseek_v2.py` (22b626be16 + `_forward_routed_prequant` handles fp4 / bf16 rows + `ffn_moe_scope`)
* `sglang-fp4dispatch-on-22b626be16.diff`, `tests/test_fp4dispatch_cpu.py` (pure Python: layout, gather/unpack index
  math, e2m1 decode, bf16-mode losslessness, file parse)

## Expected gain
Current per layer at 64 rows/rank (M 256): AG ~20 us (R trace: 77 aiter allgather = 1.52 ms/step) + quant/sort ~5-8 us.
New: AG ~6-8 us + local quant ~2-3 + meta ~2 + unpack ~3 + scale sort ~2. Estimate **-10..15 us/layer x 75 =
0.8-1.2 ms/step (~2-3% of 41 ms)**; bf16 mode (<=128 gathered rows) saves only the AG bytes.

## Risks
* Router GEMM on R vs 4R rows may pick another tgemm kernel -> top-k flips. The first bench saw 5/28/21 mismatched
  rows at 16/56/64 tokens/rank (synthetic bf16 router), with output diff 4.47 against a 4.15 old-vs-old noise floor.
  Not bit-exact; judge by GSM8K / acceptance in the gate.
* Atomic stage2: outputs not bitwise-deterministic even today; bench reports old-vs-old noise floor.
* aiter probe uses private `get_2stage_cfgs` args; any failure falls back to bf16 mode (safe, smaller gain).
* +2 launches/layer (meta, unpack); expert-distribution recorder sees local rows only.
* Untested on GPU; CUDA-graph warmup path relies on `aiter_all_gather_staged` (same as FUSED_PAD_GATHER).

## Test plan
1. `python3 -I tests/test_fp4dispatch_cpu.py` (done, PASS).
2. `scripts/bench_fp4dispatch.sh fp4d-bench` (4 GPUs, T=16/56/64): new < old, id mismatches ~0, max|diff| at noise
   floor, no NaN; check the logged mode (16 -> bf16, 56/64 -> fp4).
3. Gate: fp4d config smoke + GSM8K + acceptance + cold long-prefix (16k/66k/130k x 8); grep decode log for
   `ROUTED_MXFP4_GATHER` mode/skip lines.
4. C136 score vs same-node tk baseline; check decode per-rank tok/s and step time.
