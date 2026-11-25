# mHC seam: vLLM integration plan (draft 2026-11-25, finals of Forge round 3 pending)

## Call path in the serving image (code read, vLLM 9c1d45c2 [F])
- `vllm/model_executor/layers/mhc.py:427` (`MHCPreDelayedOp.forward_hip`) -> `rocm_aiter_ops.mhc_mega_post_pre_delayed_rms_norm`
  (bf16, FFN seam) / `..._mxfp8` (attention seam when `fused_wqa_wkv` takes MXFP8) -> `rocm_aiter_ops._mega_mhc_seam`
  (`vllm/_aiter_ops.py:5604-5690`) -> `aiter.ops.mega_mhc.mega_mhc(...)` with `w_preshuffle_bf16=True`,
  `out_dtype`, `scale_row_major`, and `sublayer_out/post_layer_mix/comb_res_mix/residual_out` when the post is fused.
- Scratch: `mega_mhc_prepare_stream` warms the per-stream split-K scratch before graph capture (graphs capture the call).

## What a Forge candidate is
- A full copy of `aiter/ops/mega_mhc.py`: the aiter module (Python wrapper `mega_mhc` + inline HIP source compiled by the
  aiter JIT) followed by the workset's `run()` entry point (`# ----- entry point (kf workset)` and below).
- Only the module part is a serving change. The workset tail (`_weights`, `_pack*`, `_SIDE`, `run`, packing Triton kernels)
  is harness and is never shipped.
- Changes seen so far are of three kinds: (a) launch configuration in the Python wrapper (e.g. CU-count based grids),
  (b) edits to the embedded HIP source (fusions into the Mega-MHC kernel), (c) a replacement path (Triton seam).
  (a)/(b) keep the `mega_mhc` signature; (c) must be wrapped behind the same signature.

## Integration steps (per accepted op)
1. Diff the candidate against the baseline module part only; confirm the `mega_mhc` signature and return tuple are
   unchanged (vLLM unpacks 5 outputs; MXFP8 path unpacks `(norm, values, scales)`), and no new argument is required.
2. Merge the bf16 and MXFP8 candidates into ONE module (vLLM loads a single `aiter.ops.mega_mhc`): keep each candidate's
   change under its `out_dtype` branch; decode and prefill candidates must coexist (select by num_tokens if they differ).
3. Overlay in the PD kit: copy the merged module over `aiter/ops/mega_mhc.py` in the engine container
   (kit `pd/vllm-overlay/` mechanism; JIT cache dir must not keep the old `module_mega_mhc_*` .so — new name or clean cache).
4. Graph safety: run with CUDA graphs (decode) and confirm `mega_mhc_prepare_stream` still allocates what the new code
   needs before capture (any new buffer must be allocated there, not inside the captured call).
5. Correctness in-engine: workset `run_correctness.sh --impl` on the merged module + a short GSM8K-style smoke on the PD
   stack (bitwise is not expected; same gates as the workset, SNR >= 30 dB).
6. Hand-off to the PD leader (e2e is the leader's, not the kf teammate's): the merged module, its overlay recipe and the
   expected ceiling. Expected ceiling from the profile: prefill mHC share 4.5% and decode 2.4% of GPU kernel time, so a 1.3x
   seam gives at most ~1% prefill / ~0.6% decode kernel time — likely inside run-to-run noise (the leader decides whether an A/B is worth a run).

## Submission constraint (InferenceX, read 11-24)
The pinned image must run unpatched (waiver otherwise); an official result needs the change upstream in aiter (and a
new vLLM nightly image). An overlay is valid for our A/B only.

## Open
- Which round-3 finals pass independent re-measure (pending ~11:30Z).
- Whether a decode-regime and a prefill-regime candidate conflict in the same function.
