# mHC seam: vLLM integration plan (2026-11-25, Forge round 4 finals)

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

## Candidates to integrate (round 4, `results/r4fin_20261125/SUMMARY.md`)
| op | final (NFS forge/runs/<op>/engine) | kernel-only at live shapes | file |
|---|---|---|---|
| bf16 decode (FFN seam) | 1fcd9fd | 1.12-1.29x (T180-384) | `results/verify_r4fin_bd_20261125/impl/` |
| MXFP8 decode (attn seam) | 1d58a52 | 1.20-1.29x | `results/verify_r4fin_md_20261125/impl/` |
| bf16 prefill | 444f153 | 1.01x at T16384 (1.35/1.71x at T1280/4121) | `results/verify_r4fin_bp_20261125/impl/` |
| MXFP8 prefill | 005083d | 1.00x at T16384 (1.11/1.54x at T1280/4121) | `results/verify_r4fin_mp_20261125/impl/` |

Extra step 0 for these finals: each also changes dispatch inside the harness `run()` (Triton two-launch path for some
shapes, token-range pieces, first-call build). Move that logic behind `mega_mhc(...)` (keyed on num_tokens / out_dtype)
before steps 1-6, then re-run the workset correctness + kernel-only timing on the merged module. Prefill at the live
T16384 shows no gain, so a decode-only overlay is the smaller change.
Security: the candidates load Triton sources by writing them to a shared `tempfile.gettempdir()` path and importing an
existing file there without ownership/content checks (`mhc_ws_tail_kernels`, and in 005083d also `mhc_ws_seam_kernels`).
Any Triton path moved into the serving module must ship as a normal package file (no runtime temp-file import).

## Open
- Whether the merged module keeps the per-op kernel-only gains (not measured yet).
- Whether a decode-regime and a prefill-regime candidate conflict in the same function.
