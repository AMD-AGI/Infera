# ar-capture-copy-in.patch — let SGLANG_AITER_CAPTURE_COPY_IN cover the aiter custom all-reduce

Origin: a teammate's patch (applier script + experiment copy of `custom_all_reduce.py`), 2026-10-23, against an
SGLang v0.5.22-based ROCm image. Desensitized here as a plain unified diff; line numbers refer to that image.

## What
In `python/sglang/srt/distributed/device_communicators/custom_all_reduce.py`, the ROCm branch of the custom
all-reduce dispatch builds aiter's `CustomAllreduce` with
`enable_register_for_capturing=not SGLANG_MEMORY_SAVER_CUDA_GRAPH`, i.e. under CUDA-graph capture the all-reduce
registers the graph-pool input tensor with its peers. The patch reads `SGLANG_AITER_CAPTURE_COPY_IN` (an existing
SGLang env that already does this for aiter custom all-gather / reduce-scatter) and, when it is `1`, builds the
all-reduce with `enable_register_for_capturing=False`, so the captured input is copied into the pre-registered IPC pool.
Unset, behavior is unchanged.

## Why
SGLang's own comment in `parallel_state.py` (for all-gather / reduce-scatter) says the registered path "makes peers
read stale data over IPC on replay (garbage rows / NaN under DP attention + TP MoE on MI355X)". In an aggregated
TP4 + DP4-attention GLM-5.2 deployment, eager EXTEND steps alternate with decode-graph replays and about a quarter of
answers garbled. Measured by the teammate (GSM8K 200 prompts, concurrency 64, v0.5.22, minimal config):
custom AR on 50 garbled; custom AG + RS off but AR kept 50; all-reduce copy-in only (experiment env name
`SGLANG_AITER_AR_CAPTURE_COPY_IN=1`) 0.975 / 0 garbled; copy-in for all three 0.975 / 0; all-reduce copy-in with MTP on
0.980 / 0. The final patch form below reuses `SGLANG_AITER_CAPTURE_COPY_IN`, so setting it to 1 gives the "all three"
variant (measured 0.975 / 0 with the experiment env name; the final env-name form itself was not separately run, it is
equivalent by code read). Second-hand experiment; throughput impact of copy-in not measured.

## How
- Apply to the image's SGLang tree (`patch -p1` from the directory that contains `python/sglang`), or mount a
  patched copy of the file over the image file, then set `SGLANG_AITER_CAPTURE_COPY_IN=1` in the engine env.
- Confirm in the engine log that every rank still prints `Using AiterCustomAllreduce` (custom AR is still on) and
  re-run the real-acceptance gate.
- The teammate's applier anchors on the exact 5-line `return partial(...)` block, is idempotent (marker
  `_infera_ar_capture_copy_in`), deletes the module's stale `.pyc` and fails if the anchor drifted; re-cut on other
  SGLang versions.

## Scope
Needed for aggregated (colocated prefill + decode) serving with DP attention and CUDA graphs on ROCm. A PD decode node
runs no EXTEND steps and was clean with the stock registered path (v0.5.22). It was not tested against the September
v0.5.19 PD speculative-path failure.
