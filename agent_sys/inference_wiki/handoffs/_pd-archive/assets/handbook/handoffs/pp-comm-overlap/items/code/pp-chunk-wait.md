# pp-chunk-wait.patch (teammate patch "v3", 2026-10-27)

What: two hunks in `python/sglang/srt/disaggregation/prefill.py` of an SGLang v0.5.22-based image (line numbers are
of that image; re-locate them on another version). Only the file paths in the diff header were desensitized.
1. In `process_prefill_chunk`, when pp_size > 1, record a CUDA event on `forward_stream` right before
   `send_kv_chunk(req)` for a non-final chunk, and hand it to the sender as `_early_send_wait_event`.
2. In `maybe_send_cached_prefix_chunk`, record the same event also when pp_size > 1 (it was gated on
   `enable_overlap` only, which is always false under PP).

Why: the Mooncake transfer worker reads device memory outside any CUDA stream. Without a wait event, a non-final chunk
whose forward is still running on `forward_stream` can be RDMA-read before its KV
is written. Per the teammate's code read, the default PP loop hides this because the CPU blocks on send/recv every step;
`SGLANG_PP_COMM_OVERLAP=1` and `--pp-async-batch-depth 1` let the CPU run ahead and expose it.

How (as it ran): the teammate's kit mounted the patched file over the image copy in the prefill container
(read-only bind mount of `prefill.py` to `/sgl-workspace/sglang/python/sglang/srt/disaggregation/prefill.py`).
Equivalent: rebuild the image with the patch.

Evidence (second-hand, teammate experiments with real acceptance):
- clean-k3 + overlap: needle 16k 2/16 -> with v3 16/16; 26k 8/8; smoke cold long prefix passes.
- full llr35 stack + v3: 1319-prompt probe 0.972 with 0 garbled; 16k x 128 needle 64/64, long-prefix GSM8K 63/64;
  100k x 32 16/16 and 16/16.
- perf: llr37 + v3 at C104 = 48,360 tok/s/GPU vs 48,408 (mean of 2) without it, single run, other node pair.
- v1 (recv-side `record_stream(forward_stream)`) and v2 (v1 + send-side `record_stream(comm stream)`) did NOT fix it.

Status: local patch; its upstream status is not recorded in the sources. Open: a separate rare garble (4/200) remains under a
capped prefill pool (300k tokens/stage) with v3, in both test and control.
