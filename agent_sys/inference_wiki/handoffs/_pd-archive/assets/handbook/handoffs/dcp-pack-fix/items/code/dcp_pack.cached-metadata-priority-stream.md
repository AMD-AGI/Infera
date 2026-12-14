# dcp_pack.cached-metadata-priority-stream.patch

What: the prefill-side change to SGLang `python/sglang/srt/disaggregation/common/dcp_pack.py`
(`try_pack_dcp_src`) at overlay commit 93034eba91 that ran as dcpx9 (mode 1) and dcpx10 (mode 2).

- Mode 2 (kept): row indices staged pinned + non_blocking on a priority -1 stream; per-layer metadata
  (pointer, row bytes, byte prefix, source row stride) built once per (device, pointers, widths, source widths)
  key and kept on the device; a Triton kernel computes the pack offset as prefix x num_rows, so the cached
  metadata is independent of the row count; no `wait_stream(default_stream)`.
- Mode 1: same index staging, no default-stream wait, stock kernel wrapper (which still builds metadata per call).
- Stock path kept unchanged as the fallback.
- `gather_stream.synchronize()` stays: the pack buffer is reused peer after peer.

Why: the stock path did a pageable H2D of the row indices and another of the metadata on every call and made the
gather stream wait on the default stream, so every pack queued behind the prefill forward (77.6 ms per pack in
service vs 0.66 ms kernel time on an idle GPU; 91 % of send time).

How: mount the patched file into the prefill container only; set the gate env to 2. Stats are separate (log-only
wrappers in the Mooncake conn); see `items/command`.

Desensitization edits relative to the file that ran: the local gate env var and helper names were renamed
(`DCP_PACK_NOWAIT`, `_pack_rows_kernel`, `_copy_rows_cached`, `_hp_stream`), and the log-only sub-timers
(index / launch / sync accumulators) were removed. The hunk line counts are approximate; apply by hand or
regenerate against your tree.

Correctness: kernel output byte-equal to stock at 1 / 777 / 8192 rows on one GPU. Ordering without the
default-stream wait is NOT proven for early cached-prefix sends under a PP prefill with overlap off. The upstream
draft (sglang #46819) keeps the wait and caches metadata per pack buffer instead of in a module dict.
