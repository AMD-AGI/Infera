# idlefix-eager-runner.patch — EagerRunner idle batch also inits the active forward-context attention backend

- What: in `EagerRunner._execute_idle` (`python/sglang/srt/model_executor/runner/eager_runner.py`), when
  `forward_batch.batch_size > 0`, after `model_runner.attn_backend.init_forward_metadata(forward_batch)`, call
  `init_forward_metadata(forward_batch)` on `get_attn_backend()` too when a forward context is active and its backend
  is a different object. 2 imports + 4 lines + comment; additive (no behaviour change when the two backends are the
  same object).
- Why: layers read the backend of the ACTIVE forward context. The EAGLE v2 idle draft runs each step under
  `ForwardContext(attn_backend=draft_attn_backend.attn_backends[i])`, while the draft runner's `attn_backend` is the
  draft-extend backend. The step backend therefore kept the `forward_metadata` of an earlier real batch; the DSA
  indexer's k-only path ranked 2048-wide dummy logits with stale lengths (3,804..470,995 in the guard records) and `coop_topk_kernel` read
  past the buffer -> decode "Memory access fault". Reached only with `index_share_for_mtp_iteration=true` (a seedless
  PD batch forces the whole DP group into eager drafting).
- Base: the patch is the port to upstream main `93088901` (compile-checked, never run). The validated version was the
  same change against the v0.5.21-based image tree (sglang `9f5d8712` + image-local diff), bind-mounted over the image
  file (pure Python, no rebuild).
- Evidence: 8 faulting rounds without it; with it dbge6a full A1 0 BAD / 0 MAF (guards on), idxf1a/b/c A1+A2 0 MAF on
  three nodes (C56).
- Upstream: an earlier, broader equivalent exists, sgl-project/sglang #45156 (open as of 2026-10-27); prefer it. Our
  #45483 was closed as its duplicate.
- Limits: only `_execute_idle` was changed and audited; other paths that read a forward-context backend were not
  audited; the per-idle-step cost of the extra init was not measured; the top-k kernel still has no row-bound check.
