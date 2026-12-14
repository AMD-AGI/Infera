# Patches (both prefill-only, both env-gated and default-off)

Target: SGLang v0.5.22 source tree inside the serving image (`python/sglang/srt/...`). The teammate did not
rebuild the image. Each patched file was bind-mounted read-only over the original in the prefill container
(`PREFILL_MOUNT_EXTRA`), and the env var was set through `PREFILL_ENV_EXTRA`.

## evict-headroom.patch (E1) — measured, kept by the teammate

- What: `mem_cache/unified_radix_cache.py`. Adds a module constant
  `_EVICT_HEADROOM_TOKENS = int(os.environ.get("SGLANG_EVICT_HEADROOM_TOKENS", "0"))`. In `evict_for_alloc`,
  before eviction is split by component type: `if 0 < params.num_tokens < _EVICT_HEADROOM_TOKENS: params =
  replace(params, num_tokens=_EVICT_HEADROOM_TOKENS)`. `replace` is `dataclasses.replace`, which the file already
  uses; the patch adds only `import os`.
- Why: under write_back, an eviction blocks the scheduler until the running forward ends (the write fence), so
  free a larger batch per call. The extra victims are backed up and demoted to host, not dropped.
- How to port to another SGLang version: find the function that converts an allocation shortfall into an eviction
  request, and round the request up to the headroom. Keep it env-gated with default 0. Measure the eviction count
  and duration from `/metrics` before and after.
- Measured: +3.0 % / +2.6 % on the GLM-5.2 4+4 C104 stack (see README Result). The capped-pool correctness gate
  matched the no-patch control.

## no-write-fence.patch (E2) — prepared, never measured

- What: `managers/cache_controller.py`. Adds
  `_NO_WRITE_FENCE = os.environ.get("SGLANG_HICACHE_NO_WRITE_FENCE", "0") == "1"`. In `start_writing`, the
  `device_to_host_stream.wait_stream(write_fence_stream)` call is skipped when the flag is set.
- Why (code-read argument only): the fence's comment says it guards evicted SWA pages of unfinished checkpoints.
  For full-attention models (no SWA), victims have lock_ref 0, so no running request reads or writes them.
- Risk: it changes stream ordering. A backup racing a forward would come back corrupt on load-back. Run it only
  behind the capped-pool gate with two identical long-context passes. Never use it on a model with SWA.
- Value: the 10-28 eviction anatomy puts the fence wait at about 13 % of one eviction, so the teammate dropped it
  in favour of a batched backup (one submit and one sync per eviction), which was not implemented.
