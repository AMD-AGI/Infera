"""UMBP restores that start while the prefill's batch is full: the portable core of vllm#65597 ("in-flight KV loads
with DRAM promotion fallback", open, 11-12) as a runtime patch (12-01, AUS).

Snapshot state (9c1d45c2): UMBP loads are already asynchronous -- get_num_new_matched_tokens returns load_async=True
(forced for DSV4.1's several KV cache groups), the request waits in WAITING_FOR_REMOTE_KVS while the batch runs.
But the load only STARTS when the admission loop reaches the request with a free running slot and token budget; on P
the 16384-token budget is usually spent on running prefill chunks, so a UMBP hit waits for budget, then waits again
for its own load (LOG a07: "P queue time is mostly waiting for UMBP loads"). The core scheduler already has the fix
for P/D pulls: --max-num-inflight-kv-loads N lets requests the connector `may_load_async` start their loads from
`async_kv_waiting` while the batch is full (loads_only admission, capped at N requests holding blocks for a load).
UMBPStoreConnector does not declare may_load_async (the base default is the P/D do_remote_prefill flag), so UMBP hits
never take that path. vllm#65597 adds UMBPStoreConnector.may_load_async = enable_lookup and load_async (and
early_restore); this module adds exactly that.

Not ported (and why):
- Low-priority background copies (set_load_priority -> BlockLoadBatch.is_background -> batch_get_ranges_into_ptr(...,
  copy_mode="low_priority")): needs MORI's native gather copy_mode (ROCm/mori#986), which MORI v1.2.3.post1 in the
  image is not known to have (umbp_touch_gpu_hits logs "copy_mode=" from the client's signature), plus two core
  scheduler hooks. Without it the early copies run on the normal copy path.
- SSD -> DRAM promotion (prefetch_waiting_requests, batch_prefetch): we have no SSD tier.

Behaviour to expect: with the option, every new P request goes to async_kv_waiting (may_load_async is per connector,
not per request, as upstream); admission order between waiting / async_kv_waiting stays arrival order. In loads_only
mode the head request must be a UMBP hit to start a load; a miss (or a request whose hit is all GPU) at the head stops
early loads for that step (head-of-line, same as the core path for P/D). Each early load holds its GPU blocks before
it runs: N bounds that against the P GPU prefix cache (c832 is prefix-cache bound, R3).

Enable: VPD_UMBP_EARLY=1 on the prefill leg AND --max-num-inflight-kv-loads N in P_ARGS_X (without it the scheduler
never consults may_load_async; the first consult logs "[umbp_early_load] ... consulted (max_num_inflight_kv_loads=N)",
so no such line = the flag is missing). Loaded through umbp_early_load.pth.
Watch: P log "KV fetch: .. waiting to start, .. in progress, .. completed waiting" counts (RustFrontend log_stats),
TTFT mean / p50, P queue time, P prefix-cache hit (blocks held by loads), P full-step tokens (should not drop).
"""

import os
import sys
import threading

_ON = os.environ.get("VPD_UMBP_EARLY") == "1"
_TARGET = "vllm.distributed.kv_transfer.kv_connector.v1.umbp.connector"
_find_guard = threading.local()
_warned = [False]


def _patch(m):
    cls = m.UMBPStoreConnector
    if getattr(cls, "_vpd_early_patched", False):
        return

    def may_load_async(self, request):
        cs = getattr(self, "connector_scheduler", None)
        if cs is None:
            return False
        if not _warned[0]:
            _warned[0] = True
            try:
                from vllm.config import get_current_vllm_config

                n = get_current_vllm_config().scheduler_config.max_num_inflight_kv_loads
            except Exception:  # noqa: BLE001
                n = "?"
            sys.stderr.write(f"[umbp_early_load] pid {os.getpid()}: may_load_async consulted "
                             f"(max_num_inflight_kv_loads={n})\n")
        return bool(cs.enable_lookup and cs.load_async)

    cls.may_load_async = may_load_async
    cls._vpd_early_patched = True
    sys.stderr.write(f"[umbp_early_load] patched {_TARGET}.UMBPStoreConnector.may_load_async in pid {os.getpid()} "
                     f"(needs --max-num-inflight-kv-loads)\n")


if _ON:
    if _TARGET in sys.modules:
        _patch(sys.modules[_TARGET])
    else:
        import importlib.abc

        class _Finder(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                if fullname != _TARGET or getattr(_find_guard, "on", False):
                    return None
                _find_guard.on = True  # other hooks on this module that ask every finder must not re-enter this one
                try:
                    for finder in sys.meta_path:
                        if finder is self or not hasattr(finder, "find_spec"):
                            continue
                        spec = finder.find_spec(fullname, path, target)
                        if spec is not None:
                            break
                    else:
                        return None
                finally:
                    _find_guard.on = False
                loader = spec.loader
                orig_exec_module = loader.exec_module

                def exec_module(module):
                    orig_exec_module(module)
                    try:
                        _patch(module)
                    except Exception as e:  # noqa: BLE001
                        sys.stderr.write(f"[umbp_early_load] patch of {fullname} failed: {e!r}\n")

                loader.exec_module = exec_module
                return spec

        sys.meta_path.insert(0, _Finder())
