"""UMBP: refresh the pool's recency of prefixes the prefill's GPU prefix cache keeps serving -- vllm#70776
(`touch_gpu_hits`, open, 11-30) backported as a runtime patch (12-01, AUS).

Why: on P the UMBP store is write-through (or lazy, c16), and a request whose prefix hits the GPU prefix cache never
looks that prefix up in UMBP, so the pool sees no access for exactly the hottest prefixes. They age in the pool's LRU
and are evicted ahead of colder ones; once the GPU evicts them too, the next turn recomputes them. That is one suspect
for local_compute 3.7% vs the trace's ~3.3% floor at c832 with an 800 GB pool (b04/d04).

What (same as the PR): UMBPStoreConnectorScheduler.get_num_new_matched_tokens records a waiting request's GPU prefix-hit
length; update_state_after_alloc consumes it on admission and queues the pool keys of those blocks (every rank's key,
tail first so the head of the prefix ends most recent, only blocks a store can write -- _store_mask --, skipping a
block queued in the last 5 s); build_connector_meta hands the queued keys once per step to the runtime's touch_async,
one call in flight, at most 65536 keys queued behind it. The standalone runtime calls MORI's UMBPClient.batch_touch
(a recency hint: reads nothing, skips absent keys) on its own thread in batches of 16384 keys. A failed touch is only
logged; it never delays an admission.

MORI dependency: batch_touch is new in MORI main (late Nov 2026). The image's MORI is v1.2.3.post1 (vLLM
Dockerfile.rocm_base; w/scripts/build_umbp_inner.sh) and very likely does not have it; then, as upstream, the option
disables itself with one warning ("touch_gpu_hits is disabled"). The module logs what the image's client has at the
first scheduler start ("[umbp_touch] mori ... batch_touch=..."), so the first run answers the question.
VPD_UMBP_TOUCH_VIA_LOOKUP=1 (not upstream) touches with UMBPClient.batch_exists instead when batch_touch is missing.
That refreshes recency ONLY if this MORI's lookup renews what it finds (ROCm/mori#791 behaviour; mori#1110 later made
lookups side-effect free) -- check with the pool's eviction / hit counters before trusting it. It costs a second
gRPC stream next to the scheduler's own lookups (the touch thread is separate, the server is shared).

Enable: VPD_UMBP_TOUCH=1 (or kv_connector_extra_config "touch_gpu_hits": true, upstream's name) on the prefill leg.
Loaded through umbp_touch_gpu_hits.pth; does nothing unless VPD_UMBP_TOUCH=1. Counters every 60 s: "[umbp_touch] pid
.. sent .. keys / moved ..".
"""

import os
import sys
import threading
import time
from collections import OrderedDict

_ON = os.environ.get("VPD_UMBP_TOUCH") == "1"
_VIA_LOOKUP = os.environ.get("VPD_UMBP_TOUCH_VIA_LOOKUP") == "1"
_SCHED = "vllm.distributed.kv_transfer.kv_connector.v1.umbp.scheduler"
_STANDALONE = "vllm.distributed.kv_transfer.kv_connector.v1.umbp.runtime.standalone"
_TOUCH_DEDUP_S = 5.0
_TOUCH_RECENT_MAX = 65536
_TOUCH_MAX_PENDING_KEYS = 65536
_TOUCH_FAILURE_LOG_INTERVAL_S = 60.0
_TOUCH_BATCH_KEYS = 16384
_find_guard = threading.local()
_stats = {"queued": 0, "sent": 0, "calls": 0, "moved": 0, "dropped": 0}
_last_log = [time.monotonic()]
_probed = [False]


def probe_mori():
    """One line on what the image's MORI UMBP client offers (batch_touch, batch_touch_and_check, copy_mode, ...)."""
    if _probed[0]:
        return
    _probed[0] = True
    try:
        import mori
        from mori.cpp import UMBPClient

        doc = getattr(UMBPClient.batch_get_ranges_into_ptr, "__doc__", "") or ""
        sys.stderr.write(
            f"[umbp_touch] pid {os.getpid()} mori {getattr(mori, '__version__', '?')}: "
            f"batch_touch={hasattr(UMBPClient, 'batch_touch')} "
            f"batch_touch_and_check={hasattr(UMBPClient, 'batch_touch_and_check')} "
            f"batch_prefetch={hasattr(UMBPClient, 'batch_prefetch')} "
            f"batch_get_ranges_into_ptr copy_mode={'copy_mode' in doc}\n")
    except Exception as e:  # noqa: BLE001
        sys.stderr.write(f"[umbp_touch] pid {os.getpid()} mori probe failed: {e!r}\n")


def _patch_standalone(m):
    cls = m._StandaloneSchedulerHandle
    if getattr(cls, "_vpd_touch_patched", False):
        return
    orig_close = cls.close

    def touch_async(self, keys):
        client = self._client
        fn = getattr(client, "batch_touch", None)
        if not callable(fn) and _VIA_LOOKUP:
            fn = getattr(client, "batch_exists", None)
            if callable(fn):
                inner = fn

                def fn(batch):  # noqa: E306 - "moved" = keys found
                    return sum(1 for v in inner(batch) if v)
        if not callable(fn):
            return None  # MORI clients before BatchTouch
        keys = list(keys)

        def touch():
            moved = 0
            for start in range(0, len(keys), _TOUCH_BATCH_KEYS):
                moved += int(fn(keys[start:start + _TOUCH_BATCH_KEYS]))
            return moved

        pool = getattr(self, "_vpd_touches", None)
        if pool is None:
            pool = self._vpd_touches = m._DaemonTransferPool(1, "umbp-standalone-touch")
        future = pool.submit(touch)
        self._vpd_touch_in_flight = future
        return future

    def close(self):
        pool = getattr(self, "_vpd_touches", None)
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)
            touch = getattr(self, "_vpd_touch_in_flight", None)
            if touch is not None:
                m.wait_futures([touch], timeout=min(1.0, self._close_timeout_s))
                if not touch.done():
                    self._leave_open("a touch of the pool never returned")
                    return
        return orig_close(self)

    cls.touch_async = touch_async
    cls.close = close
    cls._vpd_touch_patched = True
    sys.stderr.write(f"[umbp_touch] patched {_STANDALONE}._StandaloneSchedulerHandle.touch_async in pid {os.getpid()} "
                     f"(via_lookup fallback {_VIA_LOOKUP})\n")


def _patch_sched(m):
    cls = m.UMBPStoreConnectorScheduler
    if getattr(cls, "_vpd_touch_patched", False):
        return
    logger = m.logger
    NULL_BLOCK_ID = m.NULL_BLOCK_ID
    _rank_keys = m._rank_keys
    orig_init = cls.__init__
    orig_match = cls.get_num_new_matched_tokens
    orig_alloc = cls.update_state_after_alloc
    orig_meta = cls.build_connector_meta
    orig_finished = cls.request_finished
    orig_reset = cls.reset_store

    def __init__(self, vllm_config, *a, **kw):
        orig_init(self, vllm_config, *a, **kw)
        extra = vllm_config.kv_transfer_config.kv_connector_extra_config
        self.touch_gpu_hits = bool(extra.get("touch_gpu_hits", False)) or _ON
        # Only the storing side (P); a consumer never offloads, so nothing of its own is in the pool.
        self._touch_enabled = self.touch_gpu_hits and self.store_enabled
        self._touch_local_tokens = {}
        self._touch_pending = []
        self._touch_recent = OrderedDict()
        self._touch_future = None
        self._touch_last_failure_log = float("-inf")
        if self._touch_enabled:
            probe_mori()

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        if self._touch_enabled:
            if num_computed_tokens > 0:
                self._touch_local_tokens[request.request_id] = num_computed_tokens
            else:
                self._touch_local_tokens.pop(request.request_id, None)
        return orig_match(self, request, num_computed_tokens)

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        local_tokens = self._touch_local_tokens.pop(request.request_id, 0)
        if local_tokens and self._touch_enabled:
            try:
                block_groups = blocks.get_block_ids(group_ids=self.kv_cache_config.prefix_cacheable_group_ids)
                if block_groups:
                    self._queue_touch(request, local_tokens, block_groups)
            except Exception as exc:  # noqa: BLE001 - a recency hint must never fail an admission
                self._log_touch_failure(exc)
        return orig_alloc(self, request, blocks, num_external_tokens)

    def build_connector_meta(self, scheduler_output):
        for request_id in scheduler_output.finished_req_ids:
            self._touch_local_tokens.pop(request_id, None)
        meta = orig_meta(self, scheduler_output)
        if self._touch_enabled:
            self._flush_touches()
        return meta

    def request_finished(self, request, block_ids):
        self._touch_local_tokens.pop(request.request_id, None)
        return orig_finished(self, request, block_ids)

    def reset_store(self):
        cleared = orig_reset(self)
        if cleared:
            self._touch_pending.clear()
            self._touch_recent.clear()
        return cleared

    def _queue_touch(self, request, local_tokens, block_groups):
        """Queue the pool keys of an admitted request's GPU prefix hit."""
        if self.codec is None:
            return
        now = time.monotonic()
        recent = self._touch_recent
        while recent and now - next(iter(recent.values())) >= _TOUCH_DEDUP_S:
            recent.popitem(last=False)
        local = local_tokens // self.hash_block_size * self.hash_block_size
        hashes = request.block_hashes
        keys = []
        for group_id, block_ids in zip(self.kv_cache_config.prefix_cacheable_group_ids, block_groups):
            if group_id in self._boundary_handoff_groups:
                continue
            group_block_size = self.group_block_sizes[group_id]
            num_blocks = min(local // group_block_size, len(block_ids),
                             len(hashes) * self.hash_block_size // group_block_size)
            if num_blocks <= 0:
                continue
            indices = range(num_blocks)
            mask = self._store_mask(request, group_id, indices)
            for index in reversed(indices):
                if block_ids[index] == NULL_BLOCK_ID or (mask is not None and not mask[index]):
                    continue
                block_hash = self._object_hash_at_token_end(hashes, (index + 1) * group_block_size)
                identity = (group_id, block_hash)
                if identity in recent:
                    continue
                recent[identity] = now
                keys.extend(_rank_keys(self.codec, self.topology, block_hash, group_id))
        while len(recent) > _TOUCH_RECENT_MAX:
            recent.popitem(last=False)
        if keys:
            _stats["queued"] += len(keys)
            self._touch_pending.extend(keys)
            overflow = len(self._touch_pending) - _TOUCH_MAX_PENDING_KEYS
            if overflow > 0:
                _stats["dropped"] += overflow
                del self._touch_pending[:overflow]

    def _flush_touches(self):
        """Send the queued keys unless the previous touch is still running."""
        future = self._touch_future
        if future is not None:
            if not future.done():
                return
            self._touch_future = None
            try:
                _stats["moved"] += int(future.result())
            except Exception as exc:  # noqa: BLE001
                self._log_touch_failure(exc)
        now = time.monotonic()
        if now - _last_log[0] >= 60.0:
            _last_log[0] = now
            sys.stderr.write(f"[umbp_touch] pid {os.getpid()} {_stats}\n")
        if not self._touch_pending or self.runtime is None:
            return
        keys, self._touch_pending = self._touch_pending, []
        touch = getattr(self.runtime, "touch_async", None)
        try:
            future = touch(keys) if callable(touch) else None
        except Exception as exc:  # noqa: BLE001
            self._log_touch_failure(exc)
            return
        if future is None:
            self._touch_enabled = False
            self._touch_local_tokens.clear()
            self._touch_recent.clear()
            logger.warning("UMBP touch_gpu_hits is disabled: the %s runtime cannot touch the pool (needs the standalone "
                           "runtime and a MORI client with batch_touch, or VPD_UMBP_TOUCH_VIA_LOOKUP=1)",
                           type(self.runtime).__name__)
            sys.stderr.write(f"[umbp_touch] pid {os.getpid()}: disabled, runtime {type(self.runtime).__name__} "
                             f"cannot touch\n")
            return
        _stats["sent"] += len(keys)
        _stats["calls"] += 1
        self._touch_future = future

    def _log_touch_failure(self, exc):
        now = time.monotonic()
        if now - self._touch_last_failure_log >= _TOUCH_FAILURE_LOG_INTERVAL_S:
            self._touch_last_failure_log = now
            logger.warning("UMBP touch of GPU prefix hits failed: %s", exc)

    for name, fn in (("__init__", __init__), ("get_num_new_matched_tokens", get_num_new_matched_tokens),
                     ("update_state_after_alloc", update_state_after_alloc),
                     ("build_connector_meta", build_connector_meta), ("request_finished", request_finished),
                     ("reset_store", reset_store), ("_queue_touch", _queue_touch), ("_flush_touches", _flush_touches),
                     ("_log_touch_failure", _log_touch_failure)):
        setattr(cls, name, fn)
    cls._vpd_touch_patched = True
    sys.stderr.write(f"[umbp_touch] patched {_SCHED}.UMBPStoreConnectorScheduler (touch_gpu_hits) in pid "
                     f"{os.getpid()}\n")


def _hook(target, patch):
    mod = sys.modules.get(target)
    if mod is not None:
        patch(mod)
        return
    import importlib.abc

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target_=None):
            if fullname != target or getattr(_find_guard, "on", False):
                return None
            _find_guard.on = True  # other hooks on this module that ask every finder must not re-enter this one
            try:
                for finder in sys.meta_path:
                    if finder is self or not hasattr(finder, "find_spec"):
                        continue
                    spec = finder.find_spec(fullname, path, target_)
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
                    patch(module)
                except Exception as e:  # noqa: BLE001
                    sys.stderr.write(f"[umbp_touch] patch of {fullname} failed: {e!r}\n")

            loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())


if _ON:
    _hook(_SCHED, _patch_sched)
    _hook(_STANDALONE, _patch_standalone)
