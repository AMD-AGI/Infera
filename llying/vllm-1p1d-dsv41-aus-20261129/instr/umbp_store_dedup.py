"""UMBP store dedup on the prefill: query residency, put only objects the pool does not hold (12-05, AUS;
analysis/umbp-write-policy.zh-CN.md §3.2 option 1).

Why: UMBP's write-through store re-puts every block a request's GPU prefix hit already covers (only blocks restored
from UMBP are residency-checked first, scheduler.py:1482-1543). At c1152 (f05) 93.6% of the 7,743 store objects/s per
rank are such repeats. The server answers a repeat without copying (kAlreadyExists), but every Put takes the server's
exclusive write lock, which blocks both ranks' loads and lookups, and keeps the worker's transfer threads (shared with
loads) busy.

What: after `_MoriWorkerHandle.__init__` (vllm-src-9c1d45c2 .../umbp/runtime/embedded.py:315-345; the standalone
worker handle inherits it) the handle's MORI client is wrapped. The wrapper's `batch_put_ranges_from_ptr(keys,
object_sizes, pointers, sizes, offsets)` -- called only from `_store_sync` (embedded.py:636 and the retry at :646), on
a transfer thread, after the store's ready event -- first calls `batch_exists(keys)` (shared lock on the server) and
forwards only the absent objects to the real put. Present objects are reported True at their positions, the same
answer the server gives a put of an existing key, so `_store_sync`'s `zip(plans, results, strict=True)` (:666), its
retries and `flush` are unchanged. Everything else on the client is passed through.

Safety:
- batch_exists raising, returning the wrong length, or not answering within VPD_UMBP_STORE_DEDUP_TIMEOUT_S (1.0 s) ->
  the full put, as before. While a timed-out batch_exists is still outstanding (MORI puts no deadline on it; it runs on
  a daemon thread), later stores skip the query and put in full.
- Any other exception inside the wrapper -> the full put. A wrapper that cannot be installed logs one line and leaves
  the client untouched.
- Semantics: an object is skipped only when the pool says it exists; eviction between the query and the would-be put
  is the same race a repeated put has today (the put would also have been answered "already exists").
- Recency (the open question): if this MORI's put of an existing key refreshed its LRU, the skipped objects no longer
  get that refresh. Watch the per-minute local_compute share after the pool starts evicting (analysis §7.5).

Counters every VPD_UMBP_STORE_DEDUP_LOG_S (60) s per worker process:
  [umbp_store_dedup] pid P calls=.. keys=.. put=.. skipped=.. (x%) exists_ms p50/p90/max fallback=.. timeouts=..

Enable: VPD_UMBP_STORE_DEDUP=1 on the prefill leg (the store runs in the prefill worker processes). Loaded through
umbp_store_dedup.pth.
"""

import os
import sys
import threading
import time

_ON = os.environ.get("VPD_UMBP_STORE_DEDUP") == "1"
_TAG = "[umbp_store_dedup]"
_TIMEOUT_S = float(os.environ.get("VPD_UMBP_STORE_DEDUP_TIMEOUT_S", "1.0") or 1.0)
_LOG_S = float(os.environ.get("VPD_UMBP_STORE_DEDUP_LOG_S", "60") or 60)
_EMB = "vllm.distributed.kv_transfer.kv_connector.v1.umbp.runtime.embedded"
_find_guard = threading.local()

_lock = threading.Lock()
_stats = {"calls": 0, "keys": 0, "put": 0, "skipped": 0, "fallback": 0, "timeouts": 0}
_exists_ms = []
_last = [time.monotonic()]
_outstanding = [0]  # batch_exists calls that overran the timeout and have not returned yet


def _log_maybe():
    now = time.monotonic()
    if now - _last[0] < _LOG_S:
        return
    with _lock:
        if now - _last[0] < _LOG_S:
            return
        st = dict(_stats)
        xs = sorted(_exists_ms)
        for k in _stats:
            _stats[k] = 0
        _exists_ms.clear()
        win = now - _last[0]
        _last[0] = now
    try:
        n = len(xs)
        pct = f"{xs[n // 2]:.1f}/{xs[min(n - 1, n * 9 // 10)]:.1f}/{xs[-1]:.1f}" if n else "-/-/-"
        share = 100.0 * st["skipped"] / st["keys"] if st["keys"] else 0.0
        sys.stderr.write(
            f"{_TAG} pid {os.getpid()} win={win:.0f}s calls={st['calls']} keys={st['keys']} put={st['put']} "
            f"skipped={st['skipped']} ({share:.1f}%) exists_ms={pct} fallback={st['fallback']} "
            f"timeouts={st['timeouts']} outstanding={_outstanding[0]}\n")
    except Exception:  # noqa: BLE001
        pass


def _exists_with_timeout(client, keys):
    """batch_exists on a daemon thread; None on error / timeout / wrong length."""
    box = {}
    done = threading.Event()

    def run():
        try:
            box["r"] = client.batch_exists(list(keys))
        except BaseException as e:  # noqa: BLE001
            box["e"] = e
        finally:
            with _lock:  # paired with the timeout branch below, which sets "late" under the same lock
                if box.get("late"):
                    _outstanding[0] -= 1
                done.set()

    threading.Thread(target=run, name="umbp-dedup-exists", daemon=True).start()
    if not done.wait(_TIMEOUT_S):
        with _lock:
            if not done.is_set():
                box["late"] = True
                _outstanding[0] += 1
                _stats["timeouts"] += 1
                return None
    if "e" in box:
        return None
    result = box.get("r")
    if result is None or len(result) != len(keys):
        return None
    return [bool(v) for v in result]


class _DedupClient:
    def __init__(self, inner):
        self._vpd_inner = inner

    def __getattr__(self, name):
        return getattr(self._vpd_inner, name)

    def batch_put_ranges_from_ptr(self, keys, object_sizes, pointers, sizes, offsets, *rest, **kw):
        inner = self._vpd_inner
        absent = None  # None = put everything, unchanged
        try:
            n = len(keys)
            if n and not rest and not kw:
                if _outstanding[0] > 0:
                    with _lock:
                        _stats["calls"] += 1
                        _stats["keys"] += n
                        _stats["put"] += n
                        _stats["fallback"] += 1
                else:
                    t = time.monotonic()
                    present = _exists_with_timeout(inner, keys)
                    dt = (time.monotonic() - t) * 1e3
                    with _lock:
                        _stats["calls"] += 1
                        _stats["keys"] += n
                        if present is None:
                            _stats["put"] += n
                            _stats["fallback"] += 1
                        else:
                            absent = [i for i, p in enumerate(present) if not p]
                            _stats["put"] += len(absent)
                            _stats["skipped"] += n - len(absent)
                            if len(_exists_ms) < 200000:
                                _exists_ms.append(dt)
        except Exception:  # noqa: BLE001 - never let the wrapper fail a store
            absent = None
        if absent is None:
            result = inner.batch_put_ranges_from_ptr(keys, object_sizes, pointers, sizes, offsets, *rest, **kw)
            _log_maybe()
            return result
        results = [True] * n
        if absent:
            if len(absent) == n:
                sub = inner.batch_put_ranges_from_ptr(keys, object_sizes, pointers, sizes, offsets)
            else:
                sub = inner.batch_put_ranges_from_ptr(
                    [keys[i] for i in absent],
                    [object_sizes[i] for i in absent],
                    [pointers[i] for i in absent],
                    [sizes[i] for i in absent],
                    [offsets[i] for i in absent],
                )
            sub = list(sub)
            if len(sub) != len(absent):
                # Unexpected shape from MORI: treat every forwarded object as failed so the caller retries it.
                sub = [False] * len(absent)
            for i, ok in zip(absent, sub):
                results[i] = bool(ok)
        _log_maybe()
        return results


def _patch_emb(m):
    cls = m._MoriWorkerHandle
    if getattr(cls, "_vpd_store_dedup_patched", False):
        return
    orig_init = cls.__init__

    def __init__(self, *a, **kw):
        orig_init(self, *a, **kw)
        try:
            client = self.client
            if client is not None and not isinstance(client, _DedupClient):
                if not callable(getattr(client, "batch_exists", None)):
                    sys.stderr.write(f"{_TAG} client has no batch_exists; dedup off for this handle\n")
                    return
                self.client = _DedupClient(client)
        except Exception as e:  # noqa: BLE001
            sys.stderr.write(f"{_TAG} client wrap failed, dedup off for this handle: {e!r}\n")

    cls.__init__ = __init__
    cls._vpd_store_dedup_patched = True
    sys.stderr.write(f"{_TAG} patched {_EMB}._MoriWorkerHandle (exists-then-put) in pid {os.getpid()}\n")


def _hook(target, patch):
    def safe(module):
        try:
            patch(module)
        except Exception as e:  # noqa: BLE001
            sys.stderr.write(f"{_TAG} patch of {target} failed, left unpatched: {e!r}\n")

    mod = sys.modules.get(target)
    if mod is not None:
        safe(mod)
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
                safe(module)

            loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())


if _ON:
    _hook(_EMB, _patch_emb)
