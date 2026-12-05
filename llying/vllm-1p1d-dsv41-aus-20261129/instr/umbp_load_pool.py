"""UMBP prefill worker: loads on their own transfer threads, and stores that do not park a transfer thread on the GPU
(12-05, AUS; after f08 / f09, analysis/umbp-write-policy.zh-CN.md §2.1, §3.2 ②).

What f08 / f09 showed (c1216, [umbp_xfer_timing]): loads wait in the transfer pool's queue (q p50 174 ms, svc 26 ms);
with umbp_store_dedup the put work drops ~94% yet a store job still takes ~210-250 ms of service and ~200 ms of queue.
Why (vllm-src-9c1d45c2 .../umbp/runtime/embedded.py):
- One pool serves both directions: `_submit_load` (:524-535) and `_submit_store` (:597-616) both call
  `self._executor.submit` (pool created at :336; standalone: `_DaemonTransferPool`, standalone.py:349, `num_workers`
  threads, default 4).
- Stores are submitted from `wait_for_save` (connector.py:393-401, called in post_forward, gpu/kv_connector.py:158),
  i.e. right after the step's kernels are *launched*. `_submit_store` records a ready event on the current stream at
  that moment (:605-610). The pool thread that picks the job runs `_store_sync`, whose first act after setting the
  deadline (:622-623) is `event.synchronize()` (:628-629): it blocks until the GPU finishes that forward (a 32k P step
  is ~450 ms), then puts (:636), retries (:640-662) and `client.flush()` (:663). So pool threads sit parked on GPU
  events and loads queue behind them; dedup cannot help with that part.

What this module does (each part separately gated; all are P-worker-only):
1. VPD_UMBP_LOAD_POOL=1: `_MoriWorkerHandle.__init__` gets a second pool (VPD_UMBP_LOAD_POOL_WORKERS, default 4;
   standalone's daemon-thread `_DaemonTransferPool` when available, so a hung MORI call cannot block exit), and
   `_submit_load` is re-implemented exactly as :524-535 but submits to it. Stores keep the original pool. The future is
   registered in `self._futures` the same way, so poll / wait / cancel / `_fail_if_queued` / `_blocked_transfers` /
   close (which waits on `self._futures`) are unchanged. If umbp_xfer_timing is on, the load pool is wrapped in its
   `_TimedExecutor` (function name `_load_sync` is kept, so load q / svc stay attributed).
2. VPD_UMBP_STORE_DEFER=1: `_submit_store` records the same ready events, registers an *outer* Future for the job in
   `self._futures` and hands (job, events) to one dispatcher thread per handle. The dispatcher waits on the events in
   submission order (events are recorded in stream order, so FIFO waiting is optimal), and only then submits the
   original `_store_sync` to the store pool (its own `event.synchronize()` then returns at once). The outer Future is
   marked running when the pool thread starts the store, and gets its result / exception.
   Safety with the existing job logic:
   - Deadline: the dispatcher sets `_store_deadlines[id(job)] = now + timeout_s` when it starts waiting for the job's
     events, as `_store_sync` does at :622-623 before its own wait; `_store_sync` then sets it again when the put
     starts. So poll's timeout (embedded.py poll: raises "timed out with buffers still in use") and
     `_blocked_transfers` (standalone.py:358-372) still see a store stuck on its GPU event.
   - wait(): `future.result(timeout=timeout_s)` on the outer Future, same as before; on timeout the standalone
     wait() tries `_fail_if_queued` -> outer.cancel(), which succeeds only while the store has not started, and then the
     store is skipped (no memory touched), exactly the semantics of cancelling a queued pool job.
   - cancel() / handle_preemptions: outer.cancel() succeeds while the job waits for events or for a pool thread ->
     the job is cancelled and never runs, as a cancelled queued job; once running it cannot be cancelled (same as now:
     "a running store only reads blocks the scheduler keeps pinned", standalone.py cancel).
   - Exceptions from event.synchronize() land on the outer Future, as they would have in `_store_sync`.
   - close(): before the original close, the dispatcher is stopped and every outer Future that has not started is
     cancelled; the original close then waits on `self._futures` as before.
   The store's own timing in umbp_xfer_timing then means: q = from GPU-ready to a pool thread, svc = put + flush;
   this module logs the event wait separately.
3. VPD_UMBP_FLUSH_TIMING=1: wraps the worker client's `flush` and `batch_put_ranges_from_ptr` to time them (pass-
   through proxy, composes with umbp_store_dedup's proxy in either order).

Counters every VPD_UMBP_LOAD_POOL_LOG_S (60) s per worker process:
  [umbp_load_pool] pid P win=..s loads=.. (own pool N) | defer stores=.. event_wait_ms p50/p90/max queued_max=..
  cancelled=.. | put_ms .. flush_ms ..
Any patch that cannot be installed logs one line and leaves the original; a handle whose setup fails uses the
original paths.
"""

import os
import queue
import sys
import threading
import time
from concurrent.futures import Future

_LOAD = os.environ.get("VPD_UMBP_LOAD_POOL") == "1"
_DEFER = os.environ.get("VPD_UMBP_STORE_DEFER") == "1"
_FLUSHT = os.environ.get("VPD_UMBP_FLUSH_TIMING") == "1"
_ON = _LOAD or _DEFER or _FLUSHT
_TAG = "[umbp_load_pool]"
_WORKERS = int(os.environ.get("VPD_UMBP_LOAD_POOL_WORKERS", "4") or 4)
_LOG_S = float(os.environ.get("VPD_UMBP_LOAD_POOL_LOG_S", "60") or 60)
_EMB = "vllm.distributed.kv_transfer.kv_connector.v1.umbp.runtime.embedded"
_STA = "vllm.distributed.kv_transfer.kv_connector.v1.umbp.runtime.standalone"
_find_guard = threading.local()

_lock = threading.Lock()
_c = {}
_s = {}
_last = [time.monotonic()]


def _rec(name=None, value=None, **counts):
    with _lock:
        if name is not None:
            xs = _s.setdefault(name, [])
            if len(xs) < 200000:
                xs.append(value)
        for k, v in counts.items():
            _c[k] = _c.get(k, 0) + v
    now = time.monotonic()
    if now - _last[0] < _LOG_S:
        return
    with _lock:
        if now - _last[0] < _LOG_S:
            return
        c, s = dict(_c), {k: sorted(v) for k, v in _s.items()}
        _c.clear()
        _s.clear()
        win = now - _last[0]
        _last[0] = now

    def pct(k):
        xs = s.get(k)
        if not xs:
            return "-/-/-"
        n = len(xs)
        return f"{xs[n // 2]:.1f}/{xs[min(n - 1, n * 9 // 10)]:.1f}/{xs[-1]:.1f}"

    try:
        sys.stderr.write(
            f"{_TAG} pid {os.getpid()} win={win:.0f}s loads={c.get('loads', 0)} (own pool {_WORKERS if _LOAD else 0})"
            f" | defer stores={c.get('deferred', 0)} event_wait_ms={pct('event_wait')} "
            f"queued_max={c.get('queued_max', 0)} cancelled={c.get('defer_cancelled', 0)}"
            f" | put_ms={pct('put')} flush_ms={pct('flush')} flush_false={c.get('flush_false', 0)}\n")
    except Exception:  # noqa: BLE001
        pass


def _new_pool(n, name):
    sta = sys.modules.get(_STA)
    pool = None
    if sta is not None and hasattr(sta, "_DaemonTransferPool"):
        pool = sta._DaemonTransferPool(n, name)
    else:
        from concurrent.futures import ThreadPoolExecutor
        pool = ThreadPoolExecutor(max_workers=n, thread_name_prefix=name)
    timing = sys.modules.get("umbp_xfer_timing")
    if timing is not None and getattr(timing, "_ON", False) and hasattr(timing, "_TimedExecutor"):
        pool = timing._TimedExecutor(pool)
    return pool


class _TimedClient:
    """Pass-through client proxy timing put and flush."""

    def __init__(self, inner):
        self._vpd_inner = inner

    def __getattr__(self, name):
        return getattr(self._vpd_inner, name)

    def batch_put_ranges_from_ptr(self, *a, **kw):
        t = time.monotonic()
        try:
            return self._vpd_inner.batch_put_ranges_from_ptr(*a, **kw)
        finally:
            _rec("put", (time.monotonic() - t) * 1e3)

    def flush(self, *a, **kw):
        t = time.monotonic()
        ok = self._vpd_inner.flush(*a, **kw)
        _rec("flush", (time.monotonic() - t) * 1e3, flush_false=0 if ok else 1)
        return ok


class _Dispatcher:
    """One thread per worker handle: waits for each store's GPU-ready events in order, then submits the store."""

    def __init__(self, handle):
        self._handle = handle
        self._q = queue.SimpleQueue()
        self._depth = 0
        self._stopped = False
        self._lock = threading.Lock()
        self._pending = []  # outer futures not yet handed to the store pool
        self._thread = threading.Thread(target=self._run, name="umbp-store-defer", daemon=True)
        self._thread.start()

    def submit(self, job, plans, events, range_args, outer):
        with self._lock:
            if self._stopped:
                return False
            self._pending.append(outer)
            self._depth += 1
            depth = self._depth
        self._q.put((job, plans, events, range_args, outer))
        with _lock:
            if depth > _c.get("queued_max", 0):
                _c["queued_max"] = depth
        return True

    def stop(self):
        with self._lock:
            self._stopped = True
            pending = list(self._pending)
            self._pending.clear()
        n = sum(1 for f in pending if f.cancel())
        if n:
            _rec(defer_cancelled=n)
        self._q.put(None)

    def _run(self):
        h = self._handle
        while True:
            item = self._q.get()
            if item is None:
                return
            job, plans, events, range_args, outer = item
            with self._lock:
                self._depth -= 1
            if outer.cancelled():
                self._forget(outer)
                _rec(defer_cancelled=1)
                continue
            try:
                with h._job_lock:
                    h._store_deadlines[id(job)] = time.monotonic() + h._timeout_s
                t = time.monotonic()
                for event in events:
                    event.synchronize()
                _rec("event_wait", (time.monotonic() - t) * 1e3, deferred=1)
            except BaseException as exc:  # noqa: BLE001
                self._forget(outer)
                if outer.set_running_or_notify_cancel():
                    outer.set_exception(exc)
                else:
                    _drop_deadline(h, job)
                continue
            self._forget(outer)
            if outer.cancelled():  # cancelled while its events were pending: never touches memory
                _drop_deadline(h, job)
                _rec(defer_cancelled=1)
                continue
            try:
                h._executor.submit(_make_store_runner(h, job, plans, events, range_args, outer))
            except BaseException as exc:  # noqa: BLE001 - pool shut down: fail the job like a refused transfer
                if outer.set_running_or_notify_cancel():
                    outer.set_exception(exc)

    def _forget(self, outer):
        with self._lock:
            try:
                self._pending.remove(outer)
            except ValueError:
                pass


def _drop_deadline(h, job):
    try:
        with h._job_lock:
            h._store_deadlines.pop(id(job), None)
    except Exception:  # noqa: BLE001
        pass


def _make_store_runner(h, job, plans, events, range_args, outer):
    # Named so umbp_xfer_timing's executor proxy attributes it to "store".
    def _store_sync_deferred():
        if not outer.set_running_or_notify_cancel():
            _drop_deadline(h, job)
            _rec(defer_cancelled=1)
            return None
        try:
            outer.set_result(h._store_sync(job, plans, events, range_args))
        except BaseException as exc:  # noqa: BLE001
            outer.set_exception(exc)
        return None

    return _store_sync_deferred


def _stop(self):
    d = getattr(self, "_vpd_store_defer", None)
    if d is not None:
        self._vpd_store_defer = None
        try:
            d.stop()
        except Exception:  # noqa: BLE001
            pass
    pool = getattr(self, "_vpd_load_executor", None)
    if pool is not None:
        self._vpd_load_executor = None
        try:
            pool.shutdown(wait=False, cancel_futures=True)
        except Exception:  # noqa: BLE001
            pass


def _patch_emb(m):
    cls = m._MoriWorkerHandle
    if getattr(cls, "_vpd_load_pool_patched", False):
        return
    TransferJobState = m.TransferJobState
    torch = m.torch
    orig_init = cls.__init__
    orig_submit_load = cls._submit_load
    orig_submit_store = cls._submit_store
    orig_close = cls.close

    def __init__(self, *a, **kw):
        orig_init(self, *a, **kw)
        self._vpd_load_executor = None
        self._vpd_store_defer = None
        try:
            if _LOAD:
                self._vpd_load_executor = _new_pool(_WORKERS, "umbp-load")
            if _DEFER:
                self._vpd_store_defer = _Dispatcher(self)
            if _FLUSHT and self.client is not None and not isinstance(self.client, _TimedClient):
                self.client = _TimedClient(self.client)
        except Exception as e:  # noqa: BLE001
            sys.stderr.write(f"{_TAG} setup failed, original paths for this handle: {e!r}\n")
            _stop(self)

    def _submit_load(self, plans, range_args=None, plan_bytes=None):
        pool = getattr(self, "_vpd_load_executor", None)
        if pool is None:
            return orig_submit_load(self, plans, range_args, plan_bytes)
        # = embedded.py:524-535 with the load pool
        job = TransferJobState(plans, plan_bytes=plan_bytes)
        job.start()
        future = pool.submit(self._load_sync, job, plans, range_args)
        with self._job_lock:
            self._futures[id(job)] = future
        _rec(loads=1)
        return job

    def _submit_store(self, plans, range_args=None, plan_bytes=None):
        d = getattr(self, "_vpd_store_defer", None)
        if d is None:
            return orig_submit_store(self, plans, range_args, plan_bytes)
        # = embedded.py:597-616, but the pool job is submitted by the dispatcher once the events complete
        job = TransferJobState(plans, plan_bytes=plan_bytes)
        job.start()
        ready_events = []
        for device in self._gpu_devices:
            with torch.device(f"cuda:{device}"):
                event = torch.Event()
                event.record(torch.accelerator.current_stream())
                ready_events.append(event)
        outer = Future()
        with self._job_lock:
            self._futures[id(job)] = outer
        if not d.submit(job, plans, ready_events, range_args, outer):
            # dispatcher stopped (closing): run the original path with the events already recorded
            future = self._executor.submit(self._store_sync, job, plans, ready_events, range_args)
            with self._job_lock:
                self._futures[id(job)] = future
        return job

    def close(self):
        _stop(self)
        return orig_close(self)

    cls.__init__ = __init__
    cls._submit_load = _submit_load
    cls._submit_store = _submit_store
    cls.close = close
    cls._vpd_load_pool_patched = True
    sys.stderr.write(
        f"{_TAG} patched {_EMB}._MoriWorkerHandle (load_pool={_LOAD} workers={_WORKERS} store_defer={_DEFER} "
        f"flush_timing={_FLUSHT}) in pid {os.getpid()}\n")


def _patch_sta(m):
    # The standalone worker handle overrides close (standalone.py:475); stop our threads before it runs.
    cls = m._SharedPoolWorkerHandle
    if getattr(cls, "_vpd_load_pool_patched", False):
        return
    orig_close = cls.close

    def close(self):
        _stop(self)
        return orig_close(self)

    cls.close = close
    cls._vpd_load_pool_patched = True
    sys.stderr.write(f"{_TAG} patched {_STA}._SharedPoolWorkerHandle.close in pid {os.getpid()}\n")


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
    _hook(_STA, _patch_sta)
