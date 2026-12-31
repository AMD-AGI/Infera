"""UMBP transfer / lookup timing on the prefill: diagnostics only (12-05, cluster B; analysis/umbp-write-policy.zh-CN.md §6-7).

Why: the UMBP write-policy study could not say how long a load or a store waits in the worker's transfer pool (loads and
stores share one pool of num_workers threads, runtime/embedded.py:336), how long the server takes, how long the engine
core's scheduler thread spends in UMBP lookups per step, or how many requests sit on an unfinished load. This module
measures exactly that and prints one line per process every VPD_UMBP_XFER_TIMING_S (60) seconds. No per-object work:
per job it stores two floats and a few ints.

What it wraps (vllm-src-9c1d45c2, vllm/distributed/kv_transfer/kv_connector/v1/umbp/...):
- worker process (Worker_DP*):
  - runtime/embedded.py `_MoriWorkerHandle.__init__` (:315-345): after it, self._executor (created at :336; the
    standalone subclass's pool, runtime/standalone.py:349) is wrapped in a proxy whose submit() stamps the enqueue
    time; the job function (`_load_sync` :537 / `_store_sync` :618, told apart by __name__) then records queue wait
    (start - enqueue) and service time (end - start), its objects (len(job.plans)) and bytes (job.completed_bytes).
    The Future returned is the pool's own and resolves to the same job, so poll / wait / cancel are unchanged.
  - runtime/embedded.py `_MoriWorkerHandle.take_evicted_keys` (:749): counted. NOTE: in this snapshot it returns ()
    (pool evictions are not pushed to the worker), so this count stays 0; see "evict_seen" below instead.
  - worker.py `UMBPStoreConnectorWorker.get_finished` (:340): samples len(self._load_jobs) once per call = requests
    whose UMBP load is submitted but not yet reported (~ vLLM's kv_fetch in_progress), once per engine step.
- engine core process (EngineCore_DP*):
  - runtime/standalone.py `_StandaloneSchedulerHandle.lookup` (:253): batch_exists calls, keys, latency, and
    "unavailable" answers (every result None: timeout / error / an earlier call still unanswered, :237-266). Covers
    admission lookups, p_spf lookahead, lazy scans and the KV-event reconcile alike (all go through this handle).
  - scheduler.py `UMBPStoreConnectorScheduler.get_num_new_matched_tokens` (:476): time spent per call on the
    scheduler thread (sync lookup, or waiting on a pending lookahead), summed per step.
  - scheduler.py `build_connector_meta` (:742): one call per scheduler step; its own time (store planning, lazy scan)
    is recorded, and it closes the step for the per-step lookup sum above.
  - scheduler.py `take_events` (:1983): BlockRemoved events with medium CPU = tracked pool objects found evicted by the
    1 s reconcile (`_reconcile_kv_events` :1849, at most kv_event_max_objects tracked) -> "evict_seen", a sampled
    host-eviction signal.

Line format (one per process that saw any activity in the window):
  [umbp_xfer_timing] pid P worker|sched win=60s ...
worker: store jobs/objs/GB, q p50/p90/max ms, svc p50/p90/max ms; same for load; loads_inflight per step p50/p90/max;
        evicted_keys. sched: lookups calls/keys, ms p50/p90/max, unavailable calls; per-step gnmt ms p50/p90/max and
        build_meta ms p50/p90/max; evict_seen.

Enable: VPD_UMBP_XFER_TIMING=1 on the prefill leg (P_ENV_X); VPD_UMBP_XFER_TIMING_S sets the interval. Loaded through
umbp_xfer_timing.pth. Any exception inside a wrapper is swallowed after the original call (the original result is
always returned); a patch that fails to install logs one line and leaves the original in place.
"""

import os
import sys
import threading
import time

_ON = os.environ.get("VPD_UMBP_XFER_TIMING") == "1"
_TAG = "[umbp_xfer_timing]"
_INTERVAL = float(os.environ.get("VPD_UMBP_XFER_TIMING_S", "60") or 60)
_EMB = "vllm.distributed.kv_transfer.kv_connector.v1.umbp.runtime.embedded"
_STA = "vllm.distributed.kv_transfer.kv_connector.v1.umbp.runtime.standalone"
_SCHED = "vllm.distributed.kv_transfer.kv_connector.v1.umbp.scheduler"
_WORKER = "vllm.distributed.kv_transfer.kv_connector.v1.umbp.worker"
_MAX_SAMPLES = 200000  # per series per window; beyond it samples are dropped (counts stay exact)
_find_guard = threading.local()


def _pct(xs):
    if not xs:
        return "-/-/-"
    s = sorted(xs)
    n = len(s)
    return f"{s[n // 2]:.1f}/{s[min(n - 1, (n * 9) // 10)]:.1f}/{s[-1]:.1f}"


class _Stats:
    """Per-process window of counters and samples; flushed by whichever thread records past the interval."""

    def __init__(self):
        self.lock = threading.Lock()
        self.t0 = time.monotonic()
        self._reset()

    def _reset(self):
        self.c = {}
        self.s = {}

    def add(self, **counts):
        with self.lock:
            for k, v in counts.items():
                self.c[k] = self.c.get(k, 0) + v
        self._maybe_flush()

    def sample(self, name, value, **counts):
        with self.lock:
            xs = self.s.setdefault(name, [])
            if len(xs) < _MAX_SAMPLES:
                xs.append(value)
            for k, v in counts.items():
                self.c[k] = self.c.get(k, 0) + v
        self._maybe_flush()

    def _maybe_flush(self):
        now = time.monotonic()
        if now - self.t0 < _INTERVAL:
            return
        with self.lock:
            if now - self.t0 < _INTERVAL:
                return
            win = now - self.t0
            c, s = self.c, self.s
            self._reset()
            self.t0 = now
        try:
            names = set(c) | set(s)
            parts, roles = [], []
            if any(k.startswith(("store_", "load_", "inflight", "evicted")) for k in names):
                roles.append("worker")
                for op in ("store", "load"):
                    parts.append(
                        f"{op} jobs={c.get(op + '_jobs', 0)} objs={c.get(op + '_objs', 0)} "
                        f"GB={c.get(op + '_bytes', 0) / 1e9:.2f} err={c.get(op + '_err', 0)} "
                        f"q_ms={_pct(s.get(op + '_q'))} svc_ms={_pct(s.get(op + '_svc'))}")
                parts.append(f"loads_inflight/step={_pct(s.get('inflight'))} evicted_keys={c.get('evicted', 0)}")
            if any(k.startswith(("lookup", "gnmt", "meta", "steps", "evict_seen")) for k in names):
                roles.append("sched")
                parts.append(
                    f"lookups calls={c.get('lookup_calls', 0)} keys={c.get('lookup_keys', 0)} "
                    f"unavailable={c.get('lookup_unavail', 0)} ms={_pct(s.get('lookup_ms'))} | "
                    f"steps={c.get('steps', 0)} per-step gnmt_ms={_pct(s.get('gnmt_step'))} "
                    f"build_meta_ms={_pct(s.get('meta_ms'))} evict_seen={c.get('evict_seen', 0)}")
            if parts:
                sys.stderr.write(f"{_TAG} pid {os.getpid()} {'+'.join(roles)} win={win:.0f}s "
                                 + " | ".join(parts) + "\n")
        except Exception:  # noqa: BLE001 - diagnostics must never break the engine
            pass


_ST = _Stats()


class _TimedExecutor:
    """Executor proxy: stamps enqueue time; the job records queue wait and service time by function name."""

    def __init__(self, inner):
        self._vpd_inner = inner

    def submit(self, fn, /, *args, **kwargs):
        name = getattr(fn, "__name__", "")
        op = "load" if "load" in name else "store" if "store" in name else None
        if op is None:
            return self._vpd_inner.submit(fn, *args, **kwargs)
        t_enq = time.monotonic()

        def run():
            t_start = time.monotonic()
            ok = False
            try:
                result = fn(*args, **kwargs)
                ok = True
                return result
            finally:
                try:
                    t_end = time.monotonic()
                    objs = nbytes = 0
                    if ok:
                        job = result
                        try:
                            objs = len(job.plans)
                        except Exception:  # noqa: BLE001
                            objs = 0
                        try:
                            nbytes = int(job.completed_bytes)
                        except Exception:  # noqa: BLE001
                            nbytes = 0
                    with _ST.lock:
                        for key, val in ((op + "_q", (t_start - t_enq) * 1e3), (op + "_svc", (t_end - t_start) * 1e3)):
                            xs = _ST.s.setdefault(key, [])
                            if len(xs) < _MAX_SAMPLES:
                                xs.append(val)
                    _ST.add(**{op + "_jobs": 1, op + "_objs": objs, op + "_bytes": nbytes, op + "_err": 0 if ok else 1})
                except Exception:  # noqa: BLE001
                    pass

        return self._vpd_inner.submit(run)

    def __getattr__(self, name):
        return getattr(self._vpd_inner, name)


def _patch_emb(m):
    cls = m._MoriWorkerHandle
    if getattr(cls, "_vpd_xfer_timing_patched", False):
        return
    orig_init = cls.__init__
    orig_evicted = cls.take_evicted_keys

    def __init__(self, *a, **kw):
        orig_init(self, *a, **kw)
        try:
            if not isinstance(self._executor, _TimedExecutor):
                self._executor = _TimedExecutor(self._executor)
        except Exception as e:  # noqa: BLE001
            sys.stderr.write(f"{_TAG} executor wrap failed, timing off for this handle: {e!r}\n")

    def take_evicted_keys(self):
        keys = orig_evicted(self)
        try:
            if keys:
                _ST.add(evicted=len(keys))
        except Exception:  # noqa: BLE001
            pass
        return keys

    cls.__init__ = __init__
    cls.take_evicted_keys = take_evicted_keys
    cls._vpd_xfer_timing_patched = True
    sys.stderr.write(f"{_TAG} patched {_EMB}._MoriWorkerHandle (transfer pool timing) in pid {os.getpid()}\n")


def _patch_sta(m):
    cls = m._StandaloneSchedulerHandle
    if getattr(cls, "_vpd_xfer_timing_patched", False):
        return
    orig_lookup = cls.lookup

    def lookup(self, keys):
        t = time.monotonic()
        result = orig_lookup(self, keys)
        try:
            n = len(keys)
            unavailable = 1 if n and all(r is None for r in result) else 0
            _ST.sample("lookup_ms", (time.monotonic() - t) * 1e3, lookup_calls=1, lookup_keys=n,
                       lookup_unavail=unavailable)
        except Exception:  # noqa: BLE001
            pass
        return result

    cls.lookup = lookup
    cls._vpd_xfer_timing_patched = True
    sys.stderr.write(f"{_TAG} patched {_STA}._StandaloneSchedulerHandle.lookup in pid {os.getpid()}\n")


def _patch_sched(m):
    cls = m.UMBPStoreConnectorScheduler
    if getattr(cls, "_vpd_xfer_timing_patched", False):
        return
    orig_gnmt = cls.get_num_new_matched_tokens
    orig_meta = cls.build_connector_meta
    orig_take = cls.take_events
    step = {"gnmt": 0.0}  # one scheduler thread per engine core process

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        t = time.monotonic()
        try:
            return orig_gnmt(self, request, num_computed_tokens)
        finally:
            step["gnmt"] += time.monotonic() - t

    def build_connector_meta(self, scheduler_output):
        t = time.monotonic()
        try:
            return orig_meta(self, scheduler_output)
        finally:
            try:
                dt = (time.monotonic() - t) * 1e3
                g = step["gnmt"] * 1e3
                step["gnmt"] = 0.0
                with _ST.lock:
                    for key, val in (("meta_ms", dt), ("gnmt_step", g)):
                        xs = _ST.s.setdefault(key, [])
                        if len(xs) < _MAX_SAMPLES:
                            xs.append(val)
                _ST.add(steps=1)
            except Exception:  # noqa: BLE001
                pass

    def take_events(self):
        events = orig_take(self)
        try:
            n = sum(1 for e in events if type(e).__name__ == "BlockRemoved" and getattr(e, "medium", None) == "CPU")
            if n:
                _ST.add(evict_seen=n)
        except Exception:  # noqa: BLE001
            pass
        return events

    cls.get_num_new_matched_tokens = get_num_new_matched_tokens
    cls.build_connector_meta = build_connector_meta
    cls.take_events = take_events
    cls._vpd_xfer_timing_patched = True
    sys.stderr.write(f"{_TAG} patched {_SCHED}.UMBPStoreConnectorScheduler (lookup / build_meta timing) in pid "
                     f"{os.getpid()}\n")


def _patch_worker(m):
    cls = m.UMBPStoreConnectorWorker
    if getattr(cls, "_vpd_xfer_timing_patched", False):
        return
    orig = cls.get_finished

    def get_finished(self, finished_req_ids):
        try:
            _ST.sample("inflight", float(len(self._load_jobs)))
        except Exception:  # noqa: BLE001
            pass
        return orig(self, finished_req_ids)

    cls.get_finished = get_finished
    cls._vpd_xfer_timing_patched = True
    sys.stderr.write(f"{_TAG} patched {_WORKER}.UMBPStoreConnectorWorker.get_finished in pid {os.getpid()}\n")


def _safe(patch, target):
    def run(module):
        try:
            patch(module)
        except Exception as e:  # noqa: BLE001
            sys.stderr.write(f"{_TAG} patch of {target} failed, left unpatched: {e!r}\n")
    return run


def _hook(target, patch):
    patch = _safe(patch, target)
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
                patch(module)

            loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())


if _ON:
    _hook(_EMB, _patch_emb)
    _hook(_STA, _patch_sta)
    _hook(_SCHED, _patch_sched)
    _hook(_WORKER, _patch_worker)
