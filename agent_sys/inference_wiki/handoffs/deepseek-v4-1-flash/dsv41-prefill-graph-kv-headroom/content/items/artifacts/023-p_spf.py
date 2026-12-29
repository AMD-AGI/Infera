"""Shortest-remaining-prefill-first ordering for the prefill engine's scheduler: vllm#66705 backported as a runtime
patch, with the external-hit source rewritten for UMBP (12-01, cluster B).

What vllm#66705 does (open, 11-25; `--scheduling-policy shortest_prefill_first`): before every Scheduler.schedule(),
requests whose remaining prefill is known are sorted shortest first, stably, inside each queue -- `running` (prefill
chunks, by prompt tokens not computed yet), `kv_holding_waiting` (by tokens not computed yet) and the first 64 of
`waiting` / `async_kv_waiting` (by prompt tokens not covered by a FINISHED external lookup, a hit of 0 included).
A request whose remaining length is unknown (decode, no/unfinished external lookup, skip_reading_external_kv) keeps
its exact slot, and known requests are only permuted among the slots they already hold, so nothing ever moves past
an unknown request. Budgets, chunking, lookups, loads, allocation and preemption are untouched; the preemption victim
(last running) becomes the request with the most prefill left.

Why: AgentX is closed loop, so mean TTFT feeds throughput. On P the uncached tokens per request are heavy tailed
(p50 ~1.8k, cold turns 100k+); under FCFS a few long prefills set the TTFT of many short ones (P queue p90 50-130 at
c832-c864).

Differences from the PR (snapshot 9c1d45c2):
- No config change: the policy stays "fcfs" (the module wraps Scheduler.schedule), so --scheduling-policy is not
  touched and engine-arg validation is unchanged.
- External hits. The PR reads them from MooncakeStoreConnector (`LookupKeyClient.peek`); our tier is UMBP, which has
  no hook. Here UMBPStoreConnectorScheduler.get_num_new_matched_tokens is wrapped to remember, per request, the hit of
  every lookup that returned (local tokens + UMBP tokens, keyed by num_tokens and len(block_hashes) so a changed
  request is not matched). Mooncake P2P (kv_producer) never has a hit on P, so UMBP is the only source.
- Lookahead (VPD_P_SPF_LOOKAHEAD=1, off by default). UMBP looks a request up only when the admission loop reaches
  it, so without lookahead the waiting queue only gets reordered among requests that were reached but not admitted.
  With it, up to VPD_P_SPF_LA_PER_STEP waiting requests of the window per step get their UMBP lookup submitted on the
  connector's own lookup executor, exactly as `lookup_async` would (same _PendingLookup entry, same context: block-
  aligned local hit from KVCacheManager.get_num_cached_tokens, which only probes). When the admission loop reaches
  the request the real call consumes that pending lookup (it waits for it if the connector is in sync-lookup mode),
  so no extra RPC is made. A finished lookahead is read for the sort key by running the real matcher on it and then
  putting the pending entry and the request's LoadSpec back. Results older than VPD_P_SPF_LA_TTL_S are dropped so a
  stale hit is not loaded (the lookup -> load race of vllm#70360 widens with the result's age).
- Starvation guard (the PR has none): a known request waiting / running longer than VPD_P_SPF_MAX_WAIT_S since
  arrival (wall clock, Request.arrival_time) gets key -1, i.e. goes first among known requests. 0 disables it.
- VPD_P_SPF_RUNNING=0 leaves `running` in arrival order (only the waiting side is sorted).

Interaction notes: a long prefill already running still takes the whole token budget each step (the scheduler serves
`running` first), so SPF does not preempt it; short requests win when the budget frees. --long-prefill-token-threshold
is the knob that leaves budget for others in every step (separate arm). Composes with umbp_early_load (requests in
async_kv_waiting are sorted the same way) and umbp_touch_gpu_hits (both wrap get_num_new_matched_tokens; the hooks
chain). Decode engines have no prefill queue: enable on P only.

Loaded through p_spf.pth; does nothing unless VPD_P_SPF=1. Counters every VPD_P_SPF_LOG_S seconds:
"[p_spf] pid .. stats ...". Unit test (CPU, no vLLM needed): w/scripts/p_spf_test.py.
"""

import os
import sys
import threading
import time
from itertools import islice

_ON = os.environ.get("VPD_P_SPF") == "1"
WINDOW = int(os.environ.get("VPD_P_SPF_WINDOW", "64"))
MAX_WAIT_S = float(os.environ.get("VPD_P_SPF_MAX_WAIT_S", "120"))
SORT_RUNNING = os.environ.get("VPD_P_SPF_RUNNING", "1") == "1"
LOOKAHEAD = os.environ.get("VPD_P_SPF_LOOKAHEAD") == "1"
LA_PER_STEP = int(os.environ.get("VPD_P_SPF_LA_PER_STEP", "8"))
LA_TTL_S = float(os.environ.get("VPD_P_SPF_LA_TTL_S", "2.0"))
LOG_S = float(os.environ.get("VPD_P_SPF_LOG_S", "60"))

_SCHED = "vllm.v1.core.sched.scheduler"
_UMBP = "vllm.distributed.kv_transfer.kv_connector.v1.umbp.scheduler"
_MISSING = object()
_find_guard = threading.local()
_stats = {"steps": 0, "running": 0, "holding": 0, "waiting": 0, "aged": 0, "known": 0, "unknown": 0,
          "la_submit": 0, "la_peek": 0, "la_expired": 0, "la_wait": 0}
_last_log = [time.monotonic()]


# ---------------------------------------------------------------- ordering (pure Python; unit-tested on CPU)

def sorted_slots(requests, key):
    """`requests` with the known-key ones sorted (stably, ascending) among their own positions, or None if the order
    does not change. key(request) -> int | None; None = unknown, keeps its slot."""
    slots, keys = [], []
    for i, request in enumerate(requests):
        k = key(request)
        if k is not None:
            slots.append(i)
            keys.append(k)
    if len(slots) < 2:
        return None
    order = sorted(range(len(slots)), key=keys.__getitem__)
    if order == list(range(len(slots))):
        return None
    reordered = list(requests)
    for slot, src in zip(slots, order):
        reordered[slot] = requests[slots[src]]
    return reordered


def _aged(request, now):
    return MAX_WAIT_S > 0 and now - getattr(request, "arrival_time", now) >= MAX_WAIT_S


def running_key(request, now):
    remaining = request.num_prompt_tokens - request.num_computed_tokens
    if remaining <= 0:
        return None  # decode (on P: a finished prefill waiting for its KV send)
    return -1 if _aged(request, now) else remaining


def holding_key(request, now):
    return -1 if _aged(request, now) else request.num_tokens - request.num_computed_tokens


def waiting_key(request, now, known_hit):
    """known_hit(request) -> prefix tokens known to be cached (local + external) or None."""
    if getattr(request, "skip_reading_external_kv", False):
        return None
    if request.num_computed_tokens:
        remaining = request.num_tokens - request.num_computed_tokens
    else:
        hit = known_hit(request)
        if hit is None:
            return None
        # A full hit still computes its last token.
        remaining = request.num_tokens - min(hit, request.num_tokens - 1)
    return -1 if _aged(request, now) else remaining


def sort_list(requests, key):
    reordered = sorted_slots(list(requests), key)
    if reordered is None:
        return False
    requests[:] = reordered
    return True


def sort_queue(queue, key, window):
    """Sort the first `window` entries (all if None) of an FCFS deque-backed queue in place."""
    head = list(queue if window is None else islice(queue, window))
    reordered = sorted_slots(head, key)
    if reordered is None:
        return False
    for _ in range(len(head)):
        queue.popleft()
    queue.extendleft(reversed(reordered))
    return True


def reorder(running, kv_holding, waiting_queues, known_hit, now=None):
    """One step's ordering. Returns which queues changed (for the counters)."""
    now = time.time() if now is None else now
    changed = {"running": False, "holding": False, "waiting": False}
    if SORT_RUNNING and len(running) > 1:
        changed["running"] = sort_list(running, lambda r: running_key(r, now))
    if len(kv_holding) > 1:
        changed["holding"] = sort_queue(kv_holding, lambda r: holding_key(r, now), None)
    for queue in waiting_queues:
        if len(queue) > 1 and sort_queue(queue, lambda r: waiting_key(r, now, known_hit), WINDOW):
            changed["waiting"] = True
    return changed


# ---------------------------------------------------------------- UMBP known hits

class KnownHits:
    """Hits of finished UMBP lookups per request id: (num_tokens, num_hashes) -> local + external tokens."""

    def __init__(self, max_entries=65536):
        self.d = {}
        self.max_entries = max_entries

    def record(self, request, local_tokens, external_tokens):
        if len(self.d) >= self.max_entries:
            self.d.clear()  # bounded; request_finished normally pops
        self.d[request.request_id] = (request.num_tokens, len(request.block_hashes),
                                      local_tokens + max(0, external_tokens or 0))

    def get(self, request):
        v = self.d.get(request.request_id)
        if v is None or v[0] != request.num_tokens or v[1] != len(request.block_hashes):
            return None
        return v[2]

    def pop(self, request_id):
        self.d.pop(request_id, None)


def _umbp_schedulers(connector):
    """UMBPStoreConnectorScheduler objects behind the engine's connector (MultiConnector or UMBP itself)."""
    out = []
    for c in getattr(connector, "_connectors", None) or [connector]:
        cs = getattr(c, "connector_scheduler", None)
        if cs is not None and hasattr(cs, "_vpd_spf_known"):
            out.append(cs)
    return out


def _patch_umbp(m):
    cls = m.UMBPStoreConnectorScheduler
    if getattr(cls, "_vpd_spf_patched", False):
        return
    orig_init = cls.__init__
    orig_match = cls.get_num_new_matched_tokens
    orig_finished = cls.request_finished

    def __init__(self, *a, **kw):
        orig_init(self, *a, **kw)
        self._vpd_spf_known = KnownHits()
        self._vpd_spf_la = {}  # request id -> submit time (monotonic) of a lookahead lookup

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        rid = request.request_id
        t0 = self._vpd_spf_la.pop(rid, None) if hasattr(self, "_vpd_spf_la") else None
        if t0 is not None:
            pending = self._pending_lookups.get(rid)
            if pending is not None:
                if time.monotonic() - t0 > LA_TTL_S:
                    # Too old to trust for a load: drop it, the call below looks up afresh.
                    self._pending_lookups.pop(rid, None)
                    pending.future.cancel()
                    _stats["la_expired"] += 1
                elif not self.lookup_async and not pending.future.done():
                    # Sync-lookup mode would otherwise return None (skip) for an unfinished pending lookup.
                    _stats["la_wait"] += 1
                    try:
                        pending.future.result()
                    except Exception:  # noqa: BLE001 - the matcher below handles a failed future
                        pass
        n, load_async = orig_match(self, request, num_computed_tokens)
        known = getattr(self, "_vpd_spf_known", None)
        if known is not None and n is not None:
            known.record(request, num_computed_tokens, n)
        return n, load_async

    def request_finished(self, request, block_ids):
        known = getattr(self, "_vpd_spf_known", None)
        if known is not None:
            known.pop(request.request_id)
            self._vpd_spf_la.pop(request.request_id, None)
        return orig_finished(self, request, block_ids)

    cls.__init__ = __init__
    cls.get_num_new_matched_tokens = get_num_new_matched_tokens
    cls.request_finished = request_finished
    cls._vpd_spf_patched = True
    cls._vpd_spf_orig_match = orig_match
    sys.stderr.write(f"[p_spf] patched {_UMBP}.UMBPStoreConnectorScheduler (known hits, lookahead {LOOKAHEAD}) "
                     f"in pid {os.getpid()}\n")


def _lookahead(sched, umbp, waiting_queues):
    """Submit UMBP lookups for window requests with no known hit; read finished ones (see module docstring)."""
    m = sys.modules.get(_UMBP)
    if m is None or not hasattr(m, "_PendingLookup"):
        return
    budget = LA_PER_STEP
    now = time.monotonic()
    for queue in waiting_queues:
        for request in islice(queue, WINDOW):
            if request.num_computed_tokens or getattr(request, "skip_reading_external_kv", False):
                continue
            if umbp._vpd_spf_known.get(request) is not None:
                continue
            rid = request.request_id
            pending = umbp._pending_lookups.get(rid)
            if pending is not None:
                if rid in umbp._vpd_spf_la and pending.future.done():
                    _peek(umbp, request, pending)
                continue
            if budget <= 0 or not umbp.enable_lookup or umbp.runtime is None:
                continue
            hashes = tuple(request.block_hashes)
            align = umbp.hash_block_size if umbp.enable_partial_hash_hits else umbp.block_size
            if not hashes or request.num_tokens < align or not umbp.kv_cache_config.prefix_cacheable_group_ids:
                continue
            local = sched.kv_cache_manager.get_num_cached_tokens(request)
            local -= local % sched.block_size
            local -= local % umbp.block_size
            if request.num_tokens - 1 <= local:
                umbp._vpd_spf_known.record(request, local, 0)
                continue
            context = umbp._build_lookup_context(request, local, hashes)
            umbp._pending_lookups[rid] = m._PendingLookup(
                context, umbp._lookup_executor.submit(umbp.runtime.lookup, context.keys))
            umbp._vpd_spf_la[rid] = now
            budget -= 1
            _stats["la_submit"] += 1


def _peek(umbp, request, pending):
    """Run the real matcher on a finished lookahead lookup, then restore the pending entry and the LoadSpec so the
    admission call reuses it. Only for a context that still matches (else the matcher would look up synchronously)."""
    ctx = pending.context
    if ctx.request is not request or ctx.num_tokens != request.num_tokens or ctx.hashes != tuple(request.block_hashes):
        return
    rid = request.request_id
    saved_spec = umbp._load_specs.get(rid, _MISSING)
    t0 = umbp._vpd_spf_la.get(rid)
    try:
        n, _ = type(umbp)._vpd_spf_orig_match(umbp, request, ctx.local_tokens)
    except Exception:  # noqa: BLE001
        return
    finally:
        umbp._pending_lookups[rid] = pending
        if t0 is not None:
            umbp._vpd_spf_la[rid] = t0
        if saved_spec is _MISSING:
            umbp._load_specs.pop(rid, None)
        else:
            umbp._load_specs[rid] = saved_spec
    if n is not None:
        umbp._vpd_spf_known.record(request, ctx.local_tokens, n)
        _stats["la_peek"] += 1


# ---------------------------------------------------------------- scheduler hook

def _patch_sched(m):
    cls = m.Scheduler
    if getattr(cls, "_vpd_spf_patched", False):
        return
    orig_schedule = cls.schedule

    def schedule(self, *a, **kw):
        try:
            _step(self)
        except Exception as e:  # noqa: BLE001 - ordering is an optimization; never break a step
            if not getattr(self, "_vpd_spf_err", False):
                self._vpd_spf_err = True
                sys.stderr.write(f"[p_spf] pid {os.getpid()}: ordering failed, step runs unordered: {e!r}\n")
        return orig_schedule(self, *a, **kw)

    cls.schedule = schedule
    cls._vpd_spf_patched = True
    sys.stderr.write(f"[p_spf] patched {_SCHED}.Scheduler.schedule in pid {os.getpid()} (window {WINDOW}, "
                     f"max wait {MAX_WAIT_S:g}s, running {SORT_RUNNING}, lookahead {LOOKAHEAD} x{LA_PER_STEP})\n")


def _step(sched):
    from vllm.v1.core.sched.request_queue import SchedulingPolicy

    if sched.policy != SchedulingPolicy.FCFS:
        return
    umbps = _umbp_schedulers(sched.connector) if sched.connector is not None else []
    waiting_queues = (sched.waiting, sched.async_kv_waiting)
    if LOOKAHEAD and umbps:
        _lookahead(sched, umbps[0], waiting_queues)

    def known_hit(request):
        hits = [h for h in (u._vpd_spf_known.get(request) for u in umbps) if h is not None]
        if hits:
            _stats["known"] += 1
            return max(hits)
        _stats["unknown"] += 1
        return None

    if not umbps:
        known_hit = lambda request: None  # noqa: E731 - PR semantics: no connector source -> waiting untouched
    changed = reorder(sched.running, sched.kv_holding_waiting, waiting_queues, known_hit)
    _stats["steps"] += 1
    for k in ("running", "holding", "waiting"):
        _stats[k] += changed[k]
    now = time.monotonic()
    if now - _last_log[0] >= LOG_S:
        _last_log[0] = now
        sys.stderr.write(f"[p_spf] pid {os.getpid()} stats {_stats}\n")


# ---------------------------------------------------------------- import hooks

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
                    sys.stderr.write(f"[p_spf] patch of {fullname} failed: {e!r}\n")

            loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())


if _ON:
    _hook(_SCHED, _patch_sched)
    _hook(_UMBP, _patch_umbp)
