#!/usr/bin/env python3
"""CPU unit test of instr/p_spf.py (shortest-remaining-prefill-first ordering, vllm#66705 backport). No vLLM, no GPU:
the ordering is pure Python and the UMBP hooks are exercised on stand-in classes with the attributes p_spf touches.

  python3 -I w/scripts/p_spf_test.py        (or: python3 -m pytest -q w/scripts/p_spf_test.py)

Covers the PR's test_shortest_prefill_first.py cases (running prefills ordered with decodes in place, KV-holding queue
ordered, waiting requests with known hits -- including 0 -- ordered among their own slots while unknown and
skip_reading_external_kv ones keep theirs, a full hit still counts its last token, stable ties, no connector leaves
waiting untouched, the 64-request window) plus this backport's parts: the starvation guard, the UMBP known-hit
record (signature check, request_finished), and the lookahead (submit, peek with pending/LoadSpec restored, TTL drop,
wait in sync-lookup mode).
"""

import os
import sys
import time
import types
import unittest
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, field

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "instr"))
os.environ.pop("VPD_P_SPF", None)  # import without installing hooks
import p_spf  # noqa: E402

p_spf.MAX_WAIT_S = 0.0  # guard off unless a test turns it on
p_spf.SORT_RUNNING = True
p_spf.WINDOW = 64


class Q(deque):
    """Stand-in for FCFSRequestQueue (a deque subclass)."""


_ids = iter(range(10 ** 6))


@dataclass(eq=False)
class R:
    num_prompt_tokens: int
    num_computed_tokens: int = 0
    output: int = 0
    skip_reading_external_kv: bool = False
    arrival_time: float = field(default_factory=time.time)
    request_id: str = field(default_factory=lambda: f"r{next(_ids)}")
    block_hashes: list = None

    def __post_init__(self):
        if self.block_hashes is None:
            self.block_hashes = [f"{self.request_id}:{i}".encode() for i in range(self.num_prompt_tokens // 128)]

    @property
    def num_tokens(self):
        return self.num_prompt_tokens + self.output


def no_hit(_r):
    return None


class Ordering(unittest.TestCase):
    def setUp(self):
        p_spf.MAX_WAIT_S = 0.0
        p_spf.SORT_RUNNING = True
        p_spf.WINDOW = 64

    def test_running_prefills_ordered_decodes_in_place(self):
        long_ = R(10000, 2000)
        dec = R(500, 500, output=3)  # decode: remaining prompt 0 -> unknown, keeps slot
        short = R(3000, 0)
        mid = R(6000, 1000)
        running = [long_, dec, short, mid]
        p_spf.reorder(running, Q(), (), no_hit)
        self.assertEqual(running, [short, dec, mid, long_])

    def test_running_off(self):
        p_spf.SORT_RUNNING = False
        running = [R(9000), R(100)]
        before = list(running)
        p_spf.reorder(running, Q(), (), no_hit)
        self.assertEqual(running, before)

    def test_holding_ordered(self):
        a, b, c = R(9000, 1000), R(4000, 3500), R(5000, 0)
        q = Q([a, b, c])
        p_spf.reorder([], q, (), no_hit)
        self.assertEqual(list(q), [b, c, a])

    def test_waiting_known_among_own_slots(self):
        k_long, unk, k_short, skip, k_zero = R(20000), R(100), R(8000), R(50, skip_reading_external_kv=True), R(9000)
        known = {k_long.request_id: 1000, k_short.request_id: 7000, k_zero.request_id: 0}
        q = Q([k_long, unk, k_short, skip, k_zero])
        p_spf.reorder([], Q(), (q,), lambda r: known.get(r.request_id))
        # remaining: k_long 19000, k_short 1000, k_zero 9000 -> slots 0,2,4 get k_short, k_zero, k_long
        self.assertEqual(list(q), [k_short, unk, k_zero, skip, k_long])

    def test_full_hit_counts_last_token_and_ties_stable(self):
        a, b, c = R(4096), R(4096), R(2048)
        known = {a.request_id: 4096, b.request_id: 4095, c.request_id: 2047}  # a full hit -> remaining 1
        q = Q([c, a, b])
        p_spf.reorder([], Q(), (q,), lambda r: known.get(r.request_id))
        self.assertEqual(list(q), [c, a, b])  # all remaining 1: ties keep their order
        self.assertEqual(p_spf.waiting_key(a, time.time(), lambda r: known.get(r.request_id)), 1)

    def test_partially_computed_waiting_uses_computed(self):
        a = R(10000, 9000)  # preempted / resumed: known without a lookup
        b = R(5000)
        q = Q([b, a])
        p_spf.reorder([], Q(), (q,), no_hit)
        self.assertEqual(list(q), [b, a])  # b unknown keeps slot 0; a alone among known
        c = R(3000, 1000)
        q = Q([a, b, c])
        p_spf.reorder([], Q(), (q,), no_hit)
        self.assertEqual(list(q), [a, b, c])  # a remaining 1000 < c remaining 2000

    def test_no_connector_leaves_waiting(self):
        q = Q([R(9000), R(10)])
        before = list(q)
        p_spf.reorder([], Q(), (q,), no_hit)
        self.assertEqual(list(q), before)

    def test_window(self):
        p_spf.WINDOW = 64
        reqs = [R(10000 - i) for i in range(70)]
        known = {r.request_id: 0 for r in reqs}
        q = Q(reqs)
        p_spf.reorder([], Q(), (q,), lambda r: known.get(r.request_id))
        self.assertEqual(list(q)[:64], list(reversed(reqs[:64])))
        self.assertEqual(list(q)[64:], reqs[64:])

    def test_starvation_guard(self):
        p_spf.MAX_WAIT_S = 30.0
        now = time.time()
        old_long = R(50000, arrival_time=now - 31)
        new_short = R(1000, arrival_time=now)
        new_mid = R(5000, arrival_time=now)
        known = {r.request_id: 0 for r in (old_long, new_short, new_mid)}
        q = Q([new_mid, old_long, new_short])
        p_spf.reorder([], Q(), (q,), lambda r: known.get(r.request_id), now=now)
        self.assertEqual(list(q), [old_long, new_short, new_mid])
        running = [R(9000, arrival_time=now), R(90000, arrival_time=now - 40)]
        p_spf.reorder(running, Q(), (), no_hit, now=now)
        self.assertEqual(running[0].num_prompt_tokens, 90000)


# ---------------------------------------------------------------- UMBP hook stand-ins

@dataclass(frozen=True)
class Ctx:
    request: object
    local_tokens: int
    num_tokens: int
    hashes: tuple
    keys: list


@dataclass(frozen=True)
class Pending:
    context: Ctx
    future: Future


class FakeUMBPScheduler:
    """Mimics UMBPStoreConnectorScheduler.get_num_new_matched_tokens's pending-lookup handling closely enough:
    the hit is the number of leading True keys x 128 tokens past local_tokens."""

    def __init__(self, lookup_async=False):
        self.lookup_async = lookup_async
        self.enable_lookup = True
        self.enable_partial_hash_hits = False
        self.hash_block_size = 128
        self.block_size = 128
        self.kv_cache_config = types.SimpleNamespace(prefix_cacheable_group_ids=[0])
        self._pending_lookups = {}
        self._load_specs = {}
        self.sync_lookups = 0
        self.pool = set()
        self.runtime = types.SimpleNamespace(lookup=lambda keys: [k in self.pool for k in keys])

        class Ex:
            def submit(_s, fn, *a):
                f = Future()
                f.set_result(fn(*a))
                return f

        self._lookup_executor = Ex()

    def _build_lookup_context(self, request, local, hashes):
        keys = [h.decode() for h in hashes[local // 128:]]
        return Ctx(request, local, request.num_tokens, hashes, keys)

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        hashes = tuple(request.block_hashes)
        pending = self._pending_lookups.get(request.request_id)
        if pending is not None and (pending.context.request is not request
                                    or pending.context.local_tokens != num_computed_tokens):
            self._pending_lookups.pop(request.request_id)
            pending = None
        if pending is not None and not pending.future.done():
            return None, False
        if pending is None:
            ctx = self._build_lookup_context(request, num_computed_tokens, hashes)
            if self.lookup_async:
                f = Future()
                self._pending_lookups[request.request_id] = Pending(ctx, f)
                return None, False
            self.sync_lookups += 1
            hits = self.runtime.lookup(ctx.keys)
        else:
            ctx = self._pending_lookups.pop(request.request_id).context
            hits = pending.future.result()
        n = 0
        for h in hits:
            if not h:
                break
            n += 128
        n = min(n, request.num_tokens - 1 - num_computed_tokens)
        if n > 0:
            self._load_specs[request.request_id] = ("spec", num_computed_tokens, n)
        return n, n > 0

    def request_finished(self, request, block_ids):
        return False, None


class UMBPHooks(unittest.TestCase):
    def setUp(self):
        mod = types.SimpleNamespace(UMBPStoreConnectorScheduler=type("S", (FakeUMBPScheduler,), {}),
                                    _PendingLookup=Pending)
        p_spf._patch_umbp(mod)
        self.cls = mod.UMBPStoreConnectorScheduler
        sys.modules[p_spf._UMBP] = mod
        p_spf.LA_TTL_S = 2.0
        p_spf.LA_PER_STEP = 8

    def tearDown(self):
        sys.modules.pop(p_spf._UMBP, None)

    def test_known_hits_recorded_and_signature_checked(self):
        u = self.cls()
        r = R(1024)
        u.pool = {h.decode() for h in r.block_hashes[:4]}
        n, _ = u.get_num_new_matched_tokens(r, 0)
        self.assertEqual(n, 512)
        self.assertEqual(u._vpd_spf_known.get(r), 512)
        r.output = 1  # request changed -> not matched
        self.assertIsNone(u._vpd_spf_known.get(r))
        r.output = 0
        u.request_finished(r, ())
        self.assertIsNone(u._vpd_spf_known.get(r))

    def _sched(self, u, local=0):
        return types.SimpleNamespace(block_size=128,
                                     kv_cache_manager=types.SimpleNamespace(get_num_cached_tokens=lambda r: local))

    def test_lookahead_submit_peek_and_reuse(self):
        u = self.cls()
        a, b = R(4096), R(2048)
        u.pool = {h.decode() for h in a.block_hashes[:30]} | {h.decode() for h in b.block_hashes[:2]}
        q = Q([a, b])
        p_spf._lookahead(self._sched(u), u, (q,))
        self.assertEqual(set(u._pending_lookups), {a.request_id, b.request_id})
        # next step: futures are done -> peek gives known hits; pending + LoadSpec restored
        p_spf._lookahead(self._sched(u), u, (q,))
        self.assertEqual(u._vpd_spf_known.get(a), 3840)
        self.assertEqual(u._vpd_spf_known.get(b), 256)
        self.assertIn(a.request_id, u._pending_lookups)
        self.assertNotIn(a.request_id, u._load_specs)
        # ordering uses them: b remaining 1792 < a remaining 256
        p_spf.reorder([], Q(), (q,), u._vpd_spf_known.get)
        self.assertEqual(list(q), [a, b])
        # admission reuses the pending lookup: no synchronous RPC
        n, _ = u.get_num_new_matched_tokens(a, 0)
        self.assertEqual((n, u.sync_lookups), (3840, 0))

    def test_lookahead_ttl_drops_stale(self):
        u = self.cls()
        a = R(2048)
        u.pool = {h.decode() for h in a.block_hashes}
        p_spf._lookahead(self._sched(u), u, (Q([a]),))
        u._vpd_spf_la[a.request_id] -= 10.0
        n, _ = u.get_num_new_matched_tokens(a, 0)
        self.assertEqual(u.sync_lookups, 1)  # looked up afresh
        self.assertEqual(n, 2047)

    def test_sync_mode_waits_for_unfinished_lookahead(self):
        u = self.cls()
        a = R(1024)
        f = Future()
        ctx = u._build_lookup_context(a, 0, tuple(a.block_hashes))
        u._pending_lookups[a.request_id] = Pending(ctx, f)
        u._vpd_spf_la[a.request_id] = time.monotonic()
        import threading
        threading.Timer(0.05, lambda: f.set_result([True, True, False])).start()
        n, _ = u.get_num_new_matched_tokens(a, 0)
        self.assertEqual((n, u.sync_lookups), (256, 0))

    def test_full_local_hit_is_known(self):
        u = self.cls()
        a = R(1024)
        p_spf._lookahead(self._sched(u, local=1024), u, (Q([a]),))
        self.assertEqual(u._vpd_spf_known.get(a), 1024)
        self.assertEqual(p_spf.waiting_key(a, time.time(), u._vpd_spf_known.get), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
