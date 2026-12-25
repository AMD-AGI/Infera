#!/usr/bin/env python3
"""Stream micro-benchmark: LRUCachePolicy on upstream main (lazy heap) vs this PR.

Both classes are fed the identical manager-like op stream (prepare/complete_load,
prepare/complete_store with eviction, on_request_finished) of a multi-turn
workload at a capacity of --capacity chunks. Every evict/store result is compared
(keys, chunk ids, order); full policy state is compared every --check-every
requests. Per-op CPU time (time.process_time) is reported: calls, total, max,
count >= 0.1 s, count >= 0.5 s.

Modules: stub/vllm/v1/kv_offload/cpu/policies/{lru_main.py (main @ f2f1fb71),
lru.py (this PR), base.py (main)}; stub/vllm/v1/kv_offload/base.py is a minimal
stand-in for OffloadKey/ReqContext (the policies only use those).
"""

import argparse
import gc
import os
import random
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--capacity", type=float, default=2e6)
ap.add_argument("--convs", type=int, default=450)
ap.add_argument("--requests", type=int, default=7000)
ap.add_argument("--check-every", type=int, default=1000)
ap.add_argument("--load-frac", type=float, default=0.3)
ap.add_argument("--gc", choices=("on", "off"), default="on")
a = ap.parse_args()

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "stub"))
from vllm.v1.kv_offload.base import ReqContext as Ctx  # noqa: E402
from vllm.v1.kv_offload.cpu.policies.base import ChunkStatus  # noqa: E402
from vllm.v1.kv_offload.cpu.policies.lru import LRUCachePolicy as New  # noqa: E402
from vllm.v1.kv_offload.cpu.policies.lru_main import (  # noqa: E402
    LRUCachePolicy as Main,
)

assert hasattr(Main, "_maybe_compact_heap") and not hasattr(New, "_maybe_compact_heap")


def state(p):
    return (
        sorted(p.chunks),
        sorted(p._evictable),
        sorted(p._ranks.items()),
        sorted((k, c.chunk_id, c.ref_cnt) for k, c in p.chunks.items()),
        p._next_rank,
    )


def evres(r):
    return None if r is None else [(k, c.chunk_id, c.ref_cnt) for k, c in r]


class Sim:
    def __init__(self, cls, n):
        self.p, self.free, self.t = cls(n), list(range(n)), {}

    def tm(self, name, f, *x):
        t = time.process_time()
        r = f(*x)
        d = time.process_time() - t
        s = self.t.setdefault(name, [0, 0.0, 0.0, 0, 0])
        s[0] += 1
        s[1] += d
        s[2] = max(s[2], d)
        s[3] += d >= 0.1
        s[4] += d >= 0.5
        return r

    def prepare_load(self, keys, ctx):
        p = self.p
        for k in keys:
            c = p.get(k)
            if c.ref_cnt == 0:
                p.mark_non_evictable(k)
            c.ref_cnt += 1
        p.on_request_access(keys, ctx)

    def complete_load(self, keys):
        p = self.p
        for k in keys:
            c = p.get(k)
            c.ref_cnt -= 1
            if c.ref_cnt == 0:
                p.mark_evictable(k)

    def prepare_store(self, keys, ctx):
        p = self.p
        new = [k for k in keys if p.get(k) is None]
        p.on_request_access([k for k in keys if p.get(k) is not None], ctx)
        need = len(new) - len(self.free)
        ev = []
        if need > 0:
            ev = p.evict(need, set(keys))
            if ev is None:
                return [], None
            for _, c in ev:
                self.free.append(c.chunk_id)
        for k in new:
            p.insert(k, ChunkStatus(self.free.pop()), ctx)
        return new, evres(ev)

    def complete_store(self, keys):
        p = self.p
        for k in keys:
            c = p.get(k)
            if c is not None and not c.is_ready:
                c.ref_cnt = 0
                p.mark_evictable(k)


def key(conv, blk, grp, tail=0):
    return (
        conv.to_bytes(4, "big")
        + blk.to_bytes(4, "big")
        + tail.to_bytes(4, "big")
        + b"\0" * 20
        + grp.to_bytes(4, "big")
    )


def main():
    n = int(a.capacity)
    sims = [Sim(Main, n), Sim(New, n)]
    if a.gc == "off":
        gc.disable()
    gc_t = [0.0, 0.0, 0]

    def _cb(phase, info):
        if phase == "start":
            gc_t[0] = time.perf_counter()
        elif info.get("generation") == 2:
            gc_t[1] += time.perf_counter() - gc_t[0]
            gc_t[2] += 1

    gc.callbacks.append(_cb)
    rnd = random.Random(1)
    turn = [0] * a.convs
    t0 = time.time()
    for r in range(a.requests):
        cv = rnd.randrange(a.convs)
        turn[cv] += 1
        nblk = min(131072, 4096 * turn[cv] + 8192) // 64
        prev = max(0, nblk - 64)
        full = [key(cv, b, g) for b in range(nblk) for g in range(4)]
        positions = {full[b * 4 + g]: b * 64 for b in range(nblk) for g in range(4)}
        tail = [key(cv, nblk - 1 - i, 4 + g, tail=turn[cv]) for g in range(11) for i in range(32)]
        for i, k in enumerate(tail):
            positions[k] = (nblk - 1 - i % 32) * 64
        res = []
        for s in sims:
            ctx = Ctx(positions)
            resident = [k for k in full[: prev * 4] if (c := s.p.get(k)) is not None and c.is_ready]
            ld = resident[: int(len(resident) * a.load_frac)]
            if ld:
                s.tm("prepare_load", s.prepare_load, ld, ctx)
                s.tm("complete_load", s.complete_load, ld)
            stored, ev = s.tm("prepare_store", s.prepare_store, full[prev * 4 :] + tail, ctx)
            s.tm("complete_store", s.complete_store, stored)
            s.tm(
                "on_request_finished",
                s.p.on_request_finished,
                (tuple(full), tuple(tail)),
                set(),
                set(),
                ctx,
            )
            res.append((len(ld), stored, ev))
        if res[0] != res[1]:
            raise AssertionError(f"request {r}: results differ (evict / stored)")
        if (r + 1) % a.check_every == 0:
            same = state(sims[0].p) == state(sims[1].p)
            print(
                f"req {r + 1}: chunks {len(sims[0].p.chunks)} evictable "
                f"{len(sims[0].p._evictable)} full-state equal {same} "
                f"({time.time() - t0:.0f}s)",
                flush=True,
            )
            if not same:
                raise AssertionError(f"request {r}: state differs")
    print(f"stream: {a.requests} requests, capacity {n}, evict/store results identical at every request")
    print(f"gc={a.gc}: gen-2 collections {gc_t[2]}, {gc_t[1]:.1f}s wall in them (both policies)")
    print(
        f"{'op':22s} {'calls':>6s} | {'main tot s':>10s} {'max s':>6s} {'>=.1s':>5s} {'>=.5s':>5s} | "
        f"{'new tot s':>9s} {'max s':>6s} {'>=.1s':>5s} {'>=.5s':>5s}"
    )
    for k in sims[0].t:
        o, w = sims[0].t[k], sims[1].t[k]
        print(
            f"{k:22s} {o[0]:6d} | {o[1]:10.2f} {o[2]:6.3f} {o[3]:5d} {o[4]:5d} | "
            f"{w[1]:9.2f} {w[2]:6.3f} {w[3]:5d} {w[4]:5d}"
        )
    to = sum(v[1] for v in sims[0].t.values())
    tn = sum(v[1] for v in sims[1].t.values())
    print(f"total CPU s: main {to:.1f}, new {tn:.1f}")


if __name__ == "__main__":
    main()
