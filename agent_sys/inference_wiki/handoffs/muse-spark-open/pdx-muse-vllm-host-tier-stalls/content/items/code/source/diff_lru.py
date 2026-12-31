#!/usr/bin/env python3
"""Differential test + timing: deployed LRUCachePolicy vs archive lru_split, fed identical op streams.

Modes
  fuzz   : random policy-level op streams (insert / mark_(non_)evictable / on_request_access / on_request_finished /
           evict with random protected sets / remove / clear), small capacities, many seeds. Full state compared
           after every op.
  stream : manager-like r28 stream (prepare/complete_load, prepare/complete_store with eviction, on_request_finished)
           at capacity up to 2M chunks; every evict result compared (keys, chunk ids, order), full state every
           --check-every requests; per-op CPU time reported for old and new.
Module source: --real imports vllm.v1.kv_offload.cpu.policies.lru (inside the served image / overlay); default uses
the stub tree next to this file (deployed lru.py/base.py copies + a 10-line kv_offload/base.py stub).
Exit 0 = no mismatch. Usage: diff_lru.py fuzz [--seeds 200] | diff_lru.py stream [--capacity 2e6 --requests 4000]
"""
import argparse, os, random, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=("fuzz", "stream"))
ap.add_argument("--real", action="store_true")
ap.add_argument("--seeds", type=int, default=200)
ap.add_argument("--ops", type=int, default=3000)
ap.add_argument("--capacity", type=float, default=2e6)
ap.add_argument("--convs", type=int, default=450)
ap.add_argument("--requests", type=int, default=4000)
ap.add_argument("--check-every", type=int, default=500)
ap.add_argument("--load-frac", type=float, default=0.3)
ap.add_argument("--gc", choices=("on", "off", "freeze"), default="on",
                help="stream timing: Python GC on (default), off, or gc.freeze() after the fill phase")
a = ap.parse_args()

here = os.path.dirname(os.path.abspath(__file__))
if not a.real:
    sys.path.insert(0, os.path.join(here, "stub"))
    sys.path.insert(0, here)
os.environ.pop("MAINTAINER_LRU_SPLIT", None)
import importlib  # noqa: E402
L = importlib.import_module("vllm.v1.kv_offload.cpu.policies.lru")
ChunkStatus = importlib.import_module("vllm.v1.kv_offload.cpu.policies.base").ChunkStatus
try:
    S = importlib.import_module("vllm.maintainer_lru_split")
except ImportError:
    S = importlib.import_module("archive_lru_split")
Orig = getattr(L, "_MAINTAINER_ORIG_LRU", L.LRUCachePolicy)
assert not getattr(Orig, "maintainer_lru_split", False), "original class expected"
Split = S.make_split_class(Orig)
_MUT = os.environ.get("DIFF_LRU_MUTANT", "")  # self-test of the harness: a deliberately broken Split must fail
if _MUT == "drop_sl":
    Split._ordered = lambda self: ((r, k) for k, r in self._fin.items())
elif _MUT == "ignore_protected":
    _ev = Split.evict
    Split.evict = lambda self, n, protected: _ev(self, n, set())
elif _MUT == "fin_always":
    def _ix(self, key):
        self._unindex(key); self._fin[key] = self._ranks[key]
    Split._index = _ix


class Ctx:
    def __init__(self, positions):
        self._state, self._pos = {}, positions
    def get_state(self, t): return self._state.get(t)
    def set_state(self, s): self._state[type(s)] = s
    def get_offload_key_position(self, k): return self._pos.get(k)


def state(p):
    return (sorted(p.chunks), sorted(p._evictable), sorted(p._ranks.items()),
            sorted((k, c.chunk_id, c.ref_cnt) for k, c in p.chunks.items()), p._next_rank)


def evres(r):
    return None if r is None else [(k, c.chunk_id, c.ref_cnt) for k, c in r]


# ------------------------------------------------------------------ fuzz
def fuzz(seed):
    rnd = random.Random(seed)
    cap = rnd.choice((8, 40, 200, 1500))
    P = [Orig(cap), Split(cap)]
    nid = [0]
    keyspace = [bytes([rnd.randrange(256) for _ in range(6)]) + i.to_bytes(4, "big") for i in range(cap * 3)]
    ctxs = []
    for op in range(a.ops):
        r = rnd.random()
        if r < 0.02 and ctxs:
            ctxs.pop(rnd.randrange(len(ctxs)))
        if r < 0.12 or not ctxs:
            pos = {k: rnd.randrange(0, 4096) * 64 for k in rnd.sample(keyspace, rnd.randrange(1, min(60, len(keyspace))))}
            ctxs.append(pos)
        pos = rnd.choice(ctxs)
        # share request-scoped state per (policy, ctx): keep one Ctx pair per position map
        pair = fuzz_ctx.setdefault((seed, id(pos)), (Ctx(pos), Ctx(pos)))
        kind = rnd.random()
        out = []
        if kind < 0.25:  # insert a new key (ref -1 store, or ref 0)
            k = rnd.choice(keyspace)
            if k in P[0].chunks:
                continue
            ref0 = rnd.random() < 0.3
            for i, p in enumerate(P):
                c = ChunkStatus(nid[0]); c.ref_cnt = 0 if ref0 else -1
                p.insert(k, c, pair[i])
            nid[0] += 1
        elif kind < 0.40:  # complete store / complete load -> evictable
            cands = [k for k, c in P[0].chunks.items() if c.ref_cnt in (-1, 1)]
            if not cands:
                continue
            k = rnd.choice(cands)
            for p in P:
                c = p.chunks[k]; c.ref_cnt = 0; p.mark_evictable(k)
        elif kind < 0.50:  # prepare load -> non-evictable
            cands = list(P[0]._evictable)
            if not cands:
                continue
            k = rnd.choice(sorted(cands))
            for p in P:
                p.mark_non_evictable(k); p.chunks[k].ref_cnt = 1
        elif kind < 0.65:
            ks = rnd.sample(list(pos), rnd.randrange(1, len(pos) + 1))
            for i, p in enumerate(P):
                p.on_request_access(ks, pair[i])
        elif kind < 0.75:
            groups = (tuple(sorted(pos, key=pos.get)),)
            for i, p in enumerate(P):
                p.on_request_finished(groups, set(), set(), pair[i])
        elif kind < 0.93:
            n = rnd.randrange(0, 6)
            prot = set(rnd.sample(keyspace, rnd.randrange(0, 10)))
            for p in P:
                out.append(evres(p.evict(n, prot)))
            if out[0] != out[1]:
                raise AssertionError(f"seed {seed} op {op}: evict {out[0]} != {out[1]}")
        elif kind < 0.99:  # failed store -> remove a not-ready key
            cands = [k for k, c in P[0].chunks.items() if c.ref_cnt == -1]
            if not cands:
                continue
            k = rnd.choice(sorted(cands))
            for p in P:
                p.remove(k)
        else:
            for p in P:
                p.clear()
            fuzz_ctx.clear()
        if state(P[0]) != state(P[1]):
            raise AssertionError(f"seed {seed} op {op} kind {kind:.2f}: state differs")


fuzz_ctx: dict = {}


# ------------------------------------------------------------------ stream
class Sim:
    def __init__(self, cls, N):
        self.p, self.free, self.t = cls(N), list(range(N)), {}

    def tm(self, name, f, *x):
        t = time.process_time(); r = f(*x); d = time.process_time() - t
        s = self.t.setdefault(name, [0, 0.0, 0.0, 0, 0]); s[0] += 1; s[1] += d; s[2] = max(s[2], d)
        s[3] += d >= 0.1; s[4] += d >= 0.5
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
            c = p.get(k); c.ref_cnt -= 1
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
                c.ref_cnt = 0; p.mark_evictable(k)


def key(conv, blk, grp, tail=0):
    return conv.to_bytes(4, "big") + blk.to_bytes(4, "big") + tail.to_bytes(4, "big") + b"\0" * 20 + grp.to_bytes(4, "big")


def stream():
    import gc
    N = int(a.capacity)
    sims = [Sim(Orig, N), Sim(Split, N)]
    if a.gc == "off":
        gc.disable()
    gc_t = [0.0, 0.0, 0]
    def _cb(phase, info):
        if phase == "start":
            gc_t[0] = time.perf_counter()
        elif info.get("generation") == 2:
            gc_t[1] += time.perf_counter() - gc_t[0]; gc_t[2] += 1
    gc.callbacks.append(_cb)
    rnd = random.Random(1)
    turn = [0] * a.convs
    t0 = time.time()
    mism = 0
    for r in range(a.requests):
        cv = rnd.randrange(a.convs); turn[cv] += 1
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
            stored, ev = s.tm("prepare_store", s.prepare_store, full[prev * 4:] + tail, ctx)
            s.tm("complete_store", s.complete_store, stored)
            s.tm("on_request_finished", s.p.on_request_finished, (tuple(full), tuple(tail)), set(), set(), ctx)
            res.append((len(ld), stored, ev))
        if res[0] != res[1]:
            mism += 1
            raise AssertionError(f"request {r}: results differ (evict / stored)")
        if a.gc == "freeze" and r + 1 == a.requests // 2:
            gc.collect(); gc.freeze()
        if (r + 1) % a.check_every == 0:
            same = state(sims[0].p) == state(sims[1].p)
            print(f"req {r+1}: chunks {len(sims[0].p.chunks)} evictable {len(sims[0].p._evictable)} "
                  f"full-state equal {same} ({time.time()-t0:.0f}s)", flush=True)
            if not same:
                raise AssertionError(f"request {r}: state differs")
    print(f"stream: {a.requests} requests, capacity {N}, evict/store results identical at every request")
    print(f"gc={a.gc}: gen-2 collections {gc_t[2]}, {gc_t[1]:.1f}s wall in them (both policies)")
    print(f"{'op':22s} {'calls':>6s} | {'old tot s':>9s} {'max s':>6s} {'>=.1s':>5s} {'>=.5s':>5s} | "
          f"{'new tot s':>9s} {'max s':>6s} {'>=.1s':>5s} {'>=.5s':>5s}")
    for k in sims[0].t:
        o, n = sims[0].t[k], sims[1].t[k]
        print(f"{k:22s} {o[0]:6d} | {o[1]:9.2f} {o[2]:6.3f} {o[3]:5d} {o[4]:5d} | {n[1]:9.2f} {n[2]:6.3f} {n[3]:5d} {n[4]:5d}")
    to = sum(v[1] for v in sims[0].t.values()); tn = sum(v[1] for v in sims[1].t.values())
    print(f"total CPU s: old {to:.1f}, new {tn:.1f}")


if a.mode == "fuzz":
    t = time.time()
    for sd in range(a.seeds):
        fuzz(sd)
    print(f"fuzz: {a.seeds} seeds x {a.ops} ops: no mismatch ({time.time()-t:.0f}s)")
else:
    stream()
