"""Equivalence test of the KF2 tree-core overlay (SGLANG_MAINTAINER_KF2_RADIX_OFFSET): two UnifiedRadixCaches (FULL + SWA,
real CPU pools) run the same seeded op sequence in lockstep, A with the switch off, B with it on (module global
toggled around B's calls). Ops: new conversation (fresh or branching from another one's page-aligned prefix, with the
shared prefix passed as protected), extend a conversation (new pages, prev_prefix_len = what it inserted before),
re-insert the same key, evict, and a deep conversation extended 120 times (long walks). After every op: insert
results, the cache actions applied (type + tensors), a canonical tree snapshot (keys, per-component values, priority,
hit count, eviction state) and the allocator's available sizes must be identical. A digest of the whole trace is
written; run once without the overlay mounted (pristine) to show pristine == off == on.
Configs: page 16 and page 1 (non-bigram, the served DFlash mode); page 16 bigram (the overlay leaves bigram walks
unchanged; this harness's bigram slot model is not exact, so a failure there in BOTH pristine and overlay runs is a
harness limit, not a finding).
Usage: python equiv_test.py --output DIR [--ops 600] [--label x]
"""
import argparse
import hashlib
import json
import os
import random
import sys
from array import array

import torch

p = argparse.ArgumentParser()
p.add_argument("--output", default="/agent-sys-workspace/runtime/results")
p.add_argument("--candidate", default="")
p.add_argument("--ops", type=int, default=600)
p.add_argument("--label", default="run")
a = p.parse_args()
os.makedirs(a.output, exist_ok=True)
sys.path.insert(0, "/agent-sys-workspace/effective")

from sglang.srt.mem_cache.base_prefix_cache import EvictParams, InsertParams  # noqa: E402
from sglang.srt.mem_cache.cache_init_params import CacheInitParams  # noqa: E402
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool  # noqa: E402
from sglang.srt.mem_cache.radix_cache import RadixKey  # noqa: E402
from sglang.srt.mem_cache.unified_cache import unified_tree_core as utc  # noqa: E402
from sglang.srt.mem_cache.unified_cache.components import ComponentType  # noqa: E402
from sglang.srt.mem_cache.unified_memory_pool import init_unified_swa_pools  # noqa: E402
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache  # noqa: E402
from sglang.test.unified_allocator_fixtures import setup_allocator_context  # noqa: E402

HAS = hasattr(utc, "_KF2_RADIX_OFFSET")
print("overlay present:", HAS, flush=True)
setup_allocator_context()


def build(page, eagle, cap_pages):
    bundle = init_unified_swa_pools(
        device="cpu", kv_cache_dtype=torch.float16, head_num=1, head_dim=8, v_head_dim=8, swa_head_num=1,
        swa_head_dim=8, swa_v_head_dim=8, page_size=page, start_layer=0, end_layer=2, swa_attention_layer_ids=[1],
        full_attention_layer_ids=[0], full_max_total_num_tokens=cap_pages * page,
        swa_max_total_num_tokens=cap_pages * page, enable_memory_saver=False, need_sort=False, lazy_compaction=False,
    )
    alloc = bundle.token_to_kv_pool_allocator
    req_pool = ReqToTokenPool(size=4, max_context_len=cap_pages * page, device="cpu", enable_memory_saver=False)
    cache = UnifiedRadixCache(CacheInitParams(
        disable=False, req_to_token_pool=req_pool, token_to_kv_pool_allocator=alloc, page_size=page, is_eagle=eagle,
        sliding_window_size=8 * page, tree_components=(ComponentType.FULL, ComponentType.SWA)))
    log = []
    orig = cache._apply_cache_action

    def rec(action):
        d = {"t": type(action).__name__}
        for k, v in sorted(vars(action).items()) if hasattr(action, "__dict__") else []:
            d[k] = v.tolist() if isinstance(v, torch.Tensor) else (
                [x.tolist() if isinstance(x, torch.Tensor) else repr(x) for x in v] if isinstance(v, (list, tuple))
                else repr(v) if not isinstance(v, (int, float, str, type(None))) else v)
        log.append(d)
        return orig(action)

    cache._apply_cache_action = rec
    return cache, alloc, log


def snapshot(cache, alloc):
    out = []

    def walk(node, depth):
        items = sorted(node.children.items(), key=lambda kv: repr(kv[0]))
        for ck, ch in items:
            key = ch.key
            comps = []
            for cd in ch.component_data:
                comps.append(None if cd.value is None else cd.value.tolist())
            out.append((depth, repr(ck), list(key.raw_token_ids()), key.is_bigram, ch.priority, ch.hit_count, comps))
            walk(ch, depth + 1)

    walk(cache.tree_core.root_node, 0)
    return {"tree": out, "avail": alloc.available_size(),
            "full_avail": alloc.full_available_size() if hasattr(alloc, "full_available_size") else None,
            "swa_avail": alloc.swa_available_size() if hasattr(alloc, "swa_available_size") else None}


def set_flag(on):
    if HAS:
        utc._KF2_RADIX_OFFSET = on


def run_config(page, eagle, seed):
    rng = random.Random(seed)
    caps = 4096
    A = build(page, eagle, caps)
    B = build(page, eagle, caps)
    convs = []  # per conversation: tokens array, slots tensor (tree indices after its last insert), inserted len
    next_tok = [1000]
    trace = []
    mism = 0

    def fresh_tokens(n):
        t = array("q", range(next_tok[0], next_tok[0] + n))
        next_tok[0] += n
        return t

    def both(fn):
        set_flag(False)
        ra = fn(A, 0)
        set_flag(True)
        rb = fn(B, 1)
        set_flag(False)
        return ra, rb

    def alloc_both(n):
        sa = A[1].alloc(n)
        sb = B[1].alloc(n)
        return sa, sb

    deep = None
    for op_i in range(a.ops):
        r = rng.random()
        u = page  # page-aligned unit
        if r < 0.05:
            ne = rng.choice([1, 4, 16]) * u
            ra, rb = both(lambda c, i: c[0].evict(EvictParams(num_tokens=ne, swa_num_tokens=0)))
            convs.clear()
            deep = None
            desc = ("evict",)
            _last.append((op_i, desc))
            res = (repr(ra), repr(rb))
        else:
            if r < 0.30 and convs:
                ci = rng.randrange(len(convs))
                c = convs[ci]
                n_new = rng.randint(1, 6) * u
                toks = array("q", c["toks"]) + fresh_tokens(n_new)
                prev = c["ins"]
                base = c["slots"]
                desc = ("extend", ci, n_new)
            elif r < 0.45 and convs:
                ci = rng.randrange(len(convs))
                c = convs[ci]
                toks = array("q", c["toks"])
                prev = c["ins"]
                base = c["slots"]
                desc = ("reinsert", ci)
            elif r < 0.60 or deep is not None and r < 0.8:
                if deep is None:
                    deep = {"toks": fresh_tokens(3 * u), "slots": None, "ins": 0}
                    convs.append(deep)
                c = deep
                n_new = rng.randint(1, 3) * u
                toks = array("q", c["toks"]) + fresh_tokens(n_new)
                prev = c["ins"]
                base = c["slots"]
                desc = ("deep", len(toks))
            else:
                if convs and rng.random() < 0.7:
                    pc = rng.choice(convs)
                    bp = rng.randint(0, len(pc["toks"]) // u) * u
                    toks = array("q", pc["toks"][:bp]) + fresh_tokens(rng.randint(1, 8) * u)
                    base = (pc["slots"][0][:bp], pc["slots"][1][:bp]) if pc["slots"] is not None and bp else None
                    prev = bp if base is not None else 0
                    if base is None:
                        prev = 0
                    desc = ("branch", bp, len(toks))
                else:
                    toks = fresh_tokens(rng.randint(1, 10) * u)
                    base, prev = None, 0
                    desc = ("fresh", len(toks))
                c = None
            _last.append((op_i, desc, prev, None if base is None else len(base[0]), len(toks)))
            nb = 0 if base is None else len(base[0])
            need = -(-(len(toks) - nb) // u) * u  # whole pages; slots past len(toks) stay allocated (same in A and B)
            sa, sb = alloc_both(max(need, u))
            if sa is None or sb is None:
                ra, rb = both(lambda cc, i: cc[0].evict(EvictParams(num_tokens=64 * u)))
                convs.clear()
                deep = None
                trace.append({"op": op_i, "desc": ["evict-for-space"], "a": repr(ra), "b": repr(rb)})
                continue
            if base is None:
                va, vb = sa, sb
            else:
                va, vb = torch.cat([base[0], sa]), torch.cat([base[1], sb])
            va, vb = va[:len(toks)], vb[:len(toks)]

            def ins(cache, i):
                key = RadixKey(array("q", toks), None)
                res = cache[0].insert(InsertParams(key=key, value=(va, vb)[i].clone(), prev_prefix_len=prev,
                                                   inserted_len=prev))
                path = cache[0].path_device_indices(res.last_device_node)
                return res, path

            (ra, pa), (rb, pb) = both(ins)
            res = (repr((ra.prefix_len,)), repr((rb.prefix_len,)))
            if not torch.equal(pa, pb):
                mism += 1
            entry = c if c is not None else {"toks": None}
            entry["toks"] = array("q", toks[:len(pa) + (1 if eagle else 0)])
            entry["slots"] = (pa, pb)
            entry["ins"] = len(pa)
            if c is None:
                convs.append(entry)
        sa_ = snapshot(A[0], A[1])
        sb_ = snapshot(B[0], B[1])
        same = sa_ == sb_ and A[2] == B[2] and res[0] == res[1]
        if not same:
            mism += 1
        trace.append({"op": op_i, "desc": list(map(str, desc)), "res": res[0], "same": same,
                      "snap": hashlib.sha256(json.dumps(sa_, sort_keys=True).encode()).hexdigest(),
                      "actions": hashlib.sha256(json.dumps(A[2], sort_keys=True, default=str).encode()).hexdigest()})
        A[2].clear()
        B[2].clear()
    return trace, mism


summary = {"overlay_present": HAS}
digests = {}
_last = []
for page, eagle in ((16, False), (1, False), (16, True)):
    try:
        trace, mism = run_config(page, eagle, seed=page * 10 + int(eagle))
    except Exception:
        print("FAILED in config", page, eagle, "last ops:", _last[-6:], flush=True)
        raise
    dg = hashlib.sha256(json.dumps([(t.get("res"), t.get("snap"), t.get("actions")) for t in trace]).encode()).hexdigest()
    ops = {}
    for t in trace:
        ops[t["desc"][0]] = ops.get(t["desc"][0], 0) + 1
    rec = {"page": page, "eagle": eagle, "ops": len(trace), "op_mix": ops, "mismatches_off_vs_on": mism,
           "trace_digest_A_off": dg}
    print(json.dumps(rec), flush=True)
    summary[f"p{page}_e{int(eagle)}"] = rec
    json.dump(trace, open(os.path.join(a.output, f"trace_p{page}_e{int(eagle)}_{a.label}.json"), "w"))
json.dump(summary, open(os.path.join(a.output, f"equiv_{a.label}.json"), "w"), indent=1)
print("DONE", flush=True)
