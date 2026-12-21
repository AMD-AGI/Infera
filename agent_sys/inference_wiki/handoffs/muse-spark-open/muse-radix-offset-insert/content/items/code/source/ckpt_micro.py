"""CPU micro of UnifiedRadixCache.checkpoint_into_tree's steps (unified_radix_cache.py:1125-1260) on the image's code,
Python TreeCore (the image ships no Rust TreeCore extension and no cargo: runs/radix-probe-*), page 16, FULL + SWA
components (window 2048), real CPU pools with tiny heads, no HiCache controller.

Workload: one agentic conversation grows turn by turn: shared system prefix, then per turn NEW new prompt tokens are
checkpointed (insert of the whole prompt key) and OUT output tokens follow (insert of prompt + output), so the
request's path in the tree gets ~2 nodes deeper per turn, as in a long multi-turn session. At chosen turns the steps
of one prompt checkpoint are timed separately:
  slice   token_ids = full_untruncated_fill_ids[:up_to]                    (array copy, O(prefix))
  key     RadixKey(token_ids[:eff]).page_aligned(16)                       (array copies, O(prefix))
  values  req_to_token[row, :len].to(int64, copy=True)                     (tensor copy, O(prefix))
  insert  URC.insert(key, values)                                          (tree walk)
  prompt  URC.insert(prompt_key ...) - the prompt-boundary split insert    (second walk; only when output exists)
  path    path_device_indices(last node)                                   (torch.cat over the path, O(prefix))
  write   req_to_token_pool.write(row, [protected, len))                   (O(new))
plus a cProfile of the insert at the largest prefix.
Usage: python ckpt_micro.py --output DIR [--new 6484] [--out 512] [--target 475000]
"""
import argparse
import cProfile
import io
import json
import os
import pstats
import sys
import time
from array import array

import torch

p = argparse.ArgumentParser()
p.add_argument("--output", default="/agent-sys-workspace/runtime/results")
p.add_argument("--candidate", default="")
p.add_argument("--new", type=int, default=6480)  # multiples of the page keep each page on one KV page
p.add_argument("--out", type=int, default=512)
p.add_argument("--system", type=int, default=20000)
p.add_argument("--target", type=int, default=475000)
p.add_argument("--reps", type=int, default=5)
a = p.parse_args()
os.makedirs(a.output, exist_ok=True)
sys.path.insert(0, "/agent-sys-workspace/effective")  # sglang/test fixtures live in the effective tree

from sglang.srt.mem_cache.base_prefix_cache import InsertParams  # noqa: E402
from sglang.srt.mem_cache.cache_init_params import CacheInitParams  # noqa: E402
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool  # noqa: E402
from sglang.srt.mem_cache.radix_cache import RadixKey  # noqa: E402
from sglang.srt.mem_cache.unified_cache.components import ComponentType  # noqa: E402
from sglang.srt.mem_cache.unified_memory_pool import init_unified_swa_pools  # noqa: E402
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache  # noqa: E402
from sglang.test.unified_allocator_fixtures import setup_allocator_context  # noqa: E402

PAGE = 16
CAP = 1 << 20  # tokens per sub-pool
setup_allocator_context()
bundle = init_unified_swa_pools(
    device="cpu", kv_cache_dtype=torch.float16, head_num=1, head_dim=8, v_head_dim=8, swa_head_num=1,
    swa_head_dim=8, swa_v_head_dim=8, page_size=PAGE, start_layer=0, end_layer=2, swa_attention_layer_ids=[1],
    full_attention_layer_ids=[0], full_max_total_num_tokens=CAP, swa_max_total_num_tokens=CAP,
    enable_memory_saver=False, need_sort=False, lazy_compaction=False,
)
alloc = bundle.token_to_kv_pool_allocator
req_pool = ReqToTokenPool(size=4, max_context_len=CAP, device="cpu", enable_memory_saver=False)
cache = UnifiedRadixCache(CacheInitParams(
    disable=False, req_to_token_pool=req_pool, token_to_kv_pool_allocator=alloc, page_size=PAGE,
    sliding_window_size=2048, tree_components=(ComponentType.FULL, ComponentType.SWA)))
print("tree core:", type(cache.tree_core).__module__, type(cache.tree_core).__name__, flush=True)
row = 0
tokens = array("q")


def page_floor(n):
    return n // PAGE * PAGE


def grow(n_new):
    """append n_new tokens and their KV slots to the request record (req_to_token row)"""
    global tokens
    start = len(tokens)
    tokens.extend(range(20_000_000 + start, 20_000_000 + start + n_new))
    assert n_new % PAGE == 0
    slots = alloc.alloc(n_new)
    assert slots is not None
    req_pool.req_to_token[row, start:start + n_new] = slots.to(req_pool.req_to_token.dtype)


def checkpoint(prev_len, prompt_len=None, timed=False):
    """the steps of checkpoint_into_tree for one request (base path, not finished)"""
    t = {}
    t0 = time.perf_counter()
    token_ids = tokens[:len(tokens)]
    t1 = time.perf_counter()
    kv = req_pool.req_to_token[row, :len(token_ids)]
    key = RadixKey(token_ids[:len(token_ids)], None, is_bigram=False).page_aligned(PAGE)
    t2 = time.perf_counter()
    values = kv[:len(key)].to(dtype=torch.int64, copy=True)
    t3 = time.perf_counter()
    res = cache.insert(InsertParams(key=key, value=values, prev_prefix_len=prev_len, inserted_len=prev_len))
    t4 = time.perf_counter()
    if prompt_len is not None and 0 < page_floor(prompt_len) < len(key):
        pk = RadixKey(tokens[:prompt_len], None).page_aligned(PAGE)
        cache.insert(InsertParams(key=pk, value=values[:len(pk)], prev_prefix_len=len(pk), inserted_len=len(pk),
                                  priority=1))
    t5 = time.perf_counter()
    idx = cache.path_device_indices(res.last_device_node)
    t6 = time.perf_counter()
    req_pool.write((row, slice(prev_len, len(idx))), idx[prev_len:])
    t7 = time.perf_counter()
    if timed:
        t = {"slice": t1 - t0, "key": t2 - t1, "values": t3 - t2, "insert": t4 - t3, "prompt": t5 - t4,
             "path": t6 - t5, "write": t7 - t6, "total": t7 - t0}
    return res, len(idx), t


grow(a.system)
prev = 0
checkpoint(0)
prev = page_floor(len(tokens))
turn = 0
records = []
prompt_len = len(tokens)
while len(tokens) < a.target:
    turn += 1
    # new prompt part of this turn, then its checkpoint (the timed one), then output tokens and their checkpoint
    grow(a.new)
    prompt_len = len(tokens)
    depth = 0
    timed = True
    if timed:
        # one shot per turn (a checkpoint is not repeatable: the second one would free the request's own pages
        # as duplicates); the per-turn series gives the scaling with the prefix length
        res0, n, t = checkpoint(prev, timed=True)
        med = {k: v * 1e3 for k, v in t.items()}
        node = cache.tree_core.node_by_id(res0.last_device_node) if hasattr(cache.tree_core, "node_by_id") else None
        while node is not None and node.parent is not None:
            depth += 1
            node = node.parent
        rec = {"turn": turn, "prefix_tokens": prev, "tokens": len(tokens), "path_depth_nodes": depth,
               "ms_median": {k: round(v, 3) for k, v in med.items()}}
        print(json.dumps(rec), flush=True)
        records.append(rec)
    else:
        checkpoint(prev)
    prev = page_floor(prompt_len)
    grow(a.out)
    res, n, _t = checkpoint(prev, prompt_len=prompt_len)
    prev = page_floor(len(tokens))

# profile one checkpoint of a new prompt at the final size
grow(a.new)
pr = cProfile.Profile()
pr.enable()
_, n, t = checkpoint(prev, timed=True)
pr.disable()
s = io.StringIO()
pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(30)
prof = s.getvalue()
print(json.dumps({"final_checkpoint_ms": {k: round(v * 1e3, 3) for k, v in t.items()}, "tokens": len(tokens)}),
      flush=True)
print(prof, flush=True)
open(os.path.join(a.output, "ckpt_profile.txt"), "w").write(prof)
json.dump({"records": records, "final": {k: v * 1e3 for k, v in t.items()}}, open(os.path.join(a.output, "ckpt_micro.json"), "w"), indent=1)
print("DONE", flush=True)
