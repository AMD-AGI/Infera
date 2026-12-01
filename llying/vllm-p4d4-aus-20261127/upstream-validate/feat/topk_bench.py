# Per-call time of the DSA indexer decode top-k (k = 2048): the existing path (`_topk`: AITER or vLLM's
# kernel by shape) vs fork PR #17's Triton top-k, each captured in a HIP graph and replayed, as in a
# FULL-graph decode step. Rows = one DP rank's decode rows (requests x (1 + MTP drafts)).
import json
import sys

import torch

from vllm.v1.attention.ops.rocm_paged_mxfp4_indexer import _topk
from vllm.v1.attention.ops.rocm_triton_indexer_topk import triton_decode_top_k, use_triton_decode_top_k

K = 2048
torch.manual_seed(0)


def lengths_for(kind, rows):
    if kind.startswith("uniform"):
        return [int(kind.split("-")[1]) * 1024] * rows
    if kind == "skew":  # inputs 64K x [0.05, 1.95], as in the skewed serving bench
        return torch.randint(3277, 127796, (rows,)).tolist()
    if kind == "tail":  # one 400K row, the rest 8K
        return [400 * 1024] + [8 * 1024] * (rows - 1)
    if kind == "agentx":  # a few long sessions among many short ones
        return [(200 if r % 16 == 0 else 24) * 1024 for r in range(rows)]
    raise ValueError(kind)


def graph_time(fn, iters=50):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    g.replay(); torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(iters):
        g.replay()
    b.record(); torch.cuda.synchronize()
    return a.elapsed_time(b) / iters * 1e3  # us


out = []
for kind in ["uniform-2", "uniform-64", "skew", "agentx", "tail"]:
    for rows in [16, 64, 104, 128]:
        lens = lengths_for(kind, rows)
        width = (max(lens) + 3) // 4 * 4
        logits = torch.randn(rows, width, device="cuda", dtype=torch.float32)
        lengths = torch.tensor(lens, device="cuda", dtype=torch.int32)
        o1 = torch.empty(rows, K, device="cuda", dtype=torch.int32)
        o2 = torch.empty_like(o1)
        ok = use_triton_decode_top_k(logits, lengths, o2, K)
        t_base = graph_time(lambda: _topk(logits, lengths, o1, K))
        t_tri = graph_time(lambda: triton_decode_top_k(logits, lengths, o2, K)) if ok else None
        same = None
        if ok:
            v1 = torch.where(o1 >= 0, torch.gather(logits, 1, o1.clamp(min=0).long()), -1e30).sort(1).values
            v2 = torch.where(o2 >= 0, torch.gather(logits, 1, o2.clamp(min=0).long()), -1e30).sort(1).values
            same = bool(torch.equal(v1, v2))
        r = dict(kind=kind, rows=rows, max_len=max(lens), base_us=round(t_base, 1),
                 triton_us=None if t_tri is None else round(t_tri, 1), same_values=same)
        print(json.dumps(r), flush=True)
        out.append(r)
        del logits
json.dump(out, open(sys.argv[1], "w"), indent=1)
