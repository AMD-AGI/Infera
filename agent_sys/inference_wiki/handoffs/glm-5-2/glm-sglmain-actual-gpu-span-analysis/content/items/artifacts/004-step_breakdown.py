#!/usr/bin/env python3
"""Per-step decode breakdown from a SGLang GPU trace (one DP rank), steps cut at the target-verify metadata kernel.

Only the decode forward bursts are used (bursts with MoE kernels); the short bursts between them are the per-request
PD pre-allocations (alloc_extend, DtoH page indices), which are not per-step work and are reported separately.
For each step: wall time (verify metadata kernel to the next), GPU busy time, idle gaps, and busy time by category.

    step_breakdown.py TRACE.json.gz [TRACE ...]
"""

import collections
import gzip
import json
import statistics as st
import sys

STEP_MARK = "_fused_dsa_target_verify_metadata_kernel"
CATS = [  # first match wins
    ("moe_gemm", ("gemm1_a4w4", "gemm2_a4w4", "_a4w4_", "fused_moe", "moe_gemm", "kernel_moe", "mxfp4_moe", "fmoe", "flatmm")),
    ("moe_route", ("moe_sorting", "topk_softmax", "grouped_topk", "biased_grouped", "topk_reg", "append_shared_experts")),
    ("comm", ("ncclDevKernel", "lamport", "cross_device", "all_gather", "allgather", "reduce_scatter", "nccl", "rccl", "allreduce", "all_reduce")),
    ("sparse_mla", ("_sparse_mla", "sparse_mla", "mla_", "bmm_rope", "batched_gemm_a8w8", "flash_mla", "decode_attention", "_fwd_kernel", "kf_sparse")),
    ("indexer", ("mqa_logits", "dsa_topk", "indexer", "topk_transform", "coop_mb", "dsa_gfx950")),
    ("dense_gemm", ("gemm", "hgemm", "Cijk", "_scaled_mm", "bpreshuffle", "wvSplitK", "matmul")),
    ("norm_rope_quant", ("norm", "rope", "rotary", "quant", "act_", "silu")),
    ("spec_bookkeep", ("verify", "draft", "tree", "build_", "assign_", "_gather_rows", "argmax", "ArgMax",
                       "metadata", "_commit", "_prepare")),
    ("memcpy", ("Memcpy", "Memset", "fillBuffer")),
]


def cat(name):
    low = name.lower()
    for c, keys in CATS:
        if any(k.lower() in low for k in keys):
            return c
    return "other_elementwise" if "at::native" in name else "other"


def report(path):
    if path.endswith(".jsonl.gz"):  # GPU events streamed out by trace_gpu_events.py (large CPU+GPU traces)
        ev = [json.loads(line) for line in gzip.open(path, "rt")]
    else:
        ev = json.load(gzip.open(path))["traceEvents"]
    k = sorted((e for e in ev if e.get("ph", "X") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")),
               key=lambda e: e["ts"])
    bursts = [[k[0]]]
    for a, b in zip(k, k[1:]):
        if b["ts"] - (a["ts"] + a["dur"]) > 5000:
            bursts.append([])
        bursts[-1].append(b)
    fw = [b for b in bursts if sum("moe" in e["name"].lower() for e in b) > 50]
    other = [b for b in bursts if b not in fw]
    steps = []
    for b in fw:
        marks = [i for i, e in enumerate(b) if STEP_MARK in e["name"]]
        for i0, i1 in zip(marks, marks[1:]):
            steps.append(b[i0:i1])
    print(f"== {path.split('/')[-1]}: {len(fw)} forward bursts, {len(steps)} whole steps; "
          f"{len(other)} other bursts, {sum(e['dur'] for b in other for e in b) / 1000:.1f} ms GPU in them")
    if not steps:
        return
    wall = [(s[-1]["ts"] + s[-1]["dur"] - s[0]["ts"]) / 1000 for s in steps]
    busy = [sum(e["dur"] for e in s) / 1000 for s in steps]
    print(f"  step wall ms  mean {st.mean(wall):6.2f}  min {min(wall):6.2f}  max {max(wall):6.2f}")
    print(f"  GPU busy ms   mean {st.mean(busy):6.2f}   (idle {st.mean(wall) - st.mean(busy):5.2f} ms / step)")
    per = collections.Counter()
    for s in steps:
        for e in s:
            per[cat(e["name"])] += e["dur"] / 1000 / len(steps)
    for c, v in per.most_common():
        print(f"    {c:20s} {v:6.2f} ms")
    top = collections.Counter()
    for s in steps:
        for e in s:
            if cat(e["name"]) in ("other", "other_elementwise", "spec_bookkeep", "memcpy"):
                top[e["name"][:100]] += e["dur"] / 1000 / len(steps)
    print("  top uncategorised / bookkeeping kernels (ms / step):")
    for n, v in top.most_common(12):
        print(f"    {v:6.3f} {n}")


for p in sys.argv[1:]:
    report(p)
