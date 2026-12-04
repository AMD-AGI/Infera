#!/usr/bin/env python3
"""Per-kernel breakdown of SGLang torch-profiler traces (one Chrome trace per decode rank).

For each trace: GPU kernel time by category and the top kernels, per profiled step (the step count is passed in, the
profiler records exactly that many forward steps), plus how much of the wall span the GPU was busy. With two directories
(B0 and R) it prints the categories side by side.

    analyze_trace.py STEPS DIR [DIR2]   # DIR: results/NAME/decode-prof (searched recursively for *.json / *.json.gz)
"""

import collections
import gzip
import json
import re
import sys
from pathlib import Path

# First match wins; order matters (e.g. "moe" before "gemm").
CATEGORIES = [
    ("moe", r"moe|fused_moe|mxmoe|a4w4|expert|topk_softmax|moe_sorting|kf_moe|gemm1_a4w4|moe2"),
    ("comm", r"allreduce|all_reduce|allgather|all_gather|reduce_scatter|reducescatter|nccl|rccl|cross_device|custom_ar|dp_scatter|dp_gather"),
    ("sparse_mla", r"sparse_mla|mla_|flash_mla|_fwd_kernel|attention|attn"),
    ("indexer", r"mqa_logits|indexer|paged_mqa|fp8_index|hadamard"),
    ("topk", r"topk|top_k|radix_select|sort"),
    ("gemm", r"gemm|matmul|cublas|hipblas|ck_|_mm_|bmm|wvsplitk|tgemm|linear"),
    ("norm_rope", r"norm|rope|rotary"),
    ("quant", r"quant|fp8|fp4|mxfp|scale"),
    ("elementwise", r"elementwise|vectorized|copy|fill|cat|index|gather|scatter|add|mul|silu|act"),
]


def load(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return json.load(f)


def category(name):
    low = name.lower()
    for cat, pat in CATEGORIES:
        if re.search(pat, low):
            return cat
    return "other"


def summarize(path, steps):
    events = load(path).get("traceEvents", [])
    kernels = [e for e in events if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    if not kernels:
        return None
    by_cat, by_name = collections.Counter(), collections.Counter()
    for e in kernels:
        dur = float(e.get("dur", 0)) / 1000.0  # us -> ms
        by_cat[category(e["name"])] += dur
        by_name[e["name"][:110]] += dur
    start = min(float(e["ts"]) for e in kernels)
    end = max(float(e["ts"]) + float(e.get("dur", 0)) for e in kernels)
    busy = sum(by_cat.values())
    return {
        "file": path.name,
        "span_ms": (end - start) / 1000.0,
        "busy_ms": busy,
        "per_step": {k: v / steps for k, v in by_cat.items()},
        "top": [(n, v / steps) for n, v in by_name.most_common(25)],
        "kernels": len(kernels),
    }


def report(directory, steps):
    files = sorted(p for p in Path(directory).rglob("*") if p.name.endswith((".json", ".json.gz")))
    sums = [s for s in (summarize(p, steps) for p in files) if s]
    if not sums:
        print(f"{directory}: no kernel events")
        return {}
    print(f"== {directory}: {len(sums)} traces, {steps} steps each")
    for s in sums:
        print(f"  {s['file']}: {s['kernels']} kernels, GPU busy {s['busy_ms']:.1f} ms over a {s['span_ms']:.1f} ms span "
              f"({100 * s['busy_ms'] / max(s['span_ms'], 1e-9):.0f}%), {s['busy_ms'] / steps:.2f} ms GPU per step")
    mean = collections.Counter()
    for s in sums:
        for k, v in s["per_step"].items():
            mean[k] += v / len(sums)
    print("  per step (mean over ranks), ms:")
    for k, v in mean.most_common():
        print(f"    {k:12s} {v:7.2f}")
    print("  top kernels (first trace), ms per step:")
    for n, v in sums[0]["top"]:
        print(f"    {v:7.3f}  {n}")
    return mean


def main():
    steps = int(sys.argv[1])
    means = [report(d, steps) for d in sys.argv[2:]]
    if len(means) == 2 and all(means):
        a, b = means
        print(f"\n== side by side (ms per step): {sys.argv[2]} vs {sys.argv[3]}")
        for k in sorted(set(a) | set(b), key=lambda k: -(a.get(k, 0) + b.get(k, 0))):
            print(f"  {k:12s} {a.get(k, 0):7.2f} {b.get(k, 0):7.2f}  diff {a.get(k, 0) - b.get(k, 0):+7.2f}")
        print(f"  {'total':12s} {sum(a.values()):7.2f} {sum(b.values()):7.2f}  diff {sum(a.values()) - sum(b.values()):+7.2f}")


if __name__ == "__main__":
    main()
