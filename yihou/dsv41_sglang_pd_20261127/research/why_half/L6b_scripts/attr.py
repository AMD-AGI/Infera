#!/usr/bin/env python3
"""Bucket attribution of an SGLang P torch trace (one DP rank): per step[EXTEND ...] span, kernel time per bucket,
GPU-busy union, idle inside the step and the gap to the next step. Usage: attr.py <trace.json.gz>"""
import gzip, json, re, sys, collections
B = [("comm", r"nccl|allgather|reduce_scatter|cross_device_reduce|all_reduce|rccl|AllReduce|AllGather"),
     ("moe_routed", r"moe|mfma_moe|a4w4|a8w4|topk_softmax|fused_mx|sort|grouped"),
     ("sparse_mla", r"sparse_mla|opus|flash_mla|mla|attn|attention"),
     ("indexer", r"mqa_logits|radix_topk|topk_transform|indexer|fp4_index"),
     ("mhc", r"mhc|hc_|sinkhorn"),
     ("engram", r"engram"),
     ("dense_gemm", r"flydsl|bmm|gemm|Cijk|bpreshuffle|matmul|mxfp8"),
     ("quant", r"quant|mxfp|fp8|cast"),
     ("copy_memset", r"Memcpy|Memset|copy|fill|index_put|elementwise|vectorized|reduce_kernel")]
def bucket(n):
    for k, p in B:
        if re.search(p, n, re.I): return k
    return "other"
d = json.load(gzip.open(sys.argv[1]))
ev = d.get("traceEvents", d)
steps = [e for e in ev if e.get("ph") == "X" and str(e.get("name", "")).startswith("step[") and e.get("cat") == "gpu_user_annotation"]
if not steps: steps = [e for e in ev if e.get("ph") == "X" and str(e.get("name", "")).startswith("step[")]
kern = [e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
steps.sort(key=lambda e: e["ts"]); kern.sort(key=lambda e: e["ts"])
print(f"steps={len(steps)} kernels={len(kern)}")
unb = collections.Counter()
for i, s in enumerate(steps):
    t0, t1 = s["ts"], s["ts"] + s["dur"]
    ks = [k for k in kern if k["ts"] >= t0 and k["ts"] < t1]
    agg = collections.Counter()
    for k in ks:
        b = bucket(k["name"]); agg[b] += k["dur"]
        if b == "other": unb[k["name"][:90]] += k["dur"]
    iv = sorted((k["ts"], k["ts"] + k["dur"]) for k in ks); busy = 0; cur = None
    for a, b_ in iv:
        if cur is None or a > cur[1]:
            if cur: busy += cur[1] - cur[0]
            cur = [a, b_]
        else: cur[1] = max(cur[1], b_)
    if cur: busy += cur[1] - cur[0]
    gap = (steps[i + 1]["ts"] - t1) / 1e3 if i + 1 < len(steps) else float("nan")
    tot = sum(agg.values())
    print(f"step {i}: {s['name'][:70]}")
    print(f"   wall={s['dur']/1e3:.1f}ms busy_union={busy/1e3:.1f}ms idle_in_step={(s['dur']-busy)/1e3:.1f}ms gap_to_next={gap:.1f}ms kernel_sum={tot/1e3:.1f}ms")
    print("   " + " ".join(f"{k}={v/1e3:.1f}" for k, v in agg.most_common()))
print("top unbucketed (ms over all steps):")
for n, v in unb.most_common(15): print(f"   {v/1e3:8.1f}  {n}")
