#!/usr/bin/env python3
"""Per step: mean us of full-layer routed-MoE stage1/stage2, input quant, sort P23 (first 20 MoE calls = full layers).
Usage: moe_layer_times.py <sglang|vllm> <trace.json.gz>"""
import gzip, json, re, sys, statistics as S
eng, path = sys.argv[1], sys.argv[2]
d = json.load(gzip.open(path)); ev = d.get("traceEvents", d)
X = [e for e in ev if e.get("ph") == "X"]
if eng == "sglang":
    st = [e for e in X if str(e.get("name","")).startswith("step[") and e.get("cat") == "gpu_user_annotation" and e["dur"] < 1.5e6]
else:
    st = [e for e in X if e.get("cat") == "gpu_user_annotation" and re.match(r"execute_context_\d+\((\d+)\)_generation_0\(0\)", str(e.get("name",""))) and e["dur"] > 1e5]
st.sort(key=lambda e: e["ts"])
K = sorted([e for e in X if e.get("cat") == "kernel"], key=lambda e: e["ts"])
pat = {"s1": r"moe1|gemm1_a4w4|mxmoe_g1", "s2": r"moe2|gemm2_a4w4", "q": r"dynamic_per_group_scaled_quant", "sortP23": r"MoeSortingMultiPhaseKernel_P23", "gate": r"topk_gating|topkGating"}
for s in st:
    ks = [k for k in K if s["ts"] <= k["ts"] < s["ts"]+s["dur"]]
    out = {}
    for n, p in pat.items():
        v = [k["dur"] for k in ks if re.search(p, k["name"])]
        out[n] = (len(v), S.mean(v[:20]) if v else 0, sum(v[:20])/1e3)
    print(f"{s['name'][:44]:44s} " + " ".join(f"{n}:n{c} {m:7.1f}us({t:5.1f}ms)" for n, (c, m, t) in out.items()))
