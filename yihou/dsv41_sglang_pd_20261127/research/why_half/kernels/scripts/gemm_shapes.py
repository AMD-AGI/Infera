#!/usr/bin/env python3
"""Per (dense-GEMM kernel name, grid) mean us/call and calls/step over steady steps.
Usage: gemm_shapes.py <sglang|vllm> <trace.json.gz> [skip_first]"""
import gzip, json, re, sys, collections
eng, path = sys.argv[1], sys.argv[2]; skip = int(sys.argv[3]) if len(sys.argv) > 3 else 0
d = json.load(gzip.open(path)); ev = d.get("traceEvents", d)
X = [e for e in ev if e.get("ph") == "X"]
if eng == "sglang":
    st = [e for e in X if str(e.get("name","")).startswith("step[") and e.get("cat") == "gpu_user_annotation" and e["dur"] < 1.5e6]
else:
    st = [e for e in X if e.get("cat") == "gpu_user_annotation" and re.match(r"execute_context_\d+\((\d+)\)_generation_0\(0\)", str(e.get("name",""))) and int(re.match(r"execute_context_\d+\((\d+)\)", e["name"]).group(1)) >= 16000 and e["dur"] > 1e5]
st.sort(key=lambda e: e["ts"]); st = st[skip:]
G = re.compile(r"flydsl_mxfp8_gemm|flydsl_mxpsh|flydsl_bpreshuffle|bmm_a8w8|Cijk|hgemm|_gemm_afp8wfp8|_mxfp8_quant_kernel|_scale_layout_kernel|_rmsnorm_fake_quant|topk_gating|topkGating|silu_and_mul")
agg = collections.defaultdict(list)
ks = [e for e in X if e.get("cat") == "kernel" and G.search(e["name"])]
for s in st:
    for k in ks:
        if s["ts"] <= k["ts"] < s["ts"] + s["dur"]:
            g = (k.get("args") or {}).get("grid")
            agg[(k["name"][:70], str(g))].append(k["dur"])
n = len(st)
print(f"# {path} steps={n}")
for (nm, g), v in sorted(agg.items(), key=lambda x: -sum(x[1])):
    if sum(v)/n < 50: continue
    print(f"{sum(v)/n/1e3:7.2f} ms  {len(v)/n:5.1f}/step  {sum(v)/len(v):7.1f} us  grid={g:14s} {nm}")
