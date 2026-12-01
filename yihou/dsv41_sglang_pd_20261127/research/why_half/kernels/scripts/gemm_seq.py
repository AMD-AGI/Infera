#!/usr/bin/env python3
"""Dense-GEMM sequence of one step: prints each GEMM-like kernel in launch order with dur, plus layer index guess.
Usage: gemm_seq.py <sglang|vllm> <trace.json.gz> <step_index_after_filter>"""
import gzip, json, re, sys
eng, path, si = sys.argv[1], sys.argv[2], int(sys.argv[3])
d = json.load(gzip.open(path)); ev = d.get("traceEvents", d)
X = [e for e in ev if e.get("ph") == "X"]
if eng == "sglang":
    st = [e for e in X if str(e.get("name","")).startswith("step[") and e.get("cat") == "gpu_user_annotation" and e["dur"] < 1.5e6]
else:
    st = [e for e in X if e.get("cat") == "gpu_user_annotation" and re.match(r"execute_context_\d+\((\d+)\)_generation_0\(0\)", str(e.get("name",""))) and int(re.match(r"execute_context_\d+\((\d+)\)", e["name"]).group(1)) >= 16000 and e["dur"] > 1e5]
st.sort(key=lambda e: e["ts"]); s = st[si]
G = re.compile(r"flydsl_mxfp8_gemm|flydsl_mxpsh|flydsl_bpreshuffle|bmm_a8w8|Cijk|hgemm|_gemm_afp8wfp8|gemm_a8w8|mfma_moe1|gemm1_a4w4|opus_mla|_sparse_mla|mhc|hc_prenorm|topk_gating|engram")
ks = sorted([e for e in X if e.get("cat") == "kernel" and s["ts"] <= e["ts"] < s["ts"] + s["dur"]], key=lambda e: e["ts"])
print(f"# {s['name'][:80]} dur={s['dur']/1e3:.1f} ms")
for k in ks:
    n = k["name"]
    if G.search(n):
        a = k.get("args", {})
        print(f"{(k['ts']-s['ts'])/1e3:9.2f} {k['dur']:8.1f}us  grid={a.get('grid')} blk={a.get('block')}  {n[:90]}")
