#!/usr/bin/env python3
"""Print the kernel sequence (name[:90], dur us) around MoE GEMM calls in one step of a torch trace.
Usage: moeseq.py <sglang|vllm> <trace.json.gz> <step_index> <layer_from> <layer_to>"""
import gzip, json, re, sys
eng, path, si, l0, l1 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
d = json.load(gzip.open(path)); ev = d.get("traceEvents", d)
X = [e for e in ev if e.get("ph") == "X"]
if eng == "sglang":
    st = [e for e in X if str(e.get("name","")).startswith("step[") and e.get("cat") == "gpu_user_annotation" and e["dur"] < 1.5e6]
else:
    st = [e for e in X if e.get("cat") == "gpu_user_annotation" and re.match(r"execute_context_\d+\((\d+)\)_generation_0\(0\)", str(e.get("name",""))) and e["dur"] > 1e5]
st.sort(key=lambda e: e["ts"]); s = st[si]
print("# step", s["name"][:80], "dur ms", s["dur"]/1e3)
K = sorted([e for e in X if e.get("cat") == "kernel" and s["ts"] <= e["ts"] < s["ts"]+s["dur"]], key=lambda e: e["ts"])
moe = [i for i, k in enumerate(K) if re.search(r"moe1|gemm1_a4w4|mxmoe_g1", k["name"])]
for li in range(l0, min(l1, len(moe))):
    i = moe[li]; prev = moe[li-1] if li > 0 else 0
    lo = max(prev+1, i-14); hi = min(len(K), i+6)
    print(f"--- moe call {li}")
    for k in K[lo:hi]:
        print(f"   {k['dur']:9.1f}  {k['name'][:110]}")
