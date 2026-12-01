#!/usr/bin/env python3
"""mHC/engram/seam-quant kernel calls inside full 16k steps of a torch trace, grouped by (name, grid).
Usage: mhc_calls.py <sglang|vllm> <trace.json.gz> [seq]   (seq: also print the per-step call sequence of step 2)"""
import gzip, json, re, sys, collections
eng, path = sys.argv[1], sys.argv[2]
d = json.load(gzip.open(path)); ev = d.get("traceEvents", d)
X = [e for e in ev if e.get("ph") == "X"]
if eng == "sglang":
    st = [e for e in X if str(e.get("name", "")).startswith("step[") and e.get("cat") == "gpu_user_annotation" and e["dur"] < 1.5e6]
else:
    st = []
    for e in X:
        if e.get("cat") != "gpu_user_annotation": continue
        m = re.match(r"execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)", str(e.get("name", "")))
        if m and int(m.group(2)) >= 16000 and int(m.group(4)) == 0 and e["dur"] > 1e5: st.append(e)
st.sort(key=lambda e: e["ts"])
PAT = re.compile(r"mhc|hc_|sinkhorn|engram|_mxfp8_quant_kernel|rmsnorm|add_rmsnorm")
kern = sorted([e for e in X if e.get("cat") == "kernel" and PAT.search(e["name"])], key=lambda e: e["ts"])
agg = collections.defaultdict(list)
seq = []
for i, s in enumerate(st):
    t0, t1 = s["ts"], s["ts"] + s["dur"]
    for k in kern:
        if t0 <= k["ts"] < t1:
            g = tuple(k.get("args", {}).get("grid", []))
            nm = k["name"]
            nm = re.sub(r"^_ZN5aiter12_GLOBAL__N_115mega_mhc_kernelILi5120ELi(\d+)E(\w+?)Ev.*", r"mega_mhc<5120,var=\1,\2>", nm)
            nm = re.sub(r"^_ZN5aiter15mhc_post_kernel.*", "aiter::mhc_post_kernel", nm)
            agg[(nm[:90], g)].append(k["dur"])
            if i == 1: seq.append((nm[:70], g, k["dur"]))
n = len(st)
print(f"# {path}  steps={n}")
tot = 0
for (nm, g), v in sorted(agg.items(), key=lambda x: -sum(x[1])):
    v.sort(); tot += sum(v)
    print(f"{sum(v)/n/1e3:7.2f} ms/step {len(v)/n:6.1f} calls  p50 {v[len(v)//2]:7.1f} us  min {v[0]:7.1f} max {v[-1]:7.1f}  grid={g}  {nm}")
print(f"# total {tot/n/1e3:.2f} ms/step")
if len(sys.argv) > 3:
    for nm, g, du in seq: print(f"  {du:8.1f}  {g}  {nm}")
