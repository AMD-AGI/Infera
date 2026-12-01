#!/usr/bin/env python3
"""List kernels between the previous big NCCL call and each big NCCL call (first full step), to find what
runs right before the MoE gather (shared expert etc.). Usage: pre_ag.py <sglang|vllm> <trace.json.gz> [nlast]"""
import gzip, json, re, sys
eng, path = sys.argv[1], sys.argv[2]
nlast = int(sys.argv[3]) if len(sys.argv) > 3 else 10
d = json.load(gzip.open(path)); ev = d.get("traceEvents", d)
X = [e for e in ev if e.get("ph") == "X"]
if eng == "sglang":
    st = [e for e in X if str(e.get("name","")).startswith("step[") and e.get("cat") == "gpu_user_annotation" and e["dur"] < 1.5e6]
else:
    st = []
    for e in X:
        if e.get("cat") != "gpu_user_annotation": continue
        m = re.match(r"execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)", str(e.get("name","")))
        if m and int(m.group(2)) >= 16000 and int(m.group(4)) == 0 and e["dur"] > 1e5: st.append(e)
st.sort(key=lambda e: e["ts"]); s = st[len(st)//2]
t0, t1 = s["ts"], s["ts"] + s["dur"]
kern = sorted([e for e in X if e.get("cat") == "kernel" and t0 <= e["ts"] < t1], key=lambda e: e["ts"])
big = [i for i, k in enumerate(kern) if "nccl" in k["name"] and k["dur"] > 1000]
print(f"# {path.split('/')[-1]} step {s['name'][:50]} big nccl={len(big)} streams={sorted(set(k.get('args',{}).get('stream') for k in kern))}")
prev = -1
for j, i in enumerate(big[:6]):
    seg = kern[prev+1:i]
    print(f"-- big#{j} nccl dur {kern[i]['dur']/1e3:.2f} ms; {len(seg)} kernels since previous big; last {nlast}:")
    for k in seg[-nlast:]:
        print(f"   {k['dur']/1e3:7.3f} ms s{k.get('args',{}).get('stream')}  {k['name'][:110]}")
    prev = i
