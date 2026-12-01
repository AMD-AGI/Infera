#!/usr/bin/env python3
"""All kernels of one step in launch order between t0_ms and t1_ms (offsets from the step start).
Usage: layer_seq.py <sglang|vllm> <trace.json.gz> <step_idx> <t0_ms> <t1_ms>"""
import gzip, json, re, sys
eng, path, si, a, b = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
d = json.load(gzip.open(path)); ev = d.get("traceEvents", d)
X = [e for e in ev if e.get("ph") == "X"]
if eng == "sglang":
    st = [e for e in X if str(e.get("name","")).startswith("step[") and e.get("cat") == "gpu_user_annotation" and e["dur"] < 1.5e6]
else:
    st = [e for e in X if e.get("cat") == "gpu_user_annotation" and re.match(r"execute_context_\d+\((\d+)\)_generation_0\(0\)", str(e.get("name",""))) and int(re.match(r"execute_context_\d+\((\d+)\)", e["name"]).group(1)) >= 16000 and e["dur"] > 1e5]
st.sort(key=lambda e: e["ts"]); s = st[si]
for k in sorted([e for e in X if e.get("cat") in ("kernel","gpu_memcpy","gpu_memset") and s["ts"] + a*1e3 <= e["ts"] < s["ts"] + b*1e3], key=lambda e: e["ts"]):
    print(f"{(k['ts']-s['ts'])/1e3:9.2f} {k['dur']:8.1f}us  {k['name'][:110]}")
