#!/usr/bin/env python3
"""Per-step sequence of attention-related kernels (name prefix, dur us) in step windows.
Usage: attn_seq.py <sglang|vllm> <trace.json.gz> [nsteps]"""
import gzip, json, re, sys
eng, path = sys.argv[1], sys.argv[2]; nmax = int(sys.argv[3]) if len(sys.argv) > 3 else 2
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
st.sort(key=lambda e: e["ts"])
pat = re.compile(r"mla|sparse|opus_mla|dequantize_k|inverse_rope|swa|rope_plain|flash_c|compress|k_norm_rope", re.I)
kern = sorted([e for e in X if e.get("cat") == "kernel" and pat.search(str(e.get("name","")))], key=lambda e: e["ts"])
for s in st[1:1+nmax]:
    t0, t1 = s["ts"], s["ts"] + s["dur"]
    print(f"## step {s['name'][:80]} dur={s['dur']/1e3:.1f} ms")
    for k in kern:
        if t0 <= k["ts"] < t1:
            print(f"  {(k['ts']-t0)/1e3:8.2f} ms  {k['dur']:8.1f} us  {k['name'][:110]}")
