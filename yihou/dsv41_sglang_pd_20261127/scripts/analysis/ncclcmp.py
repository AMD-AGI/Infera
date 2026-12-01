#!/usr/bin/env python3
"""Per P trace: NCCL/RCCL kernel names inside step[...] spans: calls per step and ms per step by name. Usage: ncclcmp.py <trace.json.gz>..."""
import gzip, json, re, sys, collections
for path in sys.argv[1:]:
    ev = json.load(gzip.open(path)); ev = ev.get("traceEvents", ev)
    steps = sorted([e for e in ev if e.get("ph") == "X" and str(e.get("name", "")).startswith("step[") and e.get("cat") == "gpu_user_annotation"], key=lambda e: e["ts"])
    kern = [e for e in ev if e.get("ph") == "X" and e.get("cat") == "kernel" and re.search(r"nccl|rccl", e["name"], re.I)]
    cnt = collections.Counter(); dur = collections.Counter(); n = 0
    for s in steps:
        t0, t1 = s["ts"], s["ts"] + s["dur"]; ks = [k for k in kern if t0 <= k["ts"] < t1]
        if not ks: continue
        n += 1
        for k in ks: nm = k["name"][:70]; cnt[nm] += 1; dur[nm] += k["dur"]
    print(f"== {path.split('/')[-1][:45]} steps={n}")
    for nm, c in cnt.most_common(8): print(f"   {c/n:6.1f} calls/step {dur[nm]/n/1e3:7.1f} ms/step  {nm}")
