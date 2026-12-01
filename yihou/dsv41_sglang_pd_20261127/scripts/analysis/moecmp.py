#!/usr/bin/env python3
"""Per P trace (one DP rank): per step[...] span, step duration, and time of the top kernels whose name matches moe.
Usage: moecmp.py <trace.json.gz>... Prints per-trace: steps, mean step ms, MoE kernel ms per step (by name), comm ms per step."""
import gzip, json, re, sys, collections
for path in sys.argv[1:]:
    d = json.load(gzip.open(path)); ev = d.get("traceEvents", d)
    steps = [e for e in ev if e.get("ph") == "X" and str(e.get("name", "")).startswith("step[") and e.get("cat") == "gpu_user_annotation"]
    if not steps: steps = [e for e in ev if e.get("ph") == "X" and str(e.get("name", "")).startswith("step[")]
    kern = sorted([e for e in ev if e.get("ph") == "X" and e.get("cat") == "kernel"], key=lambda e: e["ts"])
    steps.sort(key=lambda e: e["ts"])
    moe = collections.Counter(); comm = 0.0; tot = 0.0; n = 0; names = []
    for s in steps:
        t0, t1 = s["ts"], s["ts"] + s["dur"]
        ks = [k for k in kern if t0 <= k["ts"] < t1]
        if not ks: continue
        n += 1; tot += s["dur"]; names.append(s["name"][:60])
        for k in ks:
            nm = k["name"]
            if re.search(r"moe", nm, re.I): moe[nm[:90]] += k["dur"]
            elif re.search(r"nccl|rccl", nm, re.I): comm += k["dur"]
    print(f"== {path.split('/')[-1]}  steps={n} mean_step_ms={tot/max(n,1)/1e3:.1f} comm_ms/step={comm/max(n,1)/1e3:.1f} moe_total_ms/step={sum(moe.values())/max(n,1)/1e3:.1f}")
    print("   step names:", names[:3])
    for nm, t in moe.most_common(6): print(f"   {t/max(n,1)/1e3:8.2f} ms/step  {nm}")
