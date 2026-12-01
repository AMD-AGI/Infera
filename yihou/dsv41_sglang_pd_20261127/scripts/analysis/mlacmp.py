#!/usr/bin/env python3
"""Per P trace: per step[...] span, ms/step of kernels matching sparse-MLA/attention names, top names. Usage: mlacmp.py <trace>..."""
import gzip, json, re, sys, collections
PAT = r"opus|sparse|mla|pa_decode|attn|attention"
for path in sys.argv[1:]:
    ev = json.load(gzip.open(path)); ev = ev.get("traceEvents", ev)
    steps = sorted([e for e in ev if e.get("ph") == "X" and str(e.get("name", "")).startswith("step[") and e.get("cat") == "gpu_user_annotation"], key=lambda e: e["ts"])
    kern = [e for e in ev if e.get("ph") == "X" and e.get("cat") == "kernel"]
    dur = collections.Counter(); n = 0; tot = 0
    for s in steps:
        t0, t1 = s["ts"], s["ts"] + s["dur"]; ks = [k for k in kern if t0 <= k["ts"] < t1]
        if not ks: continue
        n += 1; tot += s["dur"]
        for k in ks:
            if re.search(PAT, k["name"], re.I): dur[k["name"][:95]] += k["dur"]
    print(f"== {path.split('/')[-1][:45]} steps={n} step_ms={tot/n/1e3:.1f} attn_total_ms/step={sum(dur.values())/n/1e3:.1f}")
    for nm, t in dur.most_common(5): print(f"   {t/n/1e3:7.2f} ms/step  {nm}")
