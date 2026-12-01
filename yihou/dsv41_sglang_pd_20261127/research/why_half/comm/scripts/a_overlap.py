#!/usr/bin/env python3
"""Lens A: how much non-nccl GPU kernel time overlaps the nccl kernels, per rank, steady steps 2-6. Usage: a_overlap.py <trace_dir>"""
import gzip, json, glob, sys, collections
d = sys.argv[1]
for r in range(4):
    ev = json.load(gzip.open(glob.glob(f"{d}/*TP-{r}-*.trace.json.gz")[0]))["traceEvents"]
    steps = sorted([e for e in ev if e.get("cat") == "gpu_user_annotation" and e["name"].startswith("step[")], key=lambda e: e["ts"])
    ks = [e for e in ev if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    streams = collections.Counter(e["args"].get("stream") for e in ks)
    ov = 0; nccl = 0; names = collections.Counter()
    for s in steps[2:7]:
        t0, t1 = s["ts"], s["ts"] + s["dur"]
        kk = [k for k in ks if t0 <= k["ts"] < t1]
        nc = [(k["ts"], k["ts"] + k["dur"]) for k in kk if "nccl" in k["name"]]
        nccl += sum(b - a for a, b in nc)
        for k in kk:
            if "nccl" in k["name"]: continue
            a, b = k["ts"], k["ts"] + k["dur"]
            o = sum(max(0, min(b, y) - max(a, x)) for x, y in nc)
            if o > 0: ov += o; names[k["name"][:60]] += o
    print(f"rank {r}: streams {dict(streams)}  nccl {nccl/5e3:.1f} ms/step, overlapped non-nccl kernel time {ov/5e3:.2f} ms/step", names.most_common(3))
