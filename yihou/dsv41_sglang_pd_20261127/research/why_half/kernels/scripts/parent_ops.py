#!/usr/bin/env python3
"""For kernels matching a regex, find the CPU ops enclosing their launch (via correlation id).
Usage: parent_ops.py <trace.json.gz> <kernel_regex> [max_kernels_names]"""
import gzip, json, re, sys, collections, bisect
d = json.load(gzip.open(sys.argv[1])); ev = d.get("traceEvents", d)
rx = re.compile(sys.argv[2])
X = [e for e in ev if e.get("ph") == "X"]
rt = {}
for e in X:
    if e.get("cat") == "cuda_runtime":
        c = e.get("args", {}).get("correlation")
        if c is not None: rt[c] = e
ops = collections.defaultdict(list)
for e in X:
    if e.get("cat") in ("cpu_op", "user_annotation", "python_function"):
        ops[(e["pid"], e["tid"])].append(e)
for k in ops: ops[k].sort(key=lambda e: e["ts"])
tsk = {k: [o["ts"] for o in v] for k, v in ops.items()}
res = collections.defaultdict(collections.Counter)
for e in X:
    if e.get("cat") != "kernel" or not rx.search(e["name"]): continue
    c = e.get("args", {}).get("correlation"); r = rt.get(c)
    if r is None: res[e["name"][:90]]["<no runtime>"] += 1; continue
    lst = ops.get((r["pid"], r["tid"]), []); tss = tsk[(r["pid"], r["tid"])]
    i = bisect.bisect_right(tss, r["ts"])
    enc = [o["name"][:70] for o in lst[max(0, i-400):i] if o["ts"] + o["dur"] >= r["ts"]]
    res[e["name"][:90]][" > ".join(enc[-4:])] += 1
for k, v in res.items():
    print("==", k)
    for s, n in v.most_common(6): print(f"   {n:5d}  {s}")
