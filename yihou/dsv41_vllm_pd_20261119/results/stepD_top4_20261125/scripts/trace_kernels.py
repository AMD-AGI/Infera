"""Per-kernel totals from a torch-profiler chrome trace (gz): GPU kernel events only; also busy time (union) and step count (step D)."""
import gzip, json, sys, collections, re
p = sys.argv[1]
ev = json.load(gzip.open(p))["traceEvents"]
k = [e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
agg = collections.defaultdict(lambda: [0.0, 0])
for e in k:
    a = agg[e["name"]]; a[0] += e["dur"]; a[1] += 1
iv = sorted((e["ts"], e["ts"] + e["dur"]) for e in k)
busy = 0; cs, ce = None, None
for s, t in iv:
    if ce is None or s > ce:
        if ce is not None: busy += ce - cs
        cs, ce = s, t
    else: ce = max(ce, t)
if ce is not None: busy += ce - cs
span = (iv[-1][1] - iv[0][0]) if iv else 0
streams = collections.Counter(e.get("args", {}).get("stream") for e in k)
steps = [e for e in ev if e.get("ph") == "X" and re.search(r"execute_model|ProfilerStep|_step|model_runner", e.get("name", ""), re.I) and e.get("cat") in ("user_annotation", "cpu_op", "python_function")]
tot = sum(v[0] for v in agg.values())
print(f"# {p}\n# kernels={len(k)} sum_us={tot:.0f} busy_us={busy:.0f} span_us={span:.0f} streams={dict(streams)}")
print("# step-like annotations:", collections.Counter(e['name'][:50] for e in steps).most_common(5))
n = int(sys.argv[2]) if len(sys.argv) > 2 else 25
for name, (us, c) in sorted(agg.items(), key=lambda x: -x[1][0])[:n]:
    print(f"{us/1000:9.2f} ms {100*us/tot:5.1f}% sum {100*us/busy:5.1f}% busy  n={c:5d}  {name[:110]}")
