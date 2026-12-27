"""For each GPU idle gap >= MIN_MS in a torch trace, list the CPU-side events (cpu_op / user_annotation / python) that
cover it, so we can tell what the host was doing while the GPU waited. usage: trace_gaps_cpu.py TRACE [MIN_MS=5]"""
import collections, gzip, json, sys
p = sys.argv[1]; mn = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
ev = json.load(gzip.open(p) if p.endswith(".gz") else open(p))["traceEvents"]
gpu = sorted((e["ts"], e["ts"] + e["dur"]) for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and e.get("dur", 0) > 0)
cpu = [e for e in ev if e.get("ph") == "X" and e.get("cat") in ("cpu_op", "user_annotation", "python_function", "cuda_runtime") and e.get("dur", 0) > 0]
gaps = []; ce = gpu[0][1]
for a, b in gpu[1:]:
    if a - ce >= mn * 1e3: gaps.append((ce, a))
    ce = max(ce, b)
print(f"{len(gaps)} gaps >= {mn} ms, total {sum(b - a for a, b in gaps) / 1e3:.1f} ms")
agg = collections.Counter()
for a, b in gaps:
    cover = [(min(b, e["ts"] + e["dur"]) - max(a, e["ts"]), e["name"][:90], e.get("cat")) for e in cpu if e["ts"] < b and e["ts"] + e["dur"] > a]
    cover.sort(reverse=True)
    print(f"gap {(b - a) / 1e3:.1f} ms at +{(a - gpu[0][0]) / 1e3:.0f} ms: " + " | ".join(f"{n} ({c}) {o/1e3:.1f}" for o, n, c in cover[:6]))
    for o, n, c in cover: agg[n] += o
print("covering time by event (top 25):")
for n, o in agg.most_common(25): print(f"  {o/1e3:9.1f} ms  {n}")
