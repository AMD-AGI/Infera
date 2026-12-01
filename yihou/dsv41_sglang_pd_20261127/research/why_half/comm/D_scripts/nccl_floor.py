# For each gpu step window with 40 big (>1 ms) NCCL calls: total, floor (40 x per-trace p10 of big calls), excess; mean over steps.
import gzip, json, sys, statistics
path, prefix = sys.argv[1], sys.argv[2]
ev = json.load(gzip.open(path))["traceEvents"]
steps = sorted([e for e in ev if e.get("ph") == "X" and e.get("cat") == "gpu_user_annotation" and str(e.get("name", "")).startswith(prefix)], key=lambda e: e["ts"])
k = sorted([e for e in ev if e.get("ph") == "X" and "ncclDevKernel" in str(e.get("name", ""))], key=lambda e: e["ts"])
rows = []
for s in steps:
    t0, t1 = s["ts"], s["ts"] + s["dur"]
    d = [e["dur"] / 1000 for e in k if t0 <= e["ts"] < t1]
    big = [x for x in d if x > 1.0]
    if len(big) == 40 and s["dur"] < 1.5e6:
        rows.append((s["dur"] / 1000, sum(d), big))
allbig = sorted(x for r in rows for x in r[2])
p10 = allbig[len(allbig) // 10]
print(f"{path.split('/')[-1][:45]} full steps {len(rows)} big-call p10 {p10:.2f} median {statistics.median(allbig):.2f} ms")
print(f"  mean wall {statistics.mean(r[0] for r in rows):.1f} mean nccl {statistics.mean(r[1] for r in rows):.1f} floor(40*p10) {40*p10:.1f} mean excess-over-p10 {statistics.mean(sum(max(0,x-p10) for x in r[2]) for r in rows):.1f}")
