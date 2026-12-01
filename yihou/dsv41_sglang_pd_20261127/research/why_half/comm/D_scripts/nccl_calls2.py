# Per-step NCCL call stats with de-duplicated step windows (keep longest event per start ts); median of >1 ms calls.
import gzip, json, sys, statistics
path, prefix = sys.argv[1], sys.argv[2]
ev = json.load(gzip.open(path))["traceEvents"]
st = {}
for e in ev:
    if e.get("ph") == "X" and str(e.get("name", "")).startswith(prefix) and e.get("cat") in ("user_annotation", "cpu_op", "python_function", None, "gpu_user_annotation"):
        key = round(e["ts"] / 1000)
        if e.get("cat") == "gpu_user_annotation":
            st[("g", key)] = e
k = sorted([e for e in ev if e.get("ph") == "X" and "ncclDevKernel" in str(e.get("name", ""))], key=lambda e: e["ts"])
steps = sorted(st.values(), key=lambda e: e["ts"])
print("gpu steps", len(steps))
for i, s in enumerate(steps):
    t0, t1 = s["ts"], s["ts"] + s["dur"]
    d = [e["dur"] / 1000 for e in k if t0 <= e["ts"] < t1]
    big = sorted(x for x in d if x > 1.0)
    if not big: continue
    med = statistics.median(big)
    print(f"#{i} wall {s['dur']/1000:.1f} calls {len(d)} sum {sum(d):.1f} | big {len(big)} median {med:.2f} p10 {big[len(big)//10]:.2f} min {big[0]:.2f}; sum(min(x,median)) {sum(min(x,med) for x in big):.1f}; excess-over-median {sum(max(0,x-med) for x in big):.1f}")
