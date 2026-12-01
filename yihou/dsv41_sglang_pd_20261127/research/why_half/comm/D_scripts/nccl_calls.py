# Per-call duration histogram of ncclDevKernel in one torch-profiler trace (steps matched by name prefix).
import gzip, json, sys, collections
path, prefix = sys.argv[1], sys.argv[2]
ev = json.load(gzip.open(path))["traceEvents"]
steps = sorted([e for e in ev if e.get("ph") == "X" and str(e.get("name", "")).startswith(prefix)], key=lambda e: e["ts"])
k = sorted([e for e in ev if e.get("ph") == "X" and "nccl" in str(e.get("name", "")).lower() and e.get("cat") in ("kernel", "gpu_op")], key=lambda e: e["ts"])
print("steps", len(steps), "nccl kernels", len(k))
for s in steps[1:4]:
    t0, t1 = s["ts"], s["ts"] + s["dur"]
    d = [e["dur"] / 1000 for e in k if t0 <= e["ts"] < t1]
    big = [x for x in d if x > 1.0]
    print(f"step wall {s['dur']/1000:.1f} ms: calls {len(d)} sum {sum(d):.1f}; >1ms: {len(big)} sum {sum(big):.1f} mean {sum(big)/max(1,len(big)):.2f} min {min(big, default=0):.2f} max {max(big, default=0):.2f}; <=1ms sum {sum(d)-sum(big):.1f}")
    print("   first 12 durations:", " ".join(f"{x:.2f}" for x in d[:12]))
