# Split big NCCL calls of steady steps by alternating position (gather vs combine guess) and list all durations.
import gzip, json, sys, statistics
path, prefix, steps_sel = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")]
ev = json.load(gzip.open(path))["traceEvents"]
steps = sorted([e for e in ev if e.get("ph") == "X" and e.get("cat") == "gpu_user_annotation" and str(e.get("name", "")).startswith(prefix)], key=lambda e: e["ts"])
k = sorted([e for e in ev if e.get("ph") == "X" and "ncclDevKernel" in str(e.get("name", ""))], key=lambda e: e["ts"])
for i in steps_sel:
    s = steps[i]; t0, t1 = s["ts"], s["ts"] + s["dur"]
    big = [e["dur"] / 1000 for e in k if t0 <= e["ts"] < t1 and e["dur"] > 1000]
    a, b = big[0::2], big[1::2]
    print(f"#{i} even n={len(a)} med {statistics.median(a):.2f} sum {sum(a):.1f} | odd n={len(b)} med {statistics.median(b):.2f} sum {sum(b):.1f}")
    print("   ", " ".join(f"{x:.1f}" for x in big))
