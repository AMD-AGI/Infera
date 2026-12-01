# Like nccl_floor.py but restricted: step name must contain argv[3] (e.g. 16384), and steps index range argv[4]:argv[5].
# Floor = per-call 3.0 ms reference passed in argv[6] (e.g. vLLM clean median) -> excess = sum(max(0, x - ref)).
import gzip, json, sys, statistics
path, prefix, must, i0, i1, ref = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6])
ev = json.load(gzip.open(path))["traceEvents"]
steps = sorted([e for e in ev if e.get("ph") == "X" and e.get("cat") == "gpu_user_annotation" and str(e.get("name", "")).startswith(prefix) and must in e["name"]], key=lambda e: e["ts"])[i0:i1]
k = sorted([e for e in ev if e.get("ph") == "X" and "ncclDevKernel" in str(e.get("name", ""))], key=lambda e: e["ts"])
rows = []
for s in steps:
    t0, t1 = s["ts"], s["ts"] + s["dur"]
    d = [e["dur"] / 1000 for e in k if t0 <= e["ts"] < t1]
    big = sorted(x for x in d if x > 1.0)
    if big: rows.append((s["dur"] / 1000, sum(d), big))
allbig = sorted(x for r in rows for x in r[2])
print(f"{path.split('/')[-1][:45]} steps {len(rows)} bigcalls/step {[len(r[2]) for r in rows]} big p10 {allbig[len(allbig)//10]:.2f} median {statistics.median(allbig):.2f}")
print(f"  mean wall {statistics.mean(r[0] for r in rows):.1f} | nccl {statistics.mean(r[1] for r in rows):.1f} | sum(min(x,{ref})) {statistics.mean(sum(min(x,ref) for x in r[2]) for r in rows):.1f} | excess over {ref} {statistics.mean(sum(max(0,x-ref) for x in r[2]) for r in rows):.1f} | big-call median per step {[round(statistics.median(r[2]),2) for r in rows]}")
