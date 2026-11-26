"""Per-stream busy time and per-stream top kernels; plus how much of each side-stream kernel overlaps main-stream activity (step D)."""
import gzip, json, sys, collections
ev = json.load(gzip.open(sys.argv[1]))["traceEvents"]
k = [e for e in ev if e.get("ph") == "X" and e.get("cat") == "kernel"]
by = collections.defaultdict(list)
for e in k: by[e["args"].get("stream")].append(e)
def union(iv):
    iv = sorted(iv); tot = 0; cs = ce = None
    for s, t in iv:
        if ce is None or s > ce:
            if ce is not None: tot += ce - cs
            cs, ce = s, t
        else: ce = max(ce, t)
    return tot + ((ce - cs) if ce is not None else 0)
allb = union([(e["ts"], e["ts"] + e["dur"]) for e in k])
main = max(by, key=lambda s: len(by[s]))
print(f"all-stream busy {allb/1000:.1f} ms; main stream {main}")
for s, es in sorted(by.items(), key=lambda x: -len(x[1])):
    b = union([(e["ts"], e["ts"] + e["dur"]) for e in es])
    top = collections.Counter()
    for e in es: top[e["name"][:60]] += e["dur"]
    print(f"stream {s}: n={len(es)} busy {b/1000:.1f} ms; top: " + "; ".join(f"{n} {d/1000:.0f}ms" for n, d in top.most_common(3)))
# time when only side streams are busy (main idle) = upper bound on side-stream critical-path exposure
mainiv = [(e["ts"], e["ts"] + e["dur"]) for e in by[main]]
print(f"main busy {union(mainiv)/1000:.1f} ms -> time with GPU busy but main idle: {(allb-union(mainiv))/1000:.1f} ms")
