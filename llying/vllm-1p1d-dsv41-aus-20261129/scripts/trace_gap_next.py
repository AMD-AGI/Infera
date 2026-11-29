"""Which GPU kernel starts right after each GPU idle gap >= MIN_MS. usage: trace_gap_next.py TRACE [MIN_MS=5]"""
import collections, gzip, json, sys
ev = json.load(gzip.open(sys.argv[1]))["traceEvents"]; mn = float(sys.argv[2]) if len(sys.argv) > 2 else 5
k = sorted((e["ts"], e["ts"] + e["dur"], e["name"]) for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and e.get("dur", 0) > 0)
ce = k[0][1]; prev = k[0][2]; c = collections.Counter()
for a, b, n in k[1:]:
    if a - ce >= mn * 1e3:
        print(f"gap {(a - ce) / 1e3:7.1f} ms  before: {prev[:70]}  after: {n[:90]}"); c[n[:90]] += 1
    if b > ce: ce = b; prev = n
print(c.most_common(5))
