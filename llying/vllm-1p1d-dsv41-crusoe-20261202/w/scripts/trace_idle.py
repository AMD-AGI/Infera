"""GPU idle from a torch profiler trace: union of all GPU kernel / memcpy intervals vs the window, plus the gap histogram.
usage: python3 trace_idle.py TRACE.json[.gz]"""
import gzip, json, sys
p = sys.argv[1]
d = json.load(gzip.open(p) if p.endswith(".gz") else open(p))
iv = sorted((e["ts"], e["ts"] + e["dur"]) for e in d["traceEvents"]
            if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and e.get("dur", 0) > 0)
t0, t1 = iv[0][0], max(b for _, b in iv)
busy = 0; gaps = []; cs, ce = iv[0]
for a, b in iv[1:]:
    if a > ce:
        busy += ce - cs; gaps.append(a - ce); cs, ce = a, b
    else:
        ce = max(ce, b)
busy += ce - cs
win = t1 - t0
print(f"window {win/1e3:.1f} ms, union busy {busy/1e3:.1f} ms ({100*busy/win:.1f}%), idle {100-100*busy/win:.1f}%")
for lo, hi in ((0, 20), (20, 100), (100, 1000), (1000, 5000), (5000, 1e12)):
    g = [x for x in gaps if lo <= x < hi]
    print(f"  gaps {lo}-{hi if hi < 1e12 else 'inf'} us: n={len(g)} total {sum(g)/1e3:.1f} ms")
