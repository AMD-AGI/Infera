import gzip, json, sys
ev = json.load(gzip.open(sys.argv[1]))["traceEvents"]
gpu = sorted((e["ts"], e["ts"] + e["dur"]) for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel","gpu_memcpy","gpu_memset") and e.get("dur",0) > 0)
t0 = gpu[0][0]; ce = gpu[0][1]; gaps = []
for a, b in gpu[1:]:
    if a - ce >= 100e3: gaps.append((ce, a))
    ce = max(ce, b)
a, b = gaps[0]
print(f"gap {(b-a)/1e3:.1f} ms")
cpu = sorted([e for e in ev if e.get("ph") == "X" and e.get("dur",0) > 0 and e.get("cat") not in ("kernel","gpu_memcpy","gpu_memset") and e["ts"] < b and e["ts"]+e["dur"] > a], key=lambda e: e["ts"])
for e in cpu:
    if e["dur"] > 200: print(f"  +{(e['ts']-a)/1e3:8.2f} ms dur {e['dur']/1e3:8.2f} ms  {e.get('cat')}  {e['name'][:120]}  {str(e.get('args',{}))[:150]}")
