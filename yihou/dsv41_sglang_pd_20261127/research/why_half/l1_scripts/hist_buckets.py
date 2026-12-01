# Aggregate cumulative bucket counts of one histogram over P engines from aiperf server_metrics_export.csv. Read-only.
import csv, sys, collections
want = sys.argv[2]; eng_type = sys.argv[3]
hdr = None; agg = collections.defaultdict(float); tot = 0; s = 0.0
for r in csv.reader(open(sys.argv[1])):
    if not r or r[0].startswith("#"): continue
    if r[0] == "Endpoint": hdr = r; continue
    d = dict(zip(hdr, r))
    if d.get("Metric") != want or (eng_type != "any" and d.get("engine_type") != eng_type and not d.get("Endpoint","").endswith(eng_type)) or "buckets" not in d: continue
    tot += int(float(d["count"] or 0)); s += float(d["sum"] or 0)
    for kv in d["buckets"].split(";"):
        if "=" in kv:
            k, v = kv.split("="); agg[float(k) if k != "+Inf" else float("inf")] += float(v)
print(f"{want} {eng_type}: count={tot} mean={s/max(tot,1):.1f}")
prev = 0
for k in sorted(agg):
    c = agg[k]; print(f"  le {k:>12.0f}: cum={c:.0f} ({c/max(tot,1):.3f}) bin={c-prev:.0f}"); prev = c
