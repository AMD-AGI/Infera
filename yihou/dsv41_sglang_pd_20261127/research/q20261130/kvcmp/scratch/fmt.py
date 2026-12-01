import json, sys, collections
d = json.load(open(sys.argv[1]))
def f(x):
    if x is None: return "-"
    if abs(x) >= 1e9: return "%.3fG" % (x / 1e9)
    if abs(x) >= 1e6: return "%.2fM" % (x / 1e6)
    if abs(x) >= 1e3: return "%.1fk" % (x / 1e3)
    if abs(x) >= 10: return "%.1f" % x
    return "%.3f" % x
for m, phs in d.items():
    for ph in ("warmup", "profiling"):
        if ph not in phs: continue
        v = phs[ph]; t = v["type"]
        groups = collections.defaultdict(list)
        for r in v["rows"]:
            extra = ",".join("%s=%s" % (k, x) for k, x in sorted(r["labels"].items()) if k not in ("dp_rank", "engine_type"))
            groups[(r["ep"], extra)].append(r)
        for (ep, extra), rows in sorted(groups.items()):
            S = [r["stats"] for r in rows if r["stats"]]
            if not S: continue
            if t == "gauge":
                s = "mean(avg)=%s mean(p50)=%s max(p90)=%s max(max)=%s sum(avg)=%s" % (
                    f(sum(x["avg"] for x in S) / len(S)), f(sum(x["p50"] for x in S) / len(S)), f(max(x["p90"] for x in S)), f(max(x["max"] for x in S)), f(sum(x["avg"] for x in S)))
            elif t == "counter":
                s = "sum(total)=%s per-dp=[%s]" % (f(sum(x["total"] for x in S)), " ".join(f(x["total"]) for x in S))
            else:
                c = sum(x.get("count", 0) for x in S); sm = sum(x.get("sum", 0) for x in S)
                s = "count=%s sum=%s avg=%s p50(mean)=%s p99(max)=%s" % (f(c), f(sm), f(sm / c if c else None),
                    f(sum(x.get("p50_estimate", 0) or 0 for x in S) / len(S)), f(max(x.get("p99_estimate", 0) or 0 for x in S)))
            print("%-38s %-9s %s n=%d %-28s %s" % (m.replace("sglang:", ""), ph, ep, len(S), extra.replace("cache_type=UnifiedRadixCache","URC"), s))
