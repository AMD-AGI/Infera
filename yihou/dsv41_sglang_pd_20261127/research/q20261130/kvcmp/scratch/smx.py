"""Extract per-phase stats of selected sglang metrics from an aiperf server_metrics_export.json
without json-loading the whole (1 GB) file. Usage: smx.py <json> [list|dump] [metric ...]"""
import json, re, sys
path = sys.argv[1]; mode = sys.argv[2]
txt = open(path, encoding="utf-8").read()
dec = json.JSONDecoder()
def section_bounds(key):
    i = txt.find('"%s": {' % key)
    if i < 0:
        i = txt.find('"%s":{' % key)
    return i
secs = {"profiling": section_bounds("metrics"), "warmup": section_bounds("warmup_metrics")}
order = sorted(secs.items(), key=lambda kv: kv[1])
def bounds(name):
    s = secs[name]; later = [v for k, v in secs.items() if v > s]
    return s, (min(later) if later else len(txt))
def metric_obj(phase, m):
    s, e = bounds(phase)
    for cand in (m, m.replace("_total", "")):
        j = txt.find('"%s": {' % cand, s, e)
        if j >= 0:
            k = txt.find("{", j + len(cand) + 2)
            obj, _ = dec.raw_decode(txt, k)
            return cand, obj
    return None, None
if mode == "list":
    s, e = bounds("profiling")
    names = sorted(set(re.findall(r'"(sglang:[a-z0-9_]+)": \{\s*"type"', txt[s:e])))
    print("\n".join(names))
    sys.exit()
out = {}
for m in sys.argv[3:]:
    for phase in ("warmup", "profiling"):
        cand, obj = metric_obj(phase, m)
        if obj is None:
            continue
        rows = []
        for se in obj.get("series", []):
            ep = se["endpoint_url"].split(":")[-1].split("/")[0]
            lab = {k: v for k, v in se.get("labels", {}).items() if k not in ("model_name", "pp_rank", "moe_ep_rank", "tp_rank")}
            rows.append({"ep": ep, "labels": lab, "stats": se.get("stats")})
        out.setdefault(m, {})[phase] = {"type": obj.get("type"), "desc": obj.get("description"), "rows": rows}
print(json.dumps(out))
