"""Per-phase stats from gauges.txt (5 s scrapes) and server.log batch lines.
Usage: gphase.py <rundir> <warm_start> <prof_start> <prof_end>   (epoch seconds)"""
import re, sys, statistics as st, collections, datetime, json
rd, ws, ps, pe = sys.argv[1], *map(float, sys.argv[2:5])
def phase(t):
    if t < ws: return None
    if t < ps: return "warmup"
    if t < pe: return "profiling"
    return "drain"
def q(v, p):
    v = sorted(v); return v[min(len(v) - 1, int(p * (len(v) - 1) + 0.5))] if v else float("nan")
GAUGES = {"token_usage", "num_used_tokens", "num_running_reqs", "num_queue_reqs", "num_prefill_bootstrap_queue_reqs",
          "num_prefill_inflight_queue_reqs", "num_decode_prealloc_queue_reqs", "num_decode_transfer_queue_reqs",
          "num_decode_deferred_kv_release_reqs", "cache_hit_rate", "num_retracted_reqs"}
HSUM = {"kv_transfer_latency_ms", "kv_transfer_total_mb", "kv_transfer_speed_gb_s", "kv_transfer_bootstrap_ms", "kv_transfer_alloc_ms", "queue_time_seconds"}
lab_re = re.compile(r'dp_rank="(\d+)"')
# per (port, metric): ts -> {dp: val}
G = collections.defaultdict(lambda: collections.defaultdict(dict))
H = collections.defaultdict(lambda: collections.defaultdict(dict))  # (port, metric, sum|count): ts -> {dp: val}
last_ts = 0
with open(rd + "/gauges.txt") as f:
    for line in f:
        parts = line.split(" ")
        if len(parts) < 4: continue
        t = float(parts[0]); port = parts[1]; mm = parts[2]
        name = mm.split("{", 1)[0].replace("sglang:", "")
        m = lab_re.search(mm); dp = m.group(1) if m else "-"
        try: val = float(parts[-1])
        except ValueError: continue
        last_ts = max(last_ts, t)
        if name in GAUGES:
            G[(port, name)][t][dp] = val
        else:
            for h in HSUM:
                if name == h + "_sum" or name == h + "_count":
                    H[(port, h, name[len(h) + 1:])][t][dp] = val
out = {"last_scrape": last_ts, "gauges": {}, "hist": {}}
for (port, name), ser in G.items():
    agg = "mean" if name in ("token_usage", "cache_hit_rate") else "sum"
    byph = collections.defaultdict(list)
    for t, d in ser.items():
        ph = phase(t)
        if ph is None: continue
        vals = list(d.values())
        byph[ph].append(st.mean(vals) if agg == "mean" else sum(vals))
    out["gauges"]["%s %s (%s over dp)" % (port, name, agg)] = {
        ph: {"n": len(v), "mean": st.mean(v), "p50": q(v, .5), "p90": q(v, .9), "max": max(v)} for ph, v in byph.items()}
# histogram deltas per phase: value at last scrape in phase minus value at last scrape before phase, summed over dp
for (port, h, kind), ser in H.items():
    ts = sorted(ser)
    def at(tlim):
        cand = [t for t in ts if t < tlim]
        return sum(ser[cand[-1]].values()) if cand else 0.0
    out["hist"].setdefault("%s %s" % (port, h), {})[kind] = {
        "warmup": at(ps) - at(ws), "profiling": at(pe) - at(ps), "drain": at(1e12) - at(pe)}
# server.log batch lines
tsre = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) DP(\d+)")
def ep(s): return datetime.datetime.strptime(s, "%Y-%m-%d %H:%M:%S").replace(tzinfo=datetime.timezone.utc).timestamp()
fields = {"p0": ["full token usage", "window_128 token usage", "#running-req", "#queue-req", "#pending-token", "#bootstrap-req", "#inflight-req", "#new-token", "#cached-token"],
          "d0": ["#running-req", "#full token", "full token usage", "#window_128 token", "window_128 token usage", "pre-allocated usage", "#prealloc-req", "#transfer-req", "#retracted-req", "#queue-req", "accept len"]}
key = {"p0": "Prefill batch", "d0": "Decode batch"}
out["log"] = {}
for side in ("p0", "d0"):
    acc = collections.defaultdict(lambda: collections.defaultdict(list))
    with open(rd + "/" + side + "/server.log", errors="replace") as f:
        for line in f:
            if key[side] not in line: continue
            m = tsre.match(line)
            if not m: continue
            ph = phase(ep(m.group(1)))
            if ph is None: continue
            for fl in fields[side]:
                mm = re.search(re.escape(fl) + r": ([0-9.]+)", line)
                if mm: acc[ph][fl].append(float(mm.group(1)))
    out["log"][side] = {ph: {fl: {"n": len(v), "mean": st.mean(v), "p50": q(v, .5), "p90": q(v, .9), "max": max(v)} for fl, v in d.items() if v} for ph, d in acc.items()}
print(json.dumps(out))
