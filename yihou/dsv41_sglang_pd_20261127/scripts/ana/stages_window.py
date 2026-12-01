#!/usr/bin/env python3
"""Summarise a stages.txt metrics scrape (lines: '<epoch> <port> <metric>{labels} <value>') over a UTC window.
Gauges: mean/p50/p90/max per (port, metric, dp_rank). Histograms (per_stage_req_latency_seconds by stage, queue_time_seconds,
kv_transfer_*): delta of cumulative buckets between the first and last scrape in the window -> count, mean, p50, p90, p99."""
import sys, re, datetime as dt, collections, math
path, t0s, t1s = sys.argv[1], sys.argv[2], sys.argv[3]
def ep(s): return dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=dt.timezone.utc).timestamp()
t0, t1 = ep(t0s), ep(t1s)
LRE = re.compile(r'(\w+)="([^"]*)"')
GAUGES = {"num_queue_reqs","num_prefill_bootstrap_queue_reqs","num_prefill_inflight_queue_reqs","num_running_reqs",
          "num_decode_prealloc_queue_reqs","num_decode_transfer_queue_reqs","num_retracted_reqs","token_usage","cache_hit_rate",
          "hicache_host_used_tokens","hicache_host_total_tokens","pending_prealloc_token_usage","prealloc_full_token_usage",
          "gen_throughput","num_decode_host_receive_queue_reqs"}
HISTS = {"per_stage_req_latency_seconds","queue_time_seconds","kv_transfer_latency_ms","kv_transfer_alloc_ms","kv_transfer_bootstrap_ms"}
g = collections.defaultdict(list)
hfirst, hlast = {}, {}
for line in open(path, errors="replace"):
    try:
        ts, port, rest = line.split(" ", 2)
        ts = float(ts)
    except ValueError:
        continue
    if ts < t0 or ts > t1: continue
    m = re.match(r'sglang:(\w+)\{([^}]*)\} (\S+)', rest)
    if not m: continue
    name, lab, val = m.group(1), dict(LRE.findall(m.group(2))), float(m.group(3))
    dp = lab.get("dp_rank", "-")
    if name in GAUGES:
        g[(port, name, dp)].append(val); continue
    for h in HISTS:
        if name == h + "_bucket":
            key = (port, h, lab.get("stage", ""), dp, float(lab["le"]) if lab["le"] != "+Inf" else math.inf)
            hfirst.setdefault(key, val); hlast[key] = val
        elif name in (h + "_sum", h + "_count"):
            key = (port, name, lab.get("stage", ""), dp)
            hfirst.setdefault(key, val); hlast[key] = val
def pct(xs, q):
    xs = sorted(xs); return xs[min(len(xs) - 1, int(q * len(xs)))]
print(f"window {t0s} .. {t1s} UTC\n== gauges (mean / p50 / p90 / max) ==")
for k in sorted(g):
    xs = g[k]; print(f"{k[0]} {k[1]:38s} dp{k[2]}  {sum(xs)/len(xs):12.3f} {pct(xs,.5):12.3f} {pct(xs,.9):12.3f} {max(xs):12.3f}  n={len(xs)}")
print("== histograms over the window (delta of cumulative counters; all DP ranks of a port summed) ==")
agg = collections.defaultdict(lambda: collections.defaultdict(float))
cnt = collections.defaultdict(float); sm = collections.defaultdict(float)
for key, v in hlast.items():
    if len(key) == 5:
        port, h, stage, dp, le = key; agg[(port, h, stage)][le] += v - hfirst[key]
    else:
        port, name, stage, dp = key
        d = v - hfirst[key]
        (cnt if name.endswith("_count") else sm)[(port, name.rsplit("_", 1)[0], stage)] += d
for k in sorted(agg):
    b = sorted(agg[k].items()); n = b[-1][1] if b else 0
    if n <= 0: continue
    def q(p):
        for le, c in b:
            if c >= p * n: return le
        return math.inf
    c = cnt.get(k, 0); s = sm.get(k, 0)
    mean = s / c if c else float("nan")
    print(f"{k[0]} {k[1]:30s} {k[2]:26s} n={int(n):6d} mean={mean:10.3f} p50<={q(.5):10.3f} p90<={q(.9):10.3f} p99<={q(.99):10.3f}")
