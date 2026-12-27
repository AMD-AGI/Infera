#!/usr/bin/env python3
"""Per-time-window bucket distribution of SGLang request-stage latency histograms during an e2e AgentX run.
Input: a scrape file with lines '<epoch> <port> <prometheus line>' (gauges.txt or stages.txt), cumulative histograms
(per_stage_req_latency_seconds{stage=...}, queue_time_seconds, kv_transfer_*_ms). For each (port, metric, stage) and each window: delta of
the cumulative bucket counts between the last scrape before the window and the last scrape in it, summed over DP ranks, re-binned into
fixed ranges; prints counts and row shares. Optional client phase windows from profile_export.jsonl.
Usage: stagebuckets.py <scrape file> [--prof profile_export.jsonl] [--bin 300] [--ports 6100,6200]"""
import sys, json, collections, re, bisect
a = sys.argv; f = a[1]
BIN = int(a[a.index("--bin") + 1]) if "--bin" in a else 300
PORTS = set(a[a.index("--ports") + 1].split(",")) if "--ports" in a else None
LAB = re.compile(r'(\w+)="([^"]*)"')
# cum[(port, metric, stage)][t][le] = sum over ranks
cum = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(float)))
for line in open(f, errors="replace"):
    p = line.split(" ", 2)
    if len(p) < 3 or (PORTS and p[1] not in PORTS) or "_bucket{" not in p[2]: continue
    name, rest = p[2].split("{", 1); labels = dict(LAB.findall(rest.rsplit("}", 1)[0])); val = float(rest.rsplit("}", 1)[1])
    metric = name.replace("sglang:", "").replace("_bucket", "")
    unit = 1e-3 if metric.endswith("_ms") else 1.0
    le = float("inf") if labels["le"] in ("+Inf", "inf") else float(labels["le"]) * unit
    cum[(p[1], metric, labels.get("stage", "-"))][int(p[0])][le] += val
EDGES = [0.01, 0.1, 0.5, 1, 2, 5, 10, 30, 60, 120, 300, float("inf")]
NAMES = ["<10ms", "10-100ms", "0.1-0.5s", "0.5-1s", "1-2s", "2-5s", "5-10s", "10-30s", "30-60s", "60-120s", "120-300s", ">300s"]
def rebin(c):  # cumulative {le: n} -> counts per EDGES range (upper bounds rounded to the nearest bucket <= edge)
    les = sorted(c); out = []; prev = 0.0
    for e in EDGES:
        i = bisect.bisect_right(les, e) - 1; v = c[les[i]] if i >= 0 else 0.0
        out.append(max(0.0, v - prev)); prev = max(prev, v)
    return out
ph = {}
if "--prof" in a:
    for l in open(a[a.index("--prof") + 1]):
        md = json.loads(l)["metadata"]; s, e = md.get("request_start_ns"), md.get("request_end_ns")
        if not s or not e: continue
        k = md.get("benchmark_phase"); lo, hi = ph.get(k, (1e30, 0)); ph[k] = (min(lo, s / 1e9), max(hi, e / 1e9))
for key in sorted(cum):
    ts = sorted(cum[key]); t0 = ts[0]
    print(f"\n### port {key[0]}  {key[1]}  stage={key[2]}  (requests completing the stage per window; bucket bounds approximate)")
    print("| window (min) | phase | n | " + " | ".join(NAMES) + " |"); print("|" + "---|" * (3 + len(NAMES)))
    last = {le: 0.0 for le in cum[key][ts[0]]}; lastc = cum[key][ts[0]]
    w0 = t0
    while w0 <= ts[-1]:
        inw = [t for t in ts if w0 <= t < w0 + BIN]
        if inw:
            c1 = cum[key][inw[-1]]; d = {le: c1.get(le, 0) - lastc.get(le, 0) for le in c1}
            r = rebin(d); n = sum(r)
            mid = w0 + BIN / 2; pn = next((k for k, (lo, hi) in ph.items() if lo <= mid <= hi), "-")
            if n > 0:
                print(f"| {(w0-t0)//60:.0f}-{(w0-t0+BIN)//60:.0f} | {pn} | {n:.0f} | " + " | ".join(f"{x/n:.0%}" if x else "" for x in r) + " |")
            lastc = c1
        w0 += BIN
