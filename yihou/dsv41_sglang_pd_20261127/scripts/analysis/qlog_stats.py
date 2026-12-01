#!/usr/bin/env python3
"""Per time window, per queue: min / p50 / mean / p99 / max of the queue LENGTH, from SGLang 'Prefill batch' / 'Decode batch' log lines
(fields '#xxx-req: N'). One sample = one batch log line of one DP rank (lines are printed per scheduler step, so busy ranks print more).
Usage: qlog_stats.py <server.log> [--bin 300] [--t0 'YYYY-MM-DD HH:MM:SS'] [--prof profile_export.jsonl]"""
import sys, re, json, collections, datetime as dt
a = sys.argv; f = a[1]; BIN = int(a[a.index("--bin") + 1]) if "--bin" in a else 300
LINE = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) (DP\d+)[^\]]*\] (Prefill|Decode) batch, (.*)$")
FIELD = re.compile(r"#([a-z\-]+): (\d+)")
S = collections.defaultdict(list)  # (kind, field) -> [(t, v)]
for line in open(f, errors="replace"):
    m = LINE.match(line)
    if not m: continue
    t = dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=dt.timezone.utc).timestamp()
    for k, v in FIELD.findall(m.group(4)):
        if k.endswith("-req"): S[(m.group(3), k)].append((t, int(v)))
ph = {}
if "--prof" in a:
    for l in open(a[a.index("--prof") + 1]):
        md = json.loads(l)["metadata"]; s, e = md.get("request_start_ns"), md.get("request_end_ns")
        if s and e:
            k = md.get("benchmark_phase"); lo, hi = ph.get(k, (1e30, 0)); ph[k] = (min(lo, s / 1e9), max(hi, e / 1e9))
t0 = dt.datetime.strptime(a[a.index("--t0") + 1], "%Y-%m-%d %H:%M:%S").replace(tzinfo=dt.timezone.utc).timestamp() if "--t0" in a \
    else min(t for v in S.values() for t, _ in v)
def pct(xs, q): return xs[min(len(xs) - 1, int(q * len(xs)))]
for key in sorted(S):
    v = S[key]
    if max(x for _, x in v) == 0: print(f"\n### {key[0]} #{key[1]}: 0 in every line ({len(v)} lines)"); continue
    print(f"\n### {key[0]} #{key[1]}  (per-DP-rank length, one sample per batch log line)")
    print("| window (min) | UTC | phase | samples | min | p50 | mean | p99 | max |"); print("|---|---|---|---|---|---|---|---|---|")
    w = collections.defaultdict(list)
    for t, x in v: w[int((t - t0) // BIN)].append(x)
    for b in sorted(w):
        xs = sorted(w[b]); mid = t0 + b * BIN + BIN / 2; pn = next((k for k, (lo, hi) in ph.items() if lo <= mid <= hi), "-")
        utc = dt.datetime.fromtimestamp(t0 + b * BIN, dt.timezone.utc).strftime("%H:%M")
        print(f"| {b*BIN//60}-{(b+1)*BIN//60} | {utc} | {pn} | {len(xs)} | {xs[0]} | {pct(xs,.5)} | {sum(xs)/len(xs):.1f} | {pct(xs,.99)} | {xs[-1]} |")
