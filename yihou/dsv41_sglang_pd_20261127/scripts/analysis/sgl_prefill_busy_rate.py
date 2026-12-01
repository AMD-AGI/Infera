#!/usr/bin/env python3
"""SGLang prefill busy rate: for 'Prefill batch' lines with a backlog (#queue-req >= 1), the logged
'input throughput' = this batch's new tokens / time since the previous prefill log, i.e. the back-to-back
batch rate. Reports implied inter-batch gap (ms) and tok/s per DP rank, split by #new-token size.
Usage: sgl_prefill_busy_rate.py <window-filtered prefill log>
"""
import re, statistics as st, sys, collections
R = re.compile(r"(DP\d+).*#new-token: (\d+), #cached-token: (\d+).*#queue-req: (\d+).*input throughput \(token/s\): ([0-9.]+)")
d = collections.defaultdict(list)
for l in open(sys.argv[1]):
    m = R.search(l)
    if not m:
        continue
    dp, new, cached, q, thr = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4)), float(m.group(5))
    if q >= 1 and thr > 0:
        d[dp].append((new, cached, thr, 1000 * new / thr))
def pct(xs, p):
    xs = sorted(xs); return xs[min(len(xs) - 1, int(p * len(xs)))]
for dp in sorted(d):
    for tag, sel in (("all-backlog", d[dp]), ("full-chunk>=16000", [x for x in d[dp] if x[0] >= 16000])):
        if not sel:
            continue
        thr = [x[2] for x in sel]; gap = [x[3] for x in sel]; cached = [x[1] for x in sel]
        print(dp, tag, "n", len(sel), "tok/s p50", round(pct(thr, .5)), "p90", round(pct(thr, .9)), "gap_ms p50", round(pct(gap, .5)), "p90", round(pct(gap, .9)),
              "cached-tok/batch p50", pct(cached, .5))
