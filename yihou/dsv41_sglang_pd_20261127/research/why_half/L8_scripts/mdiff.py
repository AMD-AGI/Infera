#!/usr/bin/env python3
"""Diff sglang /metrics snapshots (before/after) per engine and DP rank. Read-only.
usage: mdiff.py <bench_dir>   (expects metrics_before_<i>.txt / metrics_after_<i>.txt, i=0..5)
engine map (point log order): 0=p0 1=p1 2=p2 3=d0 4=p3 5=d1
"""
import re, sys, collections
ENG = {0: "p0", 1: "p1", 2: "p2", 3: "d0", 4: "p3", 5: "d1"}
LINE = re.compile(r'^(\S+?)(\{(.*)\})?\s+(\S+)$')
LAB = re.compile(r'(\w+)="([^"]*)"')

def load(path):
    d = {}
    for ln in open(path):
        if ln.startswith('#'):
            continue
        m = LINE.match(ln.strip())
        if not m:
            continue
        name, labs, val = m.group(1), m.group(3) or '', m.group(4)
        try:
            v = float(val)
        except ValueError:
            continue
        lab = dict(LAB.findall(labs))
        lab.pop('model_name', None)
        d[(name, tuple(sorted(lab.items())))] = v
    return d

def delta(a, b):
    return {k: b[k] - a.get(k, 0.0) for k in b}

def hq(buckets, q):
    # buckets: list of (le, cum)
    buckets = sorted(buckets, key=lambda x: float('inf') if x[0] == '+Inf' else float(x[0]))
    tot = buckets[-1][1]
    if tot <= 0:
        return float('nan')
    prev_le, prev_c = 0.0, 0.0
    for le, c in buckets:
        lev = float('inf') if le == '+Inf' else float(le)
        if c >= q * tot:
            if lev == float('inf'):
                return prev_le
            if c == prev_c:
                return lev
            return prev_le + (lev - prev_le) * (q * tot - prev_c) / (c - prev_c)
        prev_le, prev_c = lev, c
    return prev_le

bd = sys.argv[1]
for i in range(6):
    e = ENG[i]
    a = load(f"{bd}/metrics_before_{i}.txt"); b = load(f"{bd}/metrics_after_{i}.txt")
    D = delta(a, b)
    print(f"===== {e}")
    # counters / totals
    for (n, lab), v in sorted(D.items()):
        L = dict(lab)
        if n in ("sglang:num_requests_total", "sglang:prompt_tokens_total", "sglang:generation_tokens_total",
                 "sglang:cached_tokens_total", "sglang:num_aborted_requests_total", "sglang:failed_session_recoveries_total",
                 "sglang:routing_keys_active"):
            print(f"  {n} {L} delta={v:.0f} after={b[(n,lab)]:.0f}")
    # per-rank items
    byr = collections.defaultdict(dict)
    hist = collections.defaultdict(list)
    for (n, lab), v in D.items():
        L = dict(lab); r = L.get('dp_rank')
        if r is None:
            continue
        if n.endswith('_bucket'):
            key = (n[:-7], r, L.get('stage', ''))
            hist[key].append((L['le'], v))
        elif n.endswith('_sum') or n.endswith('_count'):
            base, suf = n.rsplit('_', 1)
            byr[(base, r, L.get('stage', ''))][suf] = v
        elif n in ("sglang:num_transfer_failed_reqs_total", "sglang:num_bootstrap_failed_reqs_total",
                   "sglang:scheduler_idle_seconds_total", "sglang:scheduler_iterations_total"):
            byr[(n, r, '')]['val'] = v
        elif n == "sglang:prefill_effective_tokens_total":
            byr[(n, r, L['mode'])]['val'] = v
        elif n == "sglang:scheduler_stage_seconds_total":
            byr[(n, r, L['category'])]['val'] = v
        elif n == "sglang:realtime_tokens_total":
            byr[(n, r, L['mode'])]['val'] = v
    for k in sorted(byr):
        n, r, st = k; x = byr[k]
        if 'val' in x:
            print(f"  r{r} {n}[{st}] delta={x['val']:.3f}")
        elif x.get('count', 0) > 0:
            h = hist.get(k, [])
            qs = ''
            if h:
                qs = ' p50=%.3f p90=%.3f p99=%.3f' % (hq(h, .5), hq(h, .9), hq(h, .99))
            print(f"  r{r} {n}[{st}] n={x['count']:.0f} mean={x['sum']/x['count']:.4f}{qs}")
