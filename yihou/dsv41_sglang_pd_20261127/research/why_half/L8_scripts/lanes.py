#!/usr/bin/env python3
"""Per-request analysis of aiperf profile_export.jsonl (stdout only). usage: lanes.py <profile_export.jsonl>"""
import json, sys, collections, statistics as st
recs = []
for ln in open(sys.argv[1]):
    try:
        d = json.loads(ln)
    except Exception:
        continue
    md, mt = d['metadata'], d.get('metrics', {})
    g = lambda k: (mt.get(k) or {}).get('value')
    recs.append(dict(ph=md.get('benchmark_phase'), sess=md.get('session_num'), conv=md.get('conversation_id'),
                     turn=md.get('turn_index'), kind=md.get('source_kind'), depth=md.get('agent_depth'),
                     cred=md.get('credit_issued_ns'), start=md.get('request_start_ns'), end=md.get('request_end_ns'),
                     canc=md.get('was_cancelled'), ttft=g('time_to_first_token'), isl=g('input_sequence_length'),
                     osl=g('output_sequence_length'), lat=g('request_latency'), err=('error' in d)))
print("records", len(recs), collections.Counter(r['ph'] for r in recs), "cancelled", sum(1 for r in recs if r['canc']),
      "with error key", sum(1 for r in recs if r['err']))
P = [r for r in recs if r['ph'] == 'profiling']
# uncached estimate: ISL_t - (ISL_prev + OSL_prev) within conversation (perfect cache), turn0 => ISL
byconv = collections.defaultdict(list)
for r in recs:
    byconv[r['conv']].append(r)
for c, L in byconv.items():
    L.sort(key=lambda r: (r['turn'] if r['turn'] is not None else -1))
    prev = None
    for r in L:
        if prev is None or r['isl'] is None or prev['isl'] is None:
            r['unc'] = r['isl']
        else:
            r['unc'] = max(0, r['isl'] - prev['isl'] - (prev['osl'] or 0))
        prev = r

def q(xs, p):
    xs = sorted(xs); return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else float('nan')

def summ(name, L):
    t = [r['ttft'] / 1000 for r in L if r['ttft'] is not None]
    if not t:
        print(f"  {name}: n={len(L)} no ttft"); return
    big = sum(1 for x in t if x > 100)
    print(f"  {name}: n={len(L)} ttft mean={st.mean(t):.1f}s p50={q(t,.5):.2f} p90={q(t,.9):.1f} p99={q(t,.99):.1f} "
          f">100s={big} ({100*big/len(t):.2f}%) ttft-sum-share={100*sum(t)/TT:.1f}%")
TT = sum(r['ttft'] / 1000 for r in P if r['ttft'] is not None)
print("profiling n", len(P), "ttft sum s", round(TT))
print("== by estimated uncached tokens (perfect-cache delta within conversation)")
for lo, hi in [(0, 2000), (2000, 8000), (8000, 16384), (16384, 32768), (32768, 65536), (65536, 1e12)]:
    summ(f"unc[{lo},{hi})", [r for r in P if r.get('unc') is not None and lo <= r['unc'] < hi])
print("== by turn index")
for lo, hi in [(0, 1), (1, 2), (2, 6), (6, 21), (21, 10**9)]:
    summ(f"turn[{lo},{hi})", [r for r in P if r['turn'] is not None and lo <= r['turn'] < hi])
print("== by ISL")
for lo, hi in [(0, 32768), (32768, 65536), (65536, 131072), (131072, 262144), (262144, 1e12)]:
    summ(f"isl[{lo},{hi})", [r for r in P if r['isl'] is not None and lo <= r['isl'] < hi])
print("== by source_kind / agent_depth")
for k in sorted(set(str(r['kind']) for r in P)):
    summ(f"kind={k}", [r for r in P if str(r['kind']) == k])
for k in sorted(set(r['depth'] for r in P if r['depth'] is not None)):
    summ(f"depth={k}", [r for r in P if r['depth'] == k])
slow = [r for r in P if r['ttft'] and r['ttft'] > 100000]
print("== TTFT>100s requests: n", len(slow), "unc p10/p50/p90",
      q([r['unc'] for r in slow if r.get('unc') is not None], .1), q([r['unc'] for r in slow if r.get('unc') is not None], .5),
      q([r['unc'] for r in slow if r.get('unc') is not None], .9), "turn p50", q([r['turn'] for r in slow], .5),
      "isl p50", q([r['isl'] for r in slow], .5))
fast = [r for r in P if r['ttft'] and r['ttft'] <= 100000]
print("== TTFT<=100s requests: unc p10/p50/p90", q([r['unc'] for r in fast if r.get('unc') is not None], .1),
      q([r['unc'] for r in fast if r.get('unc') is not None], .5), q([r['unc'] for r in fast if r.get('unc') is not None], .9))
# lane accounting over the profiling window: per session, time in request vs time between requests
t0 = min(r['start'] for r in P if r['start']); t1 = max(r['end'] for r in P if r['end'])
print("profiling span s", (t1 - t0) / 1e9)
inreq = sum((r['end'] - r['start']) / 1e9 for r in P if r['end'] and r['start'])
inttft = sum(r['ttft'] / 1000 for r in P if r['ttft'])
cr2st = [(r['start'] - r['cred']) / 1e9 for r in P if r['start'] and r['cred']]
print(f"lane-seconds in request={inreq:.0f} (avg in-flight {inreq/((t1-t0)/1e9):.0f}); in TTFT={inttft:.0f} "
      f"(avg {inttft/((t1-t0)/1e9):.0f} lanes); credit->start mean={st.mean(cr2st):.3f}s p99={q(cr2st,.99):.3f}")
slow_ttft = sum(r['ttft'] / 1000 for r in slow)
print(f"lanes held by TTFT>100s requests during their TTFT: avg {slow_ttft/((t1-t0)/1e9):.0f}")
# gaps between consecutive requests of the same session (client think/delay)
bys = collections.defaultdict(list)
for r in recs:
    if r['start'] and r['end']:
        bys[r['sess']].append(r)
gaps = []
for s, L in bys.items():
    L.sort(key=lambda r: r['start'])
    for a, b in zip(L, L[1:]):
        if b['ph'] == 'profiling':
            gaps.append((b['start'] - a['end']) / 1e9)
print(f"inter-request gap within session: n={len(gaps)} mean={st.mean(gaps):.2f}s p50={q(gaps,.5):.2f} p90={q(gaps,.9):.2f} p99={q(gaps,.99):.2f}")
# in-flight count per minute
mins = collections.Counter(); ttftmins = collections.Counter()
for r in P:
    if r['start'] and r['end']:
        for m in range(int((r['start'] - t0) / 6e10), int((r['end'] - t0) / 6e10) + 1):
            lo = max(r['start'], t0 + m * 6e10); hi = min(r['end'], t0 + (m + 1) * 6e10)
            if hi > lo:
                mins[m] += (hi - lo) / 6e10
print("avg in-flight per minute:", " ".join(f"{m}:{mins[m]:.0f}" for m in sorted(mins)))
