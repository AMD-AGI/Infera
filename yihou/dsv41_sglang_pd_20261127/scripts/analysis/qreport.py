#!/usr/bin/env python3
"""Per-time-window request distribution over SGLang PD queues/states, P and D, from gauges.txt (5 s /metrics scrapes, lines
'<epoch> <port> <metric>{labels} <value>') plus aiperf phase windows from profile_export.jsonl. Gauges are summed over DP ranks per
scrape (engine total), then averaged per window; per-rank mean = total / ranks. Also the client's in-flight requests per window
(requests with start <= t < end). Usage: qreport.py <gauges.txt> <profile_export.jsonl> <P port> <D port> [bin_s=600]"""
import sys, json, collections, statistics as st
g, prof, PP, DP = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
BIN = int(sys.argv[5]) if len(sys.argv) > 5 else 600
Q = ["num_queue_reqs", "num_prefill_bootstrap_queue_reqs", "num_running_reqs", "num_prefill_inflight_queue_reqs",
     "num_decode_prealloc_queue_reqs", "num_decode_transfer_queue_reqs", "num_decode_host_receive_queue_reqs",
     "num_decode_deferred_kv_release_reqs", "num_retracted_reqs", "num_paused_reqs", "num_grammar_queue_reqs"]
tot = collections.defaultdict(lambda: collections.defaultdict(float)); ranks = collections.defaultdict(set)
for line in open(g):
    p = line.split()
    if len(p) < 4 or p[1] not in (PP, DP): continue
    name = p[2].split("{")[0].replace("sglang:", "")
    if name not in Q: continue
    lab = p[2]; r = lab.split('dp_rank="')[1].split('"')[0] if 'dp_rank="' in lab else "0"
    ranks[p[1]].add(r); tot[(int(p[0]), p[1])][name] += float(p[-1])
# client phases + in-flight
reqs, ph = [], collections.defaultdict(lambda: [1e30, 0])
for l in open(prof):
    d = json.loads(l); md, m = d["metadata"], d["metrics"]
    s = md.get("request_start_ns") or (m.get("request_start_ns") or {}).get("value")
    e = md.get("request_end_ns") or (m.get("request_end_ns") or {}).get("value")
    if not s or not e: continue
    s, e = s / 1e9, e / 1e9; reqs.append((s, e)); a = ph[md.get("benchmark_phase")]; a[0] = min(a[0], s); a[1] = max(a[1], e)
ts = sorted({t for t, _ in tot}); t0 = ts[0]
def phase(t):
    for k, (a, b) in ph.items():
        if a <= t <= b: return k
    return "-"
print(f"gauges {g}\nP port {PP} ranks {len(ranks[PP])}, D port {DP} ranks {len(ranks[DP])}; scrapes {len(ts)}; bin {BIN}s")
for k, (a, b) in ph.items(): print(f"phase {k}: +{(a-t0)/60:.1f} .. +{(b-t0)/60:.1f} min ({(b-a)/60:.1f} min)")
def table(port, cols):
    rows = collections.defaultdict(list)
    for t in ts:
        if (t, port) in tot: rows[(t - t0) // BIN].append((t, tot[(t, port)]))
    hdr = "| window (min) | phase | client completed-in-flight* | " + " | ".join(c.replace("num_", "").replace("_reqs", "") for c in cols) + " |"
    out = [hdr, "|" + "---|" * (3 + len(cols))]
    for b in sorted(rows):
        v = rows[b]; mid = v[len(v) // 2][0]
        infl = st.mean(sum(1 for s, e in reqs if s <= t < e) for t, _ in v[::6])
        out.append(f"| {b*BIN//60}-{(b+1)*BIN//60} | {phase(mid)} | {infl:.0f} | " + " | ".join(f"{st.mean(x[c] for _, x in v):.1f}" for c in cols) + " |")
    return "\n".join(out)
Pc = ["num_queue_reqs", "num_prefill_bootstrap_queue_reqs", "num_running_reqs", "num_prefill_inflight_queue_reqs"]
Dc = ["num_decode_prealloc_queue_reqs", "num_decode_transfer_queue_reqs", "num_running_reqs", "num_queue_reqs", "num_retracted_reqs",
      "num_paused_reqs", "num_decode_host_receive_queue_reqs", "num_decode_deferred_kv_release_reqs"]
print(f"\n### P (port {PP}), engine total over DP ranks, mean per window\n" + table(PP, Pc))
print(f"\n### D (port {DP}), engine total over DP ranks, mean per window\n" + table(DP, Dc))
