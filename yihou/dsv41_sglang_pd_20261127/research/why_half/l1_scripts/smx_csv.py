# Summarise an aiperf server_metrics_export.csv (profiling-window stats) per engine.
# usage: python3 smx_csv.py <csv> ; read-only.
import csv, sys, collections
ENG = {"127.0.0.1:6100": "p0", "127.0.0.1:6300": "p1", "10.245.149.42:6500": "p2", "10.245.149.42:6200": "d0",
       "10.245.155.20:6700": "p3", "10.245.155.20:6400": "d1"}
rows = list(csv.reader(open(sys.argv[1])))
sec = None; hdr = None
G = collections.defaultdict(list); C = collections.defaultdict(lambda: [0.0, 0.0]); H = collections.defaultdict(lambda: [0, 0.0, []])
for r in rows:
    if not r or r[0].startswith("#"): continue
    if r[0] == "Endpoint": hdr = r; sec = r[4]; continue
    d = dict(zip(hdr, r)); e = ENG.get(d["Endpoint"], d["Endpoint"]); m = d["Metric"].replace("sglang:", "")
    if sec == "avg":
        G[(e, m)].append((d.get("dp_rank", ""), float(d["avg"] or 0), float(d["p50"] or 0), float(d["p90"] or 0)))
    elif sec == "total":
        lab = "|".join(x for x in (d.get("mode"), d.get("stage"), d.get("category"), d.get("cache_source"), d.get("outcome"), d.get("kind"), d.get("rank_state"), d.get("status_code")) if x)
        t = float(d["total"] or 0); rt = float(d["rate"] or 0)
        C[(e, m, lab)][0] += t; C[(e, m, lab)][1] += rt
    elif sec == "count":
        lab = d.get("stage", "")
        k = (e, m, lab); n = int(float(d["count"] or 0)); s = float(d["sum"] or 0)
        H[k][0] += n; H[k][1] += s; H[k][2].append((d.get("dp_rank"), n, d.get("p50_estimate"), d.get("p90_estimate")))
WANT = ["num_running_reqs", "num_queue_reqs", "num_prefill_inflight_queue_reqs", "num_prefill_bootstrap_queue_reqs",
        "num_decode_transfer_queue_reqs", "num_decode_prealloc_queue_reqs", "num_decode_deferred_kv_release_reqs", "token_usage", "full_token_usage",
        "swa_token_usage", "gen_throughput", "spec_accept_length", "fwd_occupancy", "cache_hit_rate", "kv_used_tokens", "max_total_num_tokens", "routing_keys_active", "num_unique_running_routing_keys"]
print("== GAUGES (profiling-window avg; per-rank list then sum)")
for m in WANT:
    for e in ["p0", "p1", "p2", "p3", "d0", "d1"]:
        v = G.get((e, m))
        if not v: continue
        print(f"{e} {m}: ranks={[round(x[1],2) for x in v]} sum_avg={sum(x[1] for x in v):.2f} p90s={[round(x[3],1) for x in v]}")
print("== COUNTERS (window total, summed rate) nonzero")
for k in sorted(C):
    t, rt = C[k]
    if t == 0: continue
    print(f"{k[0]} {k[1]} [{k[2]}] total={t:.6g} rate={rt:.6g}/s")
print("== HISTOGRAMS (count, mean=sum/count, per-rank p50/p90 est)")
for k in sorted(H):
    n, s, per = H[k]
    if n == 0: continue
    print(f"{k[0]} {k[1]} [{k[2]}] n={n} mean={s/n:.4g} sum={s:.6g} p50={[p[2] for p in per]} p90={[p[3] for p in per]}")
