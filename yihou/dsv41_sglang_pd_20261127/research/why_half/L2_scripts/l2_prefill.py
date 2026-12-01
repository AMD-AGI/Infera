#!/usr/bin/env python3
"""L2: SGLang P 'Prefill batch' stats per engine / DP rank over the c1536 and c2048 profiling windows.
Run on the crusoe login node: python3 - < l2_prefill.py   (read-only; prints JSON summary)."""
import re, json, sys, collections, datetime as dt
B = "/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs/"
LOGS = {"p0": B+"s6-p16d8/p0/server.log", "p1": B+"s6-p16d8/p1/server.log",
        "p2": B+"s6-p16d8-b/p2/server.log", "p3": B+"s6-p16d8-c/p3/server.log"}
WIN = {"c1536": ("2026-11-28 21:40:18", "2026-11-28 22:40:18"),
       "c2048": ("2026-11-28 23:22:22", "2026-11-29 00:22:22"),
       "stall": ("2026-11-28 22:55:00", "2026-11-28 22:59:30")}
R = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) (DP\d) .*Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+), full token usage: ([0-9.]+).*?#running-req: (\d+), #queue-req: (\d+), #pending-token: (\d+), (?:#replay-token: (\d+), )?#bootstrap-req: (\d+), #inflight-req: (\d+), #optimistic-req: (\d+).*input throughput \(token/s\): ([0-9.]+)")
FULL = 16000
def pct(xs, p):
    if not xs: return None
    xs = sorted(xs); return xs[min(len(xs)-1, int(p*len(xs)))]
def mean(xs): return sum(xs)/len(xs) if xs else None
out = {}
stall_lines = collections.defaultdict(list)
for eng, path in LOGS.items():
    recs = {w: collections.defaultdict(list) for w in WIN}
    for l in open(path, errors="replace"):
        if "Prefill batch" not in l: continue
        m = R.search(l)
        if not m: continue
        ts = m.group(1)
        for w, (a, b) in WIN.items():
            if a <= ts < b:
                g = m.groups()
                recs[w][g[1]].append(dict(ts=ts, seq=int(g[2]), new=int(g[3]), cached=int(g[4]), usage=float(g[5]),
                    run=int(g[6]), q=int(g[7]), pend=int(g[8]), replay=int(g[9] or 0), boot=int(g[10]),
                    infl=int(g[11]), opt=int(g[12]), thr=float(g[13])))
    for w in WIN:
        a, b = WIN[w]
        T = (dt.datetime.fromisoformat(b)-dt.datetime.fromisoformat(a)).total_seconds()
        for dp, rs in sorted(recs[w].items()):
            key = f"{w}/{eng}/{dp}"
            new = [r["new"] for r in rs]
            gaps = [r["new"]/r["thr"] for r in rs if r["thr"] > 0]   # s since previous prefill log on this rank
            fullg = [r["new"]/r["thr"] for r in rs if r["thr"] > 0 and r["new"] >= FULL]
            bl = [r for r in rs if r["q"] >= 1]
            bins = [(0,1024),(1024,4096),(4096,8192),(8192,12288),(12288,FULL),(FULL,10**9)]
            hist = {f"{lo}-{hi}": [sum(1 for x in new if lo <= x < hi), sum(x for x in new if lo <= x < hi)] for lo, hi in bins}
            per_min = collections.Counter(); per_min_n = collections.Counter()
            for r in rs:
                per_min[r["ts"][:16]] += r["new"]; per_min_n[r["ts"][:16]] += 1
            secs = set(r["ts"] for r in rs)
            big = [g for g in gaps if g > 2.0]
            out[key] = dict(T=T, n=len(rs), sum_new=sum(new), sum_cached=sum(r["cached"] for r in rs),
                sum_replay=sum(r["replay"] for r in rs), new_per_s=sum(new)/T,
                sum_gap_s=sum(gaps), gap_p10=pct(gaps,.1), gap_p50=pct(gaps,.5), gap_p90=pct(gaps,.9), gap_mean=mean(gaps),
                full_n=len(fullg), fullgap_p10=pct(fullg,.1), fullgap_p50=pct(fullg,.5), fullgap_p90=pct(fullg,.9), fullgap_mean=mean(fullg),
                full_thr_p50=pct([r["thr"] for r in rs if r["new"]>=FULL],.5),
                gaps_gt2s_n=len(big), gaps_gt2s_sum=sum(big), gaps_gt5s_n=sum(1 for g in gaps if g>5), max_gap=max(gaps) if gaps else None,
                secs_with_line=len(secs),
                hist=hist, seq_mean=mean([r["seq"] for r in rs]), seq_p90=pct([r["seq"] for r in rs],.9),
                new_mean=mean(new), new_p50=pct(new,.5),
                backlog_n=len(bl), backlog_notfull_n=sum(1 for r in bl if r["new"] < FULL),
                backlog_notfull_lt8k=sum(1 for r in bl if r["new"] < 8192),
                noq_n=len(rs)-len(bl),
                q_mean=mean([r["q"] for r in rs]), q_p90=pct([r["q"] for r in rs],.9), q_max=max([r["q"] for r in rs] or [0]),
                run_mean=mean([r["run"] for r in rs]), infl_mean=mean([r["infl"] for r in rs]), infl_p90=pct([r["infl"] for r in rs],.9),
                boot_mean=mean([r["boot"] for r in rs]), usage_mean=mean([r["usage"] for r in rs]), usage_max=max([r["usage"] for r in rs] or [0]),
                pend_mean=mean([r["pend"] for r in rs]),
                per_min={k: [per_min[k], per_min_n[k]] for k in sorted(per_min)})
            if w == "stall":
                out[key]["lines"] = [(r["ts"], r["new"], r["cached"], r["q"], r["run"], r["infl"], r["boot"], round(r["new"]/r["thr"],2) if r["thr"] else None) for r in rs]
json.dump(out, sys.stdout)
