#!/usr/bin/env python3
"""Parse SGLang scheduler stat lines ("Prefill batch" / "Decode batch") and summarise a time window.

Usage:
  sgl_batch_stats.py --log server.log [--log more.log] --t0 'YYYY-MM-DD HH:MM:SS' --t1 '...'
                     --label NAME --out-json out.json [--bin 60] [--role-filter prefill|decode|both]

Per DP rank and aggregated: per-line counters (mean/p50/p90/max), token sums for prefill
(#new-token = computed/uncached, #cached-token = prefix hit), gen throughput (decode, as logged),
and a per-bin time series (mean of each counter per bin, summed token rates).
Timestamps are the log's own (second resolution).
"""
import argparse, json, re, statistics as st
from collections import defaultdict
from datetime import datetime

HDR = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) (DP\d+) TP\d+ EP\d+ PID\d+\] (Prefill|Decode) batch, (.*)$")
KV = re.compile(r"(#?[A-Za-z_0-9 \-\(\)/]+?): ([0-9.]+|True|False)")

def parse_fields(rest):
    out = {}
    for part in rest.split(", "):
        if ": " not in part:
            continue
        k, v = part.rsplit(": ", 1)
        k = k.strip()
        if v in ("True", "False"):
            out[k] = v == "True"; continue
        try:
            out[k] = float(v)
        except ValueError:
            pass
    return out

def pct(xs, p):
    if not xs: return None
    xs = sorted(xs); i = min(len(xs) - 1, max(0, int(round(p / 100 * (len(xs) - 1)))))
    return xs[i]

def summ(xs):
    if not xs: return None
    return {"n": len(xs), "mean": round(st.fmean(xs), 3), "p50": pct(xs, 50), "p90": pct(xs, 90), "max": max(xs)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", action="append", required=True)
    ap.add_argument("--t0", required=True); ap.add_argument("--t1", required=True)
    ap.add_argument("--label", required=True); ap.add_argument("--out-json", required=True)
    ap.add_argument("--bin", type=int, default=60)
    a = ap.parse_args()
    t0 = datetime.strptime(a.t0, "%Y-%m-%d %H:%M:%S").timestamp()
    t1 = datetime.strptime(a.t1, "%Y-%m-%d %H:%M:%S").timestamp()
    dur = t1 - t0
    rows = []  # (ts, role, rank, fields)
    for fn in a.log:
        with open(fn, errors="replace") as f:
            for line in f:
                if "batch, " not in line: continue
                m = HDR.match(line.rstrip("\n"))
                if not m: continue
                ts = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").timestamp()
                if ts < t0 or ts >= t1: continue
                rows.append((ts, m.group(3).lower(), m.group(2), parse_fields(m.group(4))))
    res = {"label": a.label, "logs": a.log, "t0": a.t0, "t1": a.t1, "duration_s": dur, "roles": {}}
    for role in ("prefill", "decode"):
        rr = [r for r in rows if r[1] == role]
        if not rr: continue
        ranks = sorted({r[2] for r in rr})
        counters = sorted({k for r in rr for k, v in r[3].items() if not isinstance(v, bool)})
        per_rank = {}
        for rk in ranks:
            sub = [r for r in rr if r[2] == rk]
            d = {"lines": len(sub)}
            for c in counters:
                xs = [r[3][c] for r in sub if c in r[3]]
                d[c] = summ(xs)
            if role == "prefill":
                d["new_token_sum"] = sum(r[3].get("#new-token", 0) for r in sub)
                d["cached_token_sum"] = sum(r[3].get("#cached-token", 0) for r in sub)
                d["new_tok_per_s"] = round(d["new_token_sum"] / dur, 1)
                d["cached_tok_per_s"] = round(d["cached_token_sum"] / dur, 1)
                tot = d["new_token_sum"] + d["cached_token_sum"]
                d["hit_rate_tokens"] = round(d["cached_token_sum"] / tot, 4) if tot else None
                d["new_seq_sum"] = sum(r[3].get("#new-seq", 0) for r in sub)
            per_rank[rk] = d
        agg = {"lines": len(rr)}
        if role == "prefill":
            agg["new_tok_per_s_total"] = round(sum(per_rank[k]["new_tok_per_s"] for k in ranks), 1)
            agg["cached_tok_per_s_total"] = round(sum(per_rank[k]["cached_tok_per_s"] for k in ranks), 1)
            nt = sum(per_rank[k]["new_token_sum"] for k in ranks); ct = sum(per_rank[k]["cached_token_sum"] for k in ranks)
            agg["hit_rate_tokens"] = round(ct / (nt + ct), 4) if nt + ct else None
            agg["new_seq_total"] = sum(per_rank[k]["new_seq_sum"] for k in ranks)
        # time series: per bin, per counter mean across lines of all ranks (per-rank level), and
        # token sums -> rates (all ranks)
        bins = defaultdict(list)
        for r in rr:
            bins[int((r[0] - t0) // a.bin)].append(r)
        series = []
        for b in sorted(bins):
            sub = bins[b]
            e = {"bin_start_s": b * a.bin, "lines": len(sub)}
            for c in counters:
                xs = [r[3][c] for r in sub if c in r[3]]
                if xs: e[c] = round(st.fmean(xs), 2); e[c + "_max"] = max(xs)
            if role == "prefill":
                e["new_tok_per_s"] = round(sum(r[3].get("#new-token", 0) for r in sub) / a.bin, 1)
                e["cached_tok_per_s"] = round(sum(r[3].get("#cached-token", 0) for r in sub) / a.bin, 1)
            series.append(e)
        res["roles"][role] = {"ranks": ranks, "per_rank": per_rank, "agg": agg, "series": series}
    with open(a.out_json, "w") as f:
        json.dump(res, f, indent=1)
    # short stdout summary
    for role, v in res["roles"].items():
        print(f"== {a.label} {role} ranks={v['ranks']} lines={v['agg']['lines']}")
        for rk, d in v["per_rank"].items():
            keys = ["#running-req", "#queue-req", "#inflight-req", "#bootstrap-req", "#prealloc-req", "#transfer-req",
                    "#retracted-req", "accept len", "gen throughput (token/s)", "full token usage", "#new-token", "#cached-token",
                    "input throughput (token/s)", "#new-seq"]
            s = " ".join(f"{k}={d[k]['mean']}/{d[k]['p90']}/{d[k]['max']}" for k in keys if d.get(k))
            extra = ""
            if role == "prefill":
                extra = f" new_tok/s={d['new_tok_per_s']} cached_tok/s={d['cached_tok_per_s']} hit={d['hit_rate_tokens']}"
            print(f"  {rk} lines={d['lines']} {s}{extra}")
        if role == "prefill":
            print("  agg", v["agg"])

if __name__ == "__main__":
    main()
