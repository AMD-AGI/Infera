#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Decode load shapes of one SGLang PD AgentX run: what a decode-kernel workset must cover.

Inputs (raw run files, or the small extracts this script writes with `extract`):
  * D engine server.log ("Decode batch" lines per DP rank + the "Capture ... CUDA graph end. bs=[...]" lines)
  * aiperf profile_export.jsonl (one record per request; only benchmark_phase == profiling is used)

Subcommands
  extract  --dlog server.log --client profile_export.jsonl --out DIR
           -> DIR/d_decode_lines.log.gz (Decode-batch + graph-capture lines, verbatim)
              DIR/client_requests.csv.gz (start_ns,end_ns,ttft_ms,isl,osl,phase per request)
  analyze  --dlog <server.log | d_decode_lines.log.gz> --client <jsonl | client_requests.csv.gz> --out DIR
           [--bins 0,20,40] [--window-s 300] [--steady-from-s 300 --steady-to-s 1200]
           [--isl-cap-q 0.9] [--l-points 8192,16378,65536,131072,200000,300000]
           -> DIR/analysis.json, DIR/workset_params.json, DIR/running_windows.csv, DIR/isl_osl_windows.csv,
              DIR/bucket_occupancy.csv, DIR/context_L.csv, DIR/report.md

Definitions (all stated again in report.md)
  B           #running-req on one DP rank at a "Decode batch" log line (line-weighted; the D engine logs every
              decode-log-interval steps, so lines are a uniform sample in steps, not in wall time).
  bins        B in [lo, hi] closed on the right: S = 1..20, M = 21..40, above = > 40 (bins 0-20 / 20-40 of the mission).
  bucket(B)   smallest captured CUDA-graph batch size >= B (list read from the log); verify rows = 6 x bucket,
              draft rows = 5 x bucket (DSPARK block 5: verify width gamma+1 = 6, draft width 5; read from the log
              "num_tokens_per_req").
  maxrank B   per log second, max of B over the DP ranks that logged in that second (a proxy for the per-step
              max-over-ranks B that pads MoE/collective rows and selects the verify graph under attention DP).
  ctx/req D   '#full token' / B per line (pages held per running request, D log view).
  L client    context length of a request while it decodes: ISL + tokens generated so far; sampled uniformly in
              decode wall time from (start + TTFT) to end, linear in time (time-weighted per request).
"""

import argparse
import bisect
import csv
import datetime as dt
import gzip
import io
import json
import os
import re
import statistics as st
import sys

DEC = re.compile(
    r"^\[(?P<ts>\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) DP(?P<dp>\d+)[^\]]*\] Decode batch, (?P<kv>.*)$"
)
CAP = re.compile(
    r"Capture (?P<which>target|draft) verify CUDA graph (?P<ev>begin|end)\. (?P<rest>.*)$"
)


def opentext(path):
    if path.endswith(".gz"):
        return io.TextIOWrapper(gzip.open(path, "rb"), errors="replace")
    return open(path, errors="replace")


def q(a, p):
    """Nearest-rank quantile on a sorted copy (same rule as nightly_why/ttft_tput/dist.py)."""
    a = sorted(a)
    return a[min(len(a) - 1, int(p * len(a)))] if a else float("nan")


def wq(pairs, p):
    """Weighted quantile; pairs = [(value, weight)]."""
    pairs = sorted(pairs)
    tot = sum(w for _, w in pairs)
    acc = 0.0
    for v, w in pairs:
        acc += w
        if acc >= p * tot:
            return v
    return pairs[-1][0] if pairs else float("nan")


# ---------------------------------------------------------------- extract
def cmd_extract(a):
    os.makedirs(a.out, exist_ok=True)
    n = 0
    with (
        opentext(a.dlog) as f,
        gzip.open(os.path.join(a.out, "d_decode_lines.log.gz.tmp"), "wt") as g,
    ):
        for line in f:
            if "Decode batch," in line or ("Capture" in line and "CUDA graph" in line):
                g.write(line)
                n += 1
    os.replace(
        os.path.join(a.out, "d_decode_lines.log.gz.tmp"),
        os.path.join(a.out, "d_decode_lines.log.gz"),
    )
    m = 0
    with (
        open(a.client) as f,
        gzip.open(os.path.join(a.out, "client_requests.csv.gz.tmp"), "wt") as g,
    ):
        w = csv.writer(g)
        w.writerow(["start_ns", "end_ns", "ttft_ms", "isl", "osl", "phase", "cancelled"])
        for line in f:
            x = json.loads(line)
            md, mt = x["metadata"], x["metrics"]
            val = lambda k, mt=mt: mt.get(k, {}).get("value", "")
            w.writerow(
                [
                    md.get("request_start_ns"),
                    md.get("request_end_ns"),
                    val("time_to_first_token"),
                    val("input_sequence_length"),
                    val("output_sequence_length"),
                    md.get("benchmark_phase"),
                    int(bool(md.get("was_cancelled"))),
                ]
            )
            m += 1
    os.replace(
        os.path.join(a.out, "client_requests.csv.gz.tmp"),
        os.path.join(a.out, "client_requests.csv.gz"),
    )
    print(f"extract: {n} D lines, {m} client records -> {a.out}")


# ---------------------------------------------------------------- readers
def read_dlog(path):
    rows, graphs = [], {}
    with opentext(path) as f:
        for line in f:
            m = DEC.match(line)
            if m:
                kv = {}
                for part in m["kv"].split(","):
                    if ":" in part:
                        k, v = part.rsplit(":", 1)
                        try:
                            kv[k.strip()] = float(v)
                        except ValueError:
                            pass
                rows.append((dt.datetime.strptime(m["ts"], "%Y-%m-%d %H:%M:%S"), int(m["dp"]), kv))
                continue
            c = CAP.search(line)
            if c:
                g = graphs.setdefault(c["which"], {})
                if c["ev"] == "begin":
                    t = re.search(r"num_tokens_per_req=(\d+)", c["rest"])
                    if t:
                        g["num_tokens_per_req"] = int(t.group(1))
                else:
                    b = re.search(r"bs=\[([\d, ]+)\]", c["rest"])
                    if b:
                        g["bs"] = [int(v) for v in b.group(1).split(",")]
    return rows, graphs


def read_client(path):
    reqs = []
    if path.endswith(".csv.gz") or path.endswith(".csv"):
        with opentext(path) as f:
            for r in csv.DictReader(f):
                if r["phase"] != "profiling":
                    continue
                reqs.append(
                    (
                        int(r["start_ns"]) / 1e9,
                        int(r["end_ns"]) / 1e9,
                        float(r["ttft_ms"] or 0),
                        float(r["isl"] or 0),
                        float(r["osl"] or 0),
                    )
                )
    else:
        with open(path) as f:
            for line in f:
                x = json.loads(line)
                md, mt = x["metadata"], x["metrics"]
                if md.get("benchmark_phase") != "profiling":
                    continue
                val = lambda k, mt=mt: mt.get(k, {}).get("value", 0) or 0
                reqs.append(
                    (
                        md["request_start_ns"] / 1e9,
                        md["request_end_ns"] / 1e9,
                        float(val("time_to_first_token")),
                        float(val("input_sequence_length")),
                        float(val("output_sequence_length")),
                    )
                )
    return reqs


# ---------------------------------------------------------------- analyze
def binname(b, edges):
    for lo, hi in zip(edges[:-1], edges[1:]):
        if lo < b <= hi:
            return f"{lo}-{hi}"
    return f">{edges[-1]}"


def cmd_analyze(a):
    os.makedirs(a.out, exist_ok=True)
    edges = [int(v) for v in a.bins.split(",")]
    lpts = [int(v) for v in a.l_points.split(",")]
    rows, graphs = read_dlog(a.dlog)
    reqs = read_client(a.client)
    if not rows or not reqs:
        sys.exit("no Decode-batch lines or no profiling requests")
    t0 = min(r[0] for r in reqs)
    t1 = max(r[1] for r in reqs)
    wa = dt.datetime.fromtimestamp(t0, dt.timezone.utc).replace(tzinfo=None)
    wb = dt.datetime.fromtimestamp(t1, dt.timezone.utc).replace(tzinfo=None)
    D = [r for r in rows if wa <= r[0] <= wb]
    dur = t1 - t0
    sa = wa + dt.timedelta(seconds=a.steady_from_s)
    sb = wa + dt.timedelta(seconds=min(a.steady_to_s, dur))
    S = [r for r in D if sa <= r[0] < sb]
    ver = graphs.get("target", {})
    dra = graphs.get("draft", {})
    bs_list = sorted(ver.get("bs", []))
    vw = ver.get("num_tokens_per_req")
    dw = dra.get("num_tokens_per_req")

    def bucket(b):
        i = bisect.bisect_left(bs_list, b)
        return bs_list[i] if i < len(bs_list) else None

    out = {
        "inputs": {"dlog": os.path.basename(a.dlog), "client": os.path.basename(a.client)},
        "profiling_window_utc": [wa.isoformat(), wb.isoformat()],
        "profiling_window_s": round(dur, 1),
        "steady_window_s": [a.steady_from_s, min(a.steady_to_s, dur)],
        "bins": edges,
    }

    # running-req per rank, by window
    with open(os.path.join(a.out, "running_windows.csv.tmp"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "window_min",
                "lines",
                "mean",
                "p10",
                "p50",
                "p90",
                "max",
                "transfer_req_mean",
                "gen_tok_s_per_rank",
            ]
            + [f"share_{binname(e + 1, edges)}" for e in edges[:-1]]
            + [f"share_>{edges[-1]}"]
        )
        wins = list(range(0, int(dur) + a.window_s, a.window_s))

        def wrow(label, v):
            r = [x[2].get("#running-req", 0) for x in v]
            sh = [
                sum(1 for b in r if lo < b <= hi) / len(r) for lo, hi in zip(edges[:-1], edges[1:])
            ]
            sh.append(sum(1 for b in r if b > edges[-1]) / len(r))
            w.writerow(
                [
                    label,
                    len(v),
                    round(st.mean(r), 1),
                    q(r, 0.1),
                    q(r, 0.5),
                    q(r, 0.9),
                    max(r),
                    round(st.mean(x[2].get("#transfer-req", 0) for x in v), 1),
                    round(st.mean(x[2].get("gen throughput (token/s)", 0) for x in v)),
                ]
                + [round(s, 3) for s in sh]
            )

        for i in range(len(wins) - 1):
            lo = wa + dt.timedelta(seconds=wins[i])
            hi = wa + dt.timedelta(seconds=wins[i + 1])
            v = [x for x in D if lo <= x[0] < hi]
            if v:
                wrow(f"{wins[i] // 60}-{min(wins[i + 1], int(dur)) / 60:.1f}", v)
        wrow("all", D)
        wrow(f"steady {a.steady_from_s // 60}-{min(a.steady_to_s, dur) / 60:.0f}", S)
    os.replace(
        os.path.join(a.out, "running_windows.csv.tmp"), os.path.join(a.out, "running_windows.csv")
    )

    def bstats(v):
        r = [x[2].get("#running-req", 0) for x in v]
        d = {
            "lines": len(r),
            "mean": round(st.mean(r), 1),
            "p10": q(r, 0.1),
            "p50": q(r, 0.5),
            "p90": q(r, 0.9),
            "max": max(r),
        }
        d["share"] = {
            binname(lo + 1, edges): round(sum(1 for b in r if lo < b <= hi) / len(r), 3)
            for lo, hi in zip(edges[:-1], edges[1:])
        }
        d["share"][f">{edges[-1]}"] = round(sum(1 for b in r if b > edges[-1]) / len(r), 3)
        return d

    out["running_per_rank"] = {"all": bstats(D), "steady": bstats(S)}

    # max over ranks per log second (proxy)
    persec = {}
    for t, dp, kv in S:
        persec.setdefault(t, {})[dp] = kv.get("#running-req", 0)
    mx = [max(v.values()) for v in persec.values() if len(v) >= 2]
    out["maxrank_B_steady_proxy"] = {
        "seconds": len(mx),
        "p10": q(mx, 0.1),
        "p50": q(mx, 0.5),
        "p90": q(mx, 0.9),
        "max": max(mx) if mx else None,
        "share": {
            binname(lo + 1, edges): round(sum(1 for b in mx if lo < b <= hi) / len(mx), 3)
            for lo, hi in zip(edges[:-1], edges[1:])
        },
    }
    out["maxrank_B_steady_proxy"]["share"][f">{edges[-1]}"] = round(
        sum(1 for b in mx if b > edges[-1]) / len(mx), 3
    )

    # graph buckets and occupancy (steady, own-rank B and max-rank proxy)
    out["graph"] = {
        "verify_num_tokens_per_req": vw,
        "draft_num_tokens_per_req": dw,
        "captured_bs": bs_list,
    }
    occ_own, occ_max = {}, {}
    for t, dp, kv in S:
        bk = bucket(int(kv.get("#running-req", 0)))
        occ_own[bk] = occ_own.get(bk, 0) + 1
    for b in mx:
        bk = bucket(int(b))
        occ_max[bk] = occ_max.get(bk, 0) + 1
    with open(os.path.join(a.out, "bucket_occupancy.csv.tmp"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "graph_bs",
                "bin",
                "verify_rows",
                "draft_rows",
                "share_own_rank_B",
                "share_maxrank_B_proxy",
            ]
        )
        for bk in sorted(set(occ_own) | set(occ_max), key=lambda v: (v is None, v or 0)):
            w.writerow(
                [
                    bk,
                    binname(bk, edges) if bk else "uncaptured",
                    (vw or 0) * (bk or 0),
                    (dw or 0) * (bk or 0),
                    round(occ_own.get(bk, 0) / max(1, len(S)), 4),
                    round(occ_max.get(bk, 0) / max(1, len(mx)), 4),
                ]
            )
    os.replace(
        os.path.join(a.out, "bucket_occupancy.csv.tmp"), os.path.join(a.out, "bucket_occupancy.csv")
    )

    # D-log context per running request, by bin (steady)
    ctx = {}
    for t, dp, kv in S:
        b = kv.get("#running-req", 0)
        if b > 0 and "#full token" in kv:
            ctx.setdefault(binname(b, edges), []).append(kv["#full token"] / b)
    out["ctx_per_req_dlog_steady"] = {
        k: {
            "lines": len(v),
            "mean_k": round(st.mean(v) / 1e3, 1),
            "p50_k": round(q(v, 0.5) / 1e3, 1),
            "p90_k": round(q(v, 0.9) / 1e3, 1),
        }
        for k, v in sorted(ctx.items())
    }

    # client ISL / OSL per window and caps
    def islosl(sel):
        i = [s[3] for s in sel]
        o = [s[4] for s in sel]
        return {
            "n": len(sel),
            "isl_mean": round(st.mean(i)),
            "isl_p50": q(i, 0.5),
            "isl_p90": q(i, 0.9),
            "isl_p99": q(i, 0.99),
            "isl_max": max(i),
            "osl_mean": round(st.mean(o)),
            "osl_p50": q(o, 0.5),
            "osl_p90": q(o, 0.9),
            "osl_p99": q(o, 0.99),
            "osl_max": max(o),
        }

    with open(os.path.join(a.out, "isl_osl_windows.csv.tmp"), "w", newline="") as f:
        w = csv.writer(f)
        keys = None
        wins = list(range(0, int(dur) + a.window_s, a.window_s))
        for i in range(len(wins) - 1):
            sel = [r for r in reqs if wins[i] <= r[0] - t0 < wins[i + 1]]
            if sel:
                d = islosl(sel)
                if keys is None:
                    keys = list(d)
                    w.writerow(["window_min"] + keys)
                w.writerow(
                    [f"{wins[i] // 60}-{min(wins[i + 1], int(dur)) / 60:.1f}"]
                    + [d[k] for k in keys]
                )
        d = islosl(reqs)
        w.writerow(["all"] + [d[k] for k in keys])
    os.replace(
        os.path.join(a.out, "isl_osl_windows.csv.tmp"), os.path.join(a.out, "isl_osl_windows.csv")
    )
    out["isl_osl_all"] = islosl(reqs)
    isl_cap = q([r[3] for r in reqs], a.isl_cap_q)
    osl_cap = q([r[4] for r in reqs], a.isl_cap_q)
    out["caps"] = {
        "quantile": a.isl_cap_q,
        "isl_cap": isl_cap,
        "osl_cap": osl_cap,
        "share_requests_isl_above_cap": round(
            sum(1 for r in reqs if r[3] > isl_cap) / len(reqs), 4
        ),
        "share_requests_osl_above_cap": round(
            sum(1 for r in reqs if r[4] > osl_cap) / len(reqs), 4
        ),
    }

    # client time-weighted context L while decoding
    pairs = []
    K = 16
    for s, e, ttft, isl, osl in reqs:
        d0 = s + ttft / 1e3
        if osl <= 1 or e <= d0:
            continue
        span = e - d0
        for k in range(K):
            f = (k + 0.5) / K
            pairs.append((isl + f * osl, span / K))
    tot = sum(w for _, w in pairs)
    share = lambda lo, hi: round(sum(w for v, w in pairs if lo < v <= hi) / tot, 4)
    Ld = {
        "requests": sum(1 for r in reqs if r[4] > 1),
        "p10": round(wq(pairs, 0.1)),
        "p50": round(wq(pairs, 0.5)),
        "p90": round(wq(pairs, 0.9)),
        "p99": round(wq(pairs, 0.99)),
        "share_L_le_16378": share(0, 16378),
        "share_L_le_131072": share(0, 131072),
        "share_L_131072_300000": share(131072, 300000),
        "share_L_gt_isl_cap": share(isl_cap, float("inf")),
    }
    out["L_time_weighted_client"] = Ld
    with open(os.path.join(a.out, "context_L.csv.tmp"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["L_upper", "time_weighted_share_below"])
        for p in lpts + [int(isl_cap), 10**9]:
            w.writerow([p, share(0, p)])
    os.replace(os.path.join(a.out, "context_L.csv.tmp"), os.path.join(a.out, "context_L.csv"))
    # batch max-L above the cap, independence estimate [inference]
    p = Ld["share_L_gt_isl_cap"]
    est = {}
    for bname, b in (
        ("B=p50 steady", out["running_per_rank"]["steady"]["p50"]),
        ("B=10", 10),
        ("B=20", 20),
        ("B=40", 40),
    ):
        est[bname] = round(1 - (1 - p) ** b, 3)
    out["batch_maxL_above_cap_estimate_independent"] = est

    # decisive workset parameters
    wp = {
        "verify_tokens_per_req": vw,
        "draft_tokens_per_req": dw,
        "bins": [],
        "L_bins": [
            {"name": "L1", "range": [0, 131072]},
            {"name": "L2", "range": [131072, int(isl_cap)]},
        ],
        "L_points": [p for p in lpts if p <= isl_cap],
        "L_cap": int(isl_cap),
        "OSL_cap": int(osl_cap),
        "above_cap": "route to the original kernel (no workset case)",
        "L_dependent_ops": a.l_dependent_ops,
        "L_switch_unfiltered_max_L": a.l_switch,
        "rows_key": "bucket(max over DP ranks of B) for every target-verify op; own-rank B sets real (non-pad) requests",
    }
    for lo, hi in zip(edges[:-1], edges[1:]):
        bks = [b for b in bs_list if lo < b <= hi]
        nxt = bucket(hi)
        if nxt and nxt not in bks:
            bks.append(nxt)
        wp["bins"].append(
            {
                "name": f"{lo}-{hi}",
                "B_range": [lo + 1, hi],
                "graph_bs": bks,
                "verify_rows": [vw * b for b in bks] if vw else None,
                "draft_rows": [dw * b for b in bks] if dw else None,
                "steady_share_own_rank": out["running_per_rank"]["steady"]["share"][f"{lo}-{hi}"],
                "steady_share_maxrank_proxy": out["maxrank_B_steady_proxy"]["share"][f"{lo}-{hi}"],
            }
        )
    with open(os.path.join(a.out, "workset_params.json.tmp"), "w") as f:
        json.dump(wp, f, indent=1)
    os.replace(
        os.path.join(a.out, "workset_params.json.tmp"), os.path.join(a.out, "workset_params.json")
    )
    with open(os.path.join(a.out, "analysis.json.tmp"), "w") as f:
        json.dump(out, f, indent=1)
    os.replace(os.path.join(a.out, "analysis.json.tmp"), os.path.join(a.out, "analysis.json"))
    print(
        json.dumps(
            {
                "running_steady": out["running_per_rank"]["steady"],
                "maxrank": out["maxrank_B_steady_proxy"],
                "caps": out["caps"],
                "L": Ld,
                "ctx_dlog": out["ctx_per_req_dlog_steady"],
                "graph": out["graph"],
                "batch_maxL_est": est,
            },
            indent=1,
        )
    )


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("extract")
    e.add_argument("--dlog", required=True)
    e.add_argument("--client", required=True)
    e.add_argument("--out", required=True)
    n = sp.add_parser("analyze")
    n.add_argument("--dlog", required=True)
    n.add_argument("--client", required=True)
    n.add_argument("--out", required=True)
    n.add_argument("--bins", default="0,20,40")
    n.add_argument("--window-s", type=int, default=300)
    n.add_argument("--steady-from-s", type=int, default=300)
    n.add_argument("--steady-to-s", type=int, default=1200)
    n.add_argument("--isl-cap-q", type=float, default=0.9)
    n.add_argument("--l-points", default="8192,16378,65536,131072,200000,300000")
    # model facts from code reading (DSv4.1-Flash on sglang 5d521f0d2a: decode_op_shapes.md sec. 4,
    # WORKSET_TEMPLATE.v2.md sec. 3); pass your model's values
    n.add_argument(
        "--l-switch",
        type=int,
        default=16378,
        help="max batch L of the unfiltered verify graph variant (max L + 6 <= 16384)",
    )
    n.add_argument(
        "--l-dependent-ops",
        default="DSA indexer only (logits + top-k + candidate/reindex); every other op depends on B only",
    )
    a = ap.parse_args()
    {"extract": cmd_extract, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
