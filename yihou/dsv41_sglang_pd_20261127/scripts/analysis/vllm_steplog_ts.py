#!/usr/bin/env python3
"""vLLM vpd_steplog time split per DP rank inside [start, end) epoch window.

Usage: vllm_steplog_ts.py --start EPOCH --end EPOCH --label X --out-json f.json [--out-csv per_min.csv] steps-r*.csv
Counts only 'S,' rows with dummy==0. busy_frac = sum(dt_ms of real steps with reqs>0)/window.
P side: toks = scheduled (uncached, computed) prefill tokens per step.
D side: reqs = running requests in the step, toks = query tokens (1 + spec tokens per req).
"""
import argparse, collections, json, statistics as st


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def summ(xs):
    return {"n": len(xs), "mean": round(st.mean(xs), 3), "p10": pct(xs, .1), "p50": pct(xs, .5), "p90": pct(xs, .9), "max": max(xs)} if xs else None


ap = argparse.ArgumentParser()
ap.add_argument("csvs", nargs="+")
ap.add_argument("--start", type=float, required=True)
ap.add_argument("--end", type=float, required=True)
ap.add_argument("--label", required=True)
ap.add_argument("--out-json", required=True)
ap.add_argument("--out-csv")
a = ap.parse_args()
win = a.end - a.start
out = {"label": a.label, "window_s": win, "ranks": {}}
perminute = collections.defaultdict(lambda: collections.defaultdict(list))
for f in a.csvs:
    hdr = None
    rows = []
    for line in open(f):
        if line.startswith("#S,"):
            hdr = line[1:].strip().split(",")
            continue
        if not line.startswith("S,") or hdr is None:
            continue
        r = dict(zip(hdr, line.strip().split(",")))
        t = float(r["wall"])
        if not (a.start <= t < a.end) or r["dummy"] != "0":
            continue
        rows.append(r)
    real = [r for r in rows if int(r["reqs"]) > 0]
    rank = f.split("/")[-2] + ":" + (real[0]["rank"] if real else "?")
    dt = [float(r["dt_ms"]) for r in real]
    toks = [int(r["toks"]) for r in real]
    reqs = [int(r["reqs"]) for r in real]
    walls = sorted(float(r["wall"]) for r in real)
    cad = [1000 * (b - x) for x, b in zip(walls, walls[1:])]
    dec_only = [r for r in real if int(r["n_new"] or 0) == 0]
    out["ranks"][rank] = {
        "steps": len(real),
        "busy_frac_sum_dt": round(sum(dt) / 1000 / win, 3),
        "tokens_total": sum(toks),
        "tokens_per_s": round(sum(toks) / win, 1),
        "tokens_per_step": summ(toks),
        "reqs_per_step": summ(reqs),
        "dt_ms": summ(dt),
        "cadence_ms": summ(cad),
        "new_reqs_admitted": sum(int(r["n_new"] or 0) for r in real),
        "preempted": sum(int(r["n_preempted"] or 0) for r in real),
        "decode_only_steps": len(dec_only),
        "decode_only_dt_ms": summ([float(r["dt_ms"]) for r in dec_only]),
        "decode_only_reqs": summ([int(r["reqs"]) for r in dec_only]),
    }
    for r in real:
        m = int((float(r["wall"]) - a.start) // 60)
        perminute[m][f"{rank}.toks"].append(int(r["toks"]))
        perminute[m][f"{rank}.reqs"].append(int(r["reqs"]))
        perminute[m][f"{rank}.dt"].append(float(r["dt_ms"]))
    v = out["ranks"][rank]
    print(a.label, rank, "steps", v["steps"], "busy", v["busy_frac_sum_dt"], "tok/s", v["tokens_per_s"], "tok/step", v["tokens_per_step"]["mean"],
          "reqs/step", v["reqs_per_step"]["mean"], v["reqs_per_step"]["p50"], v["reqs_per_step"]["p90"], "dt p50", v["dt_ms"]["p50"], "cad p50", v["cadence_ms"]["p50"],
          "new", v["new_reqs_admitted"], "preempt", v["preempted"])
json.dump(out, open(a.out_json, "w"), indent=1)
if a.out_csv:
    keys = sorted({k for m in perminute.values() for k in m})
    with open(a.out_csv, "w") as fo:
        fo.write("minute," + ",".join(keys) + "\n")
        for m in sorted(perminute):
            vals = []
            for k in keys:
                xs = perminute[m].get(k)
                if not xs:
                    vals.append("")
                elif k.endswith(".toks"):
                    vals.append(f"{sum(xs)/60:.0f}")
                else:
                    vals.append(f"{st.mean(xs):.1f}")
            fo.write(f"{m}," + ",".join(vals) + "\n")
