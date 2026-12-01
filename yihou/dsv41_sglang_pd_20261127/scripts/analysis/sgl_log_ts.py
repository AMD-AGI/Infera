#!/usr/bin/env python3
"""SGLang scheduler-log time split: per-DP-rank prefill/decode stats inside a time window.

Usage: sgl_log_ts.py --log server.log [--log2 ...] --date 2026-11-25 --t0 01:23:34 --t1 01:44:14 --label X --out-json f.json [--out-csv per_minute.csv]
Reads only real 'Prefill batch,' / 'Decode batch,' lines (server_args lines are ignored).
Derived (not logged) quantity: decode step time est = running * accept_len / gen_throughput (per 40-step log interval).
"""
import argparse, collections, json, re, statistics as st

TS = re.compile(r"^\[(\d{4}-\d\d-\d\d) (\d\d:\d\d:\d\d) (DP\d+)")
KV = re.compile(r"(#?[A-Za-z_][A-Za-z0-9_ ()/-]*?): ([-0-9.]+|True|False)")


def parse(line):
    d = {}
    for k, v in KV.findall(line.split("] ", 1)[1]):
        k = k.strip()
        try:
            d[k] = float(v)
        except ValueError:
            d[k] = v
    return d


def pct(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def summ(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return {"n": len(xs), "mean": round(st.mean(xs), 3), "p50": pct(xs, .5), "p90": pct(xs, .9), "max": max(xs)}


def tsec(t):
    h, m, s = map(int, t.split(":"))
    return h * 3600 + m * 60 + s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", action="append", required=True)
    ap.add_argument("--date", required=True)
    ap.add_argument("--t0", required=True)
    ap.add_argument("--t1", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-csv")
    a = ap.parse_args()
    t0, t1 = tsec(a.t0), tsec(a.t1)
    if t1 < t0:
        t1 += 86400
    win = t1 - t0
    P = collections.defaultdict(list)
    D = collections.defaultdict(list)
    for path in a.log:
        for line in open(path, errors="replace"):
            if "Prefill batch," not in line and "Decode batch," not in line:
                continue
            m = TS.match(line)
            if not m or m.group(1) != a.date:
                continue
            t = tsec(m.group(2))
            if t < t0 - 3600:
                t += 86400
            if not (t0 <= t <= t1):
                continue
            d = parse(line)
            d["_t"] = t
            (P if "Prefill batch," in line else D)[m.group(3)].append(d)
    out = {"label": a.label, "window_s": win, "t0": a.t0, "t1": a.t1, "prefill": {}, "decode": {}}
    for r, rows in sorted(P.items()):
        new = sum(x.get("#new-token", 0) for x in rows)
        cached = sum(x.get("#cached-token", 0) for x in rows)
        secs = {x["_t"] for x in rows}
        out["prefill"][r] = {
            "batches": len(rows),
            "new_seq": sum(x.get("#new-seq", 0) for x in rows),
            "uncached_tokens": new,
            "cached_tokens": cached,
            "uncached_tok_per_s": round(new / win, 1),
            "cached_tok_per_s": round(cached / win, 1),
            "batch_cache_hit": round(cached / (new + cached), 4) if new + cached else None,
            "new_tokens_per_batch": summ([x.get("#new-token") for x in rows]),
            "seconds_with_a_batch_frac": round(len(secs) / (win + 1), 3),
            "queue_req": summ([x.get("#queue-req") for x in rows]),
            "pending_token": summ([x.get("#pending-token") for x in rows]),
            "bootstrap_req": summ([x.get("#bootstrap-req") for x in rows]),
            "inflight_req": summ([x.get("#inflight-req") for x in rows]),
            "running_req": summ([x.get("#running-req") for x in rows]),
            "logged_input_tput": summ([x.get("input throughput (token/s)") for x in rows]),
        }
    for r, rows in sorted(D.items()):
        step = []
        for x in rows:
            g, n, al = x.get("gen throughput (token/s)"), x.get("#running-req"), x.get("accept len")
            if g and n and al and g > 0 and n >= 1:
                step.append(1000.0 * n * al / g)
        out["decode"][r] = {
            "log_lines": len(rows),
            "running_req": summ([x.get("#running-req") for x in rows]),
            "transfer_req": summ([x.get("#transfer-req") for x in rows]),
            "prealloc_req": summ([x.get("#prealloc-req") for x in rows]),
            "retracted_req": summ([x.get("#retracted-req") for x in rows]),
            "queue_req": summ([x.get("#queue-req") for x in rows]),
            "gen_tput_tok_s": summ([x.get("gen throughput (token/s)") for x in rows]),
            "accept_len": summ([x.get("accept len") for x in rows]),
            "full_token_usage": summ([x.get("full token usage") for x in rows]),
            "step_ms_est": summ(step),
        }
    json.dump(out, open(a.out_json, "w"), indent=1)
    if a.out_csv:
        buck = collections.defaultdict(lambda: collections.defaultdict(list))
        for side, src in (("P", P), ("D", D)):
            for r, rows in src.items():
                for x in rows:
                    b = (x["_t"] - t0) // 60
                    for k in ("#queue-req", "#inflight-req", "#new-token", "#running-req", "#transfer-req", "#prealloc-req", "gen throughput (token/s)"):
                        if k in x:
                            buck[b][f"{side}.{r}.{k}"].append(x[k])
        keys = sorted({k for b in buck.values() for k in b})
        with open(a.out_csv, "w") as f:
            f.write("minute," + ",".join(keys) + "\n")
            for b in sorted(buck):
                vals = []
                for k in keys:
                    v = buck[b].get(k)
                    if not v:
                        vals.append("")
                    elif k.endswith("#new-token"):
                        vals.append(f"{sum(v)/60:.0f}")  # uncached tok/s in this minute
                    else:
                        vals.append(f"{st.mean(v):.2f}")
                f.write(f"{b}," + ",".join(vals) + "\n")
    # compact print
    for r, v in out["prefill"].items():
        print(a.label, "P", r, "uncached tok/s", v["uncached_tok_per_s"], "cached tok/s", v["cached_tok_per_s"], "hit", v["batch_cache_hit"],
              "batches", v["batches"], "new/batch", v["new_tokens_per_batch"] and v["new_tokens_per_batch"]["mean"],
              "busy-s frac", v["seconds_with_a_batch_frac"], "queue", v["queue_req"] and v["queue_req"]["mean"], "inflight", v["inflight_req"] and v["inflight_req"]["mean"],
              "running", v["running_req"] and v["running_req"]["mean"])
    for r, v in out["decode"].items():
        print(a.label, "D", r, "running", v["running_req"], "transfer", v["transfer_req"] and v["transfer_req"]["mean"], "prealloc", v["prealloc_req"] and v["prealloc_req"]["mean"],
              "queue", v["queue_req"] and v["queue_req"]["mean"], "gen tok/s", v["gen_tput_tok_s"] and v["gen_tput_tok_s"]["mean"], "AL", v["accept_len"] and v["accept_len"]["mean"],
              "step_ms_est", v["step_ms_est"])


if __name__ == "__main__":
    main()
