#!/usr/bin/env python3
"""q12 queue-time report helper (SGLang PD, sglang 6be0d75ae). Stdlib only, streams every file.

Usage:
  q12qt.py batch   <p_server.log> <d_server.log> <profile_export.jsonl> [bin_s=120]
      'Prefill batch' / 'Decode batch' counters per 2-min bin: per-rank mean, sum over DP ranks, line counts, client phase.
  q12qt.py hist    <server_metrics_export.csv> [<gauges.txt> <profile_export.jsonl>]
      Histogram section of the aiperf CSV (profiling window): per (endpoint, metric, stage) sum of counts/sums/buckets over
      DP ranks -> n, mean, p50/p90/p99 (linear interpolation inside buckets, Prometheus histogram_quantile style).
      With gauges.txt: own deltas of the histograms present in gauges.txt over the client profiling window (cross-check).
  q12qt.py little  <gauges.txt> <profile_export.jsonl> <P port> <D port>
      Little's-law residence = mean over 5 s scrapes of (sum over DP ranks of gauge) / lambda, profiling window.
  q12qt.py client  <profile_export.jsonl>
      Client phases, lambda, TTFT / latency distribution (profiling, not cancelled).
  q12qt.py reqs    <p_server.log (--log-requests json)> <profile_export.jsonl>
      Per-request P stage times from request.finished meta_info, profiling window by P receive time; ISL join to the client
      (unique prompt length + automatic offset, as isljoin.py) for the TTFT decomposition.
"""
import csv, json, re, sys, collections, math
from datetime import datetime, timezone

def q(v, p):
    v = sorted(v)
    if not v: return float("nan")
    k = (len(v) - 1) * p; f = math.floor(k); c = min(f + 1, len(v) - 1)
    return v[f] + (v[c] - v[f]) * (k - f)

def stats(v):
    v = [x for x in v if x is not None and math.isfinite(x)]
    if not v: return dict(n=0)
    return dict(n=len(v), mean=sum(v) / len(v), p50=q(v, .5), p90=q(v, .9), p99=q(v, .99), max=max(v))

def fmt(s, unit=1.0):
    if not s or s.get("n", 0) == 0: return "n=0"
    return "n=%d mean=%.3f p50=%.3f p90=%.3f p99=%.3f max=%.3f" % (
        s["n"], s["mean"] / unit, s["p50"] / unit, s["p90"] / unit, s["p99"] / unit, s["max"] / unit)

# ---------------- client ----------------
def load_client(path):
    rows = []
    for line in open(path):
        d = json.loads(line); md, m = d["metadata"], d.get("metrics", {})
        g = lambda k: (m.get(k) or {}).get("value")
        rows.append(dict(phase=md.get("benchmark_phase"), canc=md.get("was_cancelled"), s=md["request_start_ns"] / 1e9,
                         e=(md.get("request_end_ns") or 0) / 1e9, ttft=(g("time_to_first_token") or float("nan")) / 1e3,
                         lat=(g("request_latency") or float("nan")) / 1e3, isl=g("input_sequence_length"),
                         osl=g("output_sequence_length"), conv=md.get("conversation_id"), turn=md.get("turn_index", 0)))
    ph = {}
    for p in ("warmup", "profiling"):
        r = [x for x in rows if x["phase"] == p]
        if r: ph[p] = (min(x["s"] for x in r), max(x["e"] for x in r), len(r))
    return rows, ph

def cmd_client(path):
    rows, ph = load_client(path)
    for p, (a, b, n) in ph.items():
        print(f"phase {p}: {datetime.fromtimestamp(a, timezone.utc):%H:%M:%S}..{datetime.fromtimestamp(b, timezone.utc):%H:%M:%S} UTC"
              f" dur {b - a:.1f}s n={n}")
    a, b, _ = ph["profiling"]
    pr = [x for x in rows if x["phase"] == "profiling" and not x["canc"]]
    lam = len(pr) / (b - a)
    print(f"profiling ok requests {len(pr)} lambda {lam:.3f} req/s")
    print("client TTFT s:", fmt(stats([x["ttft"] for x in pr])))
    print("client latency s:", fmt(stats([x["lat"] for x in pr])))
    print("client OSL:", fmt(stats([x["osl"] or 0 for x in pr])), " ISL:", fmt(stats([x["isl"] or 0 for x in pr])))
    print("client decode part (latency-TTFT) s:", fmt(stats([x["lat"] - x["ttft"] for x in pr])))
    return ph, lam

# ---------------- batch lines ----------------
LRE = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) DP(\d+)[^\]]*\] (Prefill|Decode) batch, (.*)$")
KV = re.compile(r"(#?[A-Za-z_][\w \-/()]*?): ([-\d.]+|True|False)")
PF = ["#new-seq", "#new-token", "#cached-token", "#running-req", "#queue-req", "#pending-token", "#bootstrap-req",
      "#inflight-req", "#optimistic-req", "full token usage"]
DF = ["#running-req", "#prealloc-req", "#transfer-req", "#retracted-req", "#queue-req", "full token usage",
      "pre-allocated usage", "gen throughput (token/s)", "accept len"]

def parse_batch(path, kind):
    out = []
    for line in open(path, errors="replace"):
        if kind + " batch" not in line: continue
        m = LRE.match(line.rstrip("\n"))
        if not m or m.group(3) != kind: continue
        t = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
        kv = {k.strip(): v for k, v in KV.findall(m.group(4))}
        out.append((t, int(m.group(2)), {k: float(v) for k, v in kv.items() if v not in ("True", "False")}))
    return out

def cmd_batch(plog, dlog, prof, bin_s=120):
    rows, ph = load_client(prof)
    t0 = ph["warmup"][0] if "warmup" in ph else ph["profiling"][0]
    def label(a, b):
        tags = [p for p, (x, y, _) in ph.items() if x < b and y > a]
        full = [p for p, (x, y, _) in ph.items() if x <= a and y >= b]
        return (full[0] if full else "/".join(tags) + "(part)") if tags else "-"
    for kind, path, fields in (("Prefill", plog, PF), ("Decode", dlog, DF)):
        L = parse_batch(path, kind)
        print(f"\n## {kind} batch lines: {len(L)} ({path.split('/runs/')[-1]})")
        b = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
        for t, r, kv in L:
            k = int((t - t0) // bin_s)
            for f in fields:
                if f in kv: b[k][r][f].append(kv[f])
        hdr = ["bin(min)", "phase", "lines/rank"] + [f"{f} sum" for f in fields if f not in ("full token usage", "pre-allocated usage", "accept len")] + \
              [f"{f} rankmean" for f in fields]
        print("| " + " | ".join(hdr) + " |"); print("|" + "---|" * len(hdr))
        for k in sorted(b):
            ranks = sorted(b[k]); a = t0 + k * bin_s
            n = [len(b[k][r][fields[0]]) for r in ranks]
            sums, means = [], []
            for f in fields:
                per = [sum(b[k][r][f]) / len(b[k][r][f]) for r in ranks if b[k][r][f]]
                if f not in ("full token usage", "pre-allocated usage", "accept len"): sums.append("%.1f" % sum(per))
                means.append("%.2f" % (sum(per) / len(per)) if per else "-")
            print(f"| {k * bin_s / 60:.0f}-{(k + 1) * bin_s / 60:.0f} | {label(a, a + bin_s)} | {'/'.join(map(str, n))} | " +
                  " | ".join(sums + means) + " |")
        # profiling-window summary per rank: line mean, p90, max, fraction>0
        a, z, _ = ph["profiling"]
        print(f"\n{kind} profiling-window per-rank line stats (mean / p90 / max / frac>0):")
        for f in fields:
            parts = []
            for r in sorted({r for _, r, _ in L}):
                v = [kv[f] for t, rr, kv in L if rr == r and a <= t <= z and f in kv]
                if v: parts.append("DP%d %.2f/%.0f/%.0f/%.2f" % (r, sum(v) / len(v), q(v, .9), max(v), sum(x > 0 for x in v) / len(v)))
            print(f"  {f}: " + "  ".join(parts))
        # sampling-rate note: lines per rank per minute in profiling
        for r in sorted({r for _, r, _ in L}):
            c = sum(1 for t, rr, _ in L if rr == r and a <= t <= z)
            print(f"  DP{r}: {c} lines in profiling window = {c / ((z - a) / 60):.1f}/min")

# ---------------- histograms ----------------
def hq(bounds, cum, p):
    """bounds ascending finite upper bounds, cum cumulative counts incl. +Inf last."""
    tot = cum[-1]
    if tot <= 0: return float("nan"), ""
    rank = p * tot; prev_b, prev_c = 0.0, 0.0
    for b, c in zip(bounds + [math.inf], cum):
        if c >= rank:
            if b == math.inf: return prev_b, ">="
            if c == prev_c: return b, ""
            return prev_b + (b - prev_b) * (rank - prev_c) / (c - prev_c), ""
        prev_b, prev_c = b, c
    return prev_b, ">="

def read_csv_hist(path):
    H = collections.OrderedDict(); hdr = None
    with open(path, newline="") as fh:
        for row in csv.reader(fh):
            if not row or row[0].startswith("#"): continue
            if row[0] == "Endpoint":
                hdr = row; continue
            if hdr is None or "count" not in hdr or len(row) < len(hdr) or row[1] != "histogram": continue
            d = dict(zip(hdr, row))
            key = (d["Endpoint"].split(":")[-1], d["Metric"], d.get("stage", ""))
            bk = [x.split("=") for x in d["buckets"].split(";") if "=" in x]
            bounds = [float(a) for a, _ in bk if a != "+Inf"]; cnt = [float(c) for _, c in bk]
            e = H.setdefault(key, dict(n=0.0, s=0.0, bounds=bounds, cum=[0.0] * len(cnt), ranks=0))
            e["n"] += float(d["count"] or 0); e["s"] += float(d["sum"] or 0); e["ranks"] += 1
            if len(cnt) == len(e["cum"]): e["cum"] = [x + y for x, y in zip(e["cum"], cnt)]
    return H

def print_hist(H, title):
    print(f"\n## {title}")
    print("| port | metric | stage | ranks | n | mean | p50 | p90 | p99 | bucket top |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for (port, met, stg), e in H.items():
        if e["n"] <= 0: continue
        qs = [hq(e["bounds"], e["cum"], p) for p in (.5, .9, .99)]
        print(f"| {port} | {met} | {stg} | {e['ranks']} | {e['n']:.0f} | {e['s'] / e['n']:.4g} | " +
              " | ".join(f"{s}{v:.4g}" for v, s in qs) + f" | {e['bounds'][-1]:g} |")

GRE = re.compile(r'^(\d+) (\d+) ([\w:]+)\{([^}]*)\} (\S+)$')
def gauges_hist_delta(gpath, a, z):
    """Own histogram deltas from gauges.txt between the last scrape <= a and the last scrape <= z."""
    snaps = collections.defaultdict(dict)   # (port, base, lbl-without-le) -> {ts: {le or '_sum'/'_count': v}}
    for line in open(gpath):
        if "_bucket{" not in line and "_sum{" not in line and "_count{" not in line: continue
        m = GRE.match(line.strip())
        if not m: continue
        ts, port, name, lbl, v = int(m.group(1)), m.group(2), m.group(3), m.group(4), float(m.group(5))
        labels = dict(x.split("=", 1) for x in re.findall(r'\w+="[^"]*"', lbl))
        le = labels.pop("le", None)
        for suf in ("_bucket", "_sum", "_count"):
            if name.endswith(suf): base = name[: -len(suf)]; part = le.strip('"') if suf == "_bucket" else suf; break
        k = (port, base, labels.get("dp_rank", ""), labels.get("stage", ""))
        snaps[k].setdefault(ts, {})[part] = v
    agg = {}
    for (port, base, dp, stg), byts in snaps.items():
        tss = sorted(byts)
        ta = max([t for t in tss if t <= a] or [tss[0]]); tz = max([t for t in tss if t <= z] or [tss[-1]])
        A, Z = byts[ta], byts[tz]
        e = agg.setdefault((port, base, stg), dict(n=0.0, s=0.0, b=collections.Counter(), ranks=0, span=(ta, tz)))
        e["n"] += Z.get("_count", 0) - A.get("_count", 0); e["s"] += Z.get("_sum", 0) - A.get("_sum", 0); e["ranks"] += 1
        for le, v in Z.items():
            if le.startswith("_"): continue
            e["b"][le] += v - A.get(le, 0)
    print("\n## own deltas from gauges.txt (5 s scrapes) over the client profiling window")
    print("| port | metric | stage | ranks | n | mean | p50 | p90 | p99 | scrape span s |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for (port, base, stg), e in sorted(agg.items()):
        if e["n"] <= 0: continue
        les = sorted((float(k) if k != "+Inf" else math.inf, v) for k, v in e["b"].items())
        bounds = [x for x, _ in les if x != math.inf]; cum = [v for _, v in les]
        qs = [hq(bounds, cum, p) for p in (.5, .9, .99)]
        print(f"| {port} | {base} | {stg} | {e['ranks']} | {e['n']:.0f} | {e['s'] / e['n']:.4g} | " +
              " | ".join(f"{s}{v:.4g}" for v, s in qs) + f" | {e['span'][1] - e['span'][0]} |")

def cmd_hist(csvp, gpath=None, prof=None):
    print_hist(read_csv_hist(csvp), f"aiperf server_metrics_export.csv histograms, summed over DP ranks ({csvp.split('/runs/')[-1]})")
    if gpath:
        _, ph = load_client(prof); a, z, _ = ph["profiling"]
        gauges_hist_delta(gpath, a, z)

# ---------------- Little's law ----------------
GG = ["num_queue_reqs", "num_prefill_bootstrap_queue_reqs", "num_running_reqs", "num_prefill_inflight_queue_reqs",
      "num_decode_prealloc_queue_reqs", "num_decode_transfer_queue_reqs", "num_retracted_reqs"]
def cmd_little(gpath, prof, pp, dp):
    rows, ph = load_client(prof); a, z, _ = ph["profiling"]
    lam = sum(1 for x in rows if x["phase"] == "profiling" and not x["canc"]) / (z - a)
    tot = collections.defaultdict(lambda: collections.defaultdict(float))
    for line in open(gpath):
        p = line.split()
        if len(p) < 4 or p[1] not in (pp, dp): continue
        name = p[2].split("{")[0].replace("sglang:", "")
        if name not in GG: continue
        ts = int(p[0])
        if not (a <= ts <= z): continue
        tot[(p[1], name)][ts] += float(p[3])
    print(f"\n## Little's law residence, profiling window {z - a:.0f}s, lambda {lam:.3f} req/s (client ok requests / duration)")
    print("| port | gauge (sum over DP ranks) | scrapes | mean | p90 | max | residence s = mean/lambda |")
    print("|---|---|---|---|---|---|---|")
    for (port, name), d in sorted(tot.items()):
        v = list(d.values())
        print(f"| {port} | {name} | {len(v)} | {sum(v) / len(v):.1f} | {q(v, .9):.0f} | {max(v):.0f} | {sum(v) / len(v) / lam:.2f} |")

# ---------------- per-request (r22) ----------------
def cmd_reqs(plog, prof):
    rows, ph = load_client(prof); a, z, _ = ph["profiling"]
    R = []
    for line in open(plog, errors="replace"):
        if '"request.finished"' not in line: continue
        i = line.find('{"timestamp"')
        try: ev = json.loads(line[i:])
        except Exception: continue
        mi = ev.get("out", {}).get("meta_info", {})
        need = ("request_received_ts", "forward_entry_time", "prefill_finished_time", "queue_time", "request_finished_ts")
        if any(mi.get(k) is None for k in need): continue
        recv, fe, pf, qt, fin = (float(mi[k]) for k in need)
        R.append(dict(recv=recv, pre=fe - recv - qt, wait=qt, fwd=pf - fe, after=fin - pf, tot=fin - recv,
                      disp=(mi.get("api_server_dispatch_finish_ts") or recv) - recv, ftl=mi.get("first_token_latency"),
                      p=int(mi.get("prompt_tokens") or 0), c=int(mi.get("cached_tokens") or 0), dp=mi.get("dp_rank"),
                      retr=mi.get("num_retractions"), fin=fin))
    W = [r for r in R if a <= r["recv"] <= z]
    print(f"\n## P per-request stage times from --log-requests json ({len(R)} finished, {len(W)} received in profiling window)")
    print("stage (seconds) | definition (meta_info, sglang 6be0d75ae) | n | mean | p50 | p90 | p99 | max")
    defs = [("disp", "api_server_dispatch_finish_ts - request_received_ts (tokenize + send to scheduler)"),
            ("pre", "forward_entry_time - request_received_ts - queue_time (dispatch + DPC + bootstrap queue)"),
            ("wait", "queue_time (waiting queue, first-forward wait)"),
            ("fwd", "prefill_finished_time - forward_entry_time (all chunks incl. inter-chunk gaps)"),
            ("after", "request_finished_ts - prefill_finished_time (KV send until Success polled + output path)"),
            ("tot", "request_finished_ts - request_received_ts")]
    for k, d in defs:
        s = stats([r[k] for r in W])
        print(f"| {k} | {d} | {s['n']} | {s['mean']:.3f} | {s['p50']:.3f} | {s['p90']:.3f} | {s['p99']:.3f} | {s['max']:.3f} |")
    print("retractions>0:", sum(1 for r in W if (r["retr"] or 0) > 0))
    # ISL join (unique prompt length, auto offset)
    P = collections.defaultdict(list)
    for r in R: P[r["p"]].append(r)
    cl = [x for x in rows if x["isl"]]
    cnt = collections.Counter()
    for x in cl[:3000]:
        for off in range(-64, 65):
            if len(P.get(int(x["isl"]) + off, ())) == 1: cnt[off] += 1
    off = cnt.most_common(1)[0][0] if cnt else 0
    J = []
    for x in cl:
        if x["phase"] != "profiling" or x["canc"]: continue
        e = P.get(int(x["isl"]) + off)
        if e and len(e) == 1: J.append((x, e[0]))
    print(f"\nISL join: offset {off} (votes {cnt.most_common(3)}), joined profiling requests {len(J)} of "
          f"{sum(1 for x in cl if x['phase'] == 'profiling' and not x['canc'])}")
    comp = dict(
        router_to_P=[r["recv"] - x["s"] for x, r in J],
        P_pre=[r["pre"] for x, r in J], P_wait=[r["wait"] for x, r in J], P_fwd=[r["fwd"] for x, r in J],
        P_after=[r["after"] for x, r in J],
        after_P_to_client_first_token=[(x["s"] + x["ttft"]) - r["fin"] for x, r in J],
        client_ttft=[x["ttft"] for x, r in J])
    print("TTFT decomposition (joined profiling requests), seconds:")
    for k, v in comp.items(): print(f"  {k}: {fmt(stats(v))}")

if __name__ == "__main__":
    c, args = sys.argv[1], sys.argv[2:]
    if c == "batch": cmd_batch(args[0], args[1], args[2], int(args[3]) if len(args) > 3 else 120)
    elif c == "hist": cmd_hist(*args)
    elif c == "little": cmd_little(*args)
    elif c == "client": cmd_client(*args)
    elif c == "reqs": cmd_reqs(*args)
    else: print(__doc__)
