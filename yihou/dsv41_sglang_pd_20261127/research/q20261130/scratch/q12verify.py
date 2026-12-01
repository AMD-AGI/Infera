#!/usr/bin/env python3
"""Independent re-derivation for q11/q12 verification (does not import q12qt.py).

usage: q12verify.py RUN_DIR BENCH_DIR
  RUN_DIR   = runs/<run>          (gauges.txt, p0/server.log, d0/server.log)
  BENCH_DIR = .../aiperf_artifacts (profile_export.jsonl, server_metrics_export.csv)
"""
import csv, json, re, sys, statistics as st
from collections import defaultdict
from datetime import datetime, timezone

run, bench = sys.argv[1], sys.argv[2]


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * q
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


# ---------- A. client window ----------
starts, ends, ttft, n_err, n_cancel = [], [], [], 0, 0
with open(f"{bench}/profile_export.jsonl") as f:
    for line in f:
        r = json.loads(line)
        m = r["metadata"]
        if m.get("benchmark_phase") != "profiling":
            continue
        if m.get("was_cancelled"):
            n_cancel += 1
            continue
        if r.get("error"):
            n_err += 1
            continue
        starts.append(m["request_start_ns"])
        ends.append(m["request_end_ns"])
        t = r["metrics"].get("time_to_first_token")
        if t:
            ttft.append(t["value"] / 1000.0)
t0, t1 = min(starts) / 1e9, max(ends) / 1e9
dur = t1 - t0
print(f"A client: ok={len(starts)} err={n_err} cancel={n_cancel} window "
      f"{datetime.fromtimestamp(t0, timezone.utc):%H:%M:%S}-{datetime.fromtimestamp(t1, timezone.utc):%H:%M:%S} "
      f"dur={dur:.1f}s lambda={len(starts)/dur:.3f}")
print(f"A client TTFT n={len(ttft)} mean={st.mean(ttft):.2f} p50={pct(ttft,.5):.2f} p90={pct(ttft,.9):.2f} p99={pct(ttft,.99):.1f}")

# ---------- B. histogram buckets from aiperf CSV (profiling-phase export) ----------
hist = defaultdict(lambda: [0, 0.0, defaultdict(float)])  # key -> count,sum,{le:cum}
hdr = None
with open(f"{bench}/server_metrics_export.csv") as f:
    for row in csv.reader(f):
        if not row or row[0].startswith("#"):
            continue
        if row[0] == "Endpoint":
            hdr = row
            continue
        if row[1] != "histogram":
            continue
        d = dict(zip(hdr, row))
        port = d["Endpoint"].split(":")[1]
        key = (port, d["Metric"].replace("sglang:", ""), d.get("stage", ""))
        h = hist[key]
        h[0] += int(float(d["count"] or 0))
        h[1] += float(d["sum"] or 0)
        for kv in (d.get("buckets") or "").split(";") if d.get("buckets") else []:
            le, c = kv.split("=")
            h[2][float("inf") if le == "+Inf" else float(le)] += float(c)


def hq(cum, n, q):
    target = q * n
    prev_le, prev_c = 0.0, 0.0
    for le in sorted(cum):
        c = cum[le]
        if c >= target:
            if le == float("inf"):
                return prev_le
            if c == prev_c:
                return le
            return prev_le + (le - prev_le) * (target - prev_c) / (c - prev_c)
        prev_le, prev_c = le, c
    return prev_le


want = [("6100", "queue_time_seconds", ""), ("6200", "queue_time_seconds", ""),
        ("6100", "per_stage_req_latency_seconds", "prefill_bootstrap"),
        ("6100", "per_stage_req_latency_seconds", "prefill_forward"),
        ("6100", "per_stage_req_latency_seconds", "prefill_transfer_kv_cache"),
        ("6200", "per_stage_req_latency_seconds", "decode_bootstrap"),
        ("6200", "per_stage_req_latency_seconds", "decode_transferred"),
        ("6200", "per_stage_req_latency_seconds", "decode_waiting"),
        ("6200", "time_to_first_token_seconds", ""),
        ("6100", "kv_transfer_latency_ms", "")]
for k in want:
    if k not in hist:
        print("B missing", k)
        continue
    n, s, cum = hist[k]
    print(f"B {k[0]} {k[1]} {k[2]}: n={n} mean={s/max(n,1):.4f} p50={hq(cum,n,.5):.4f} "
          f"p90={hq(cum,n,.9):.4f} p99={hq(cum,n,.99):.3f}")

# ---------- C. gauges.txt: Little's law + queue_time delta ----------
G = ["num_queue_reqs", "num_running_reqs", "num_prefill_bootstrap_queue_reqs",
     "num_prefill_inflight_queue_reqs", "num_decode_prealloc_queue_reqs",
     "num_decode_transfer_queue_reqs"]
gsum = defaultdict(float)  # (epoch,port,metric)->sum
qt = defaultdict(dict)     # (port) -> epoch -> (count,sum)
rx = re.compile(r"^(\d+) (\d+) sglang:([a-z_]+)\{([^}]*)\} (\S+)")
with open(f"{run}/gauges.txt") as f:
    for line in f:
        m = rx.match(line)
        if not m:
            continue
        ep, port, met, lab, val = int(m[1]), m[2], m[3], m[4], float(m[5])
        if met in G:
            gsum[(ep, port, met)] += val
        elif met in ("queue_time_seconds_count", "queue_time_seconds_sum"):
            c, s = qt[port].get(ep, (0.0, 0.0))
            qt[port][ep] = (c + val, s) if met.endswith("count") else (c, s + val)
eps = sorted({k[0] for k in gsum if t0 <= k[0] <= t1})
lam = len(starts) / dur
print(f"C scrapes in window: {len(eps)}")
for port in ("6100", "6200"):
    for met in G:
        xs = [gsum.get((e, port, met), 0.0) for e in eps]
        if not any(xs):
            if met.startswith("num_decode") and port == "6100":
                continue
            if met.startswith("num_prefill") and port == "6200":
                continue
        print(f"C {port} {met}: mean={st.mean(xs):.1f} p90={pct(xs,.9):.0f} max={max(xs):.0f} residence={st.mean(xs)/lam:.2f}s")
    e_in = sorted(e for e in qt[port] if t0 <= e <= t1)
    if e_in:
        a, b = qt[port][e_in[0]], qt[port][e_in[-1]]
        dn, ds = b[0] - a[0], b[1] - a[1]
        print(f"C {port} queue_time delta {e_in[0]}->{e_in[-1]}: n={dn:.0f} mean={ds/max(dn,1):.3f}s")

# ---------- D. server.log batch lines per DP rank in window ----------
lrx = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) (DP\d+)[^\]]*\] (Prefill|Decode) batch, (.*)$")
for side in ("p0", "d0"):
    per = defaultdict(lambda: defaultdict(list))
    with open(f"{run}/{side}/server.log", errors="replace") as f:
        for line in f:
            m = lrx.match(line)
            if not m:
                continue
            ts = datetime.strptime(m[1], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
            if not (t0 <= ts <= t1):
                continue
            for k, v in re.findall(r"(#[a-z-]+): ([0-9.]+)", m[4]):
                per[m[2]][k].append(float(v))
            per[m[2]]["_cg"].append(1.0 if "cuda graph: True" in m[4] else 0.0)
            if side == "d0":
                rr = re.search(r"#running-req: (\d+)", m[4]); tr = re.search(r"#transfer-req: (\d+)", m[4])
                per[m[2]]["_run+xfer"].append(float(rr[1]) + float(tr[1]))
    for dp in sorted(per):
        out = []
        for k in ("#running-req", "#queue-req", "#bootstrap-req", "#inflight-req", "#prealloc-req",
                  "#transfer-req", "#retracted-req", "_run+xfer", "_cg"):
            xs = per[dp].get(k)
            if xs:
                out.append(f"{k} {st.mean(xs):.2f}/{pct(xs,.5):.0f}/{pct(xs,.9):.0f}/{max(xs):.0f}")
        print(f"D {side} {dp} lines={len(per[dp]['_cg'])} mean/p50/p90/max: " + "; ".join(out))
