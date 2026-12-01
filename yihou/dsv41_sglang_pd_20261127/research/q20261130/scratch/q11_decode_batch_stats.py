#!/usr/bin/env python3
"""q11: per-DP-rank 'Decode batch' stats from a SGLang PD decode server.log.

usage: q11_decode_batch_stats.py <d0/server.log> [<bench dir with aiperf_artifacts/profile_export.jsonl>]
Read-only. Prints #running-req / slot-occupancy (running+transfer) distribution and cuda graph True/False,
over the whole log and over the aiperf profiling window (UTC; log timestamps assumed UTC).
"""
import sys, re, json, datetime, collections, statistics, os, glob

PAT = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) DP(\d+) [^\]]*\] Decode batch.*?#running-req: (\d+),.*?"
                 r"#prealloc-req: (\d+), #transfer-req: (\d+), #retracted-req: (\d+), cuda graph: (True|False),"
                 r".*?#queue-req: (\d+)")

def pct(v, q):
    v = sorted(v)
    if not v:
        return None
    return v[min(len(v) - 1, int(q * (len(v) - 1) + 0.5))]

def window(bench):
    if not bench:
        return None
    fs = glob.glob(os.path.join(bench, "**", "profile_export.jsonl"), recursive=True)
    if not fs:
        return None
    s, e = [], []
    for line in open(fs[0]):
        try:
            r = json.loads(line)
        except Exception:
            continue
        m = r.get("metadata", r)
        ph = m.get("benchmark_phase")
        if ph not in (None, "profiling"):
            continue
        a, b = m.get("request_start_ns"), m.get("request_end_ns")
        if a and b:
            s.append(a); e.append(b)
    if not s:
        return None
    return (datetime.datetime.utcfromtimestamp(min(s) / 1e9), datetime.datetime.utcfromtimestamp(max(e) / 1e9), len(s))

def summarize(rows, title):
    print(f"--- {title}: {len(rows)} sampled lines")
    byr = collections.defaultdict(list)
    for r in rows:
        byr[r["dp"]].append(r)
    for dp in sorted(byr):
        rr = byr[dp]
        run = [x["run"] for x in rr]; occ = [x["run"] + x["tr"] for x in rr]
        tr = [x["tr"] for x in rr]; pre = [x["pre"] for x in rr]; q = [x["q"] for x in rr]
        f = [x for x in rr if not x["cg"]]
        print(f" DP{dp}: n={len(rr)} running p10/p50/p90/max={pct(run,.1)}/{pct(run,.5)}/{pct(run,.9)}/{max(run)} "
              f"mean={statistics.mean(run):.1f} | transfer p50/max={pct(tr,.5)}/{max(tr)} | running+transfer p50/p90/max="
              f"{pct(occ,.5)}/{pct(occ,.9)}/{max(occ)} | prealloc p50/max={pct(pre,.5)}/{max(pre)} | queue max={max(q)} "
              f"| cuda graph False={len(f)} (running at False: {sorted(set(x['run'] for x in f))[:12]})")
    # approximate cross-rank max per second (graph key under DPA = max per-rank request count)
    sec = collections.defaultdict(dict)
    for r in rows:
        sec[r["t"]][r["dp"]] = r["run"]
    mx = [max(d.values()) for d in sec.values() if len(d) == len(byr)]
    if mx:
        print(f" per-second max-over-ranks running (seconds with all ranks sampled n={len(mx)}): p50/p90/p99/max="
              f"{pct(mx,.5)}/{pct(mx,.9)}/{pct(mx,.99)}/{max(mx)}; >256: {sum(1 for x in mx if x>256)}, >320: {sum(1 for x in mx if x>320)}")
    hist = collections.Counter(min(x["run"] // 32 * 32, 512) for x in rows)
    print(" running-req histogram (bin=32, all ranks):", dict(sorted(hist.items())))

def main():
    log = sys.argv[1]; bench = sys.argv[2] if len(sys.argv) > 2 else None
    rows = []
    for line in open(log, errors="replace"):
        if "Decode batch" not in line:
            continue
        m = PAT.search(line)
        if not m:
            continue
        rows.append(dict(t=datetime.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"), dp=int(m.group(2)),
                         run=int(m.group(3)), pre=int(m.group(4)), tr=int(m.group(5)), ret=int(m.group(6)),
                         cg=m.group(7) == "True", q=int(m.group(8))))
    print("log:", log)
    if rows:
        print("log Decode-batch time range:", rows[0]["t"], "->", rows[-1]["t"])
    summarize(rows, "whole log")
    w = window(bench)
    if w:
        print("aiperf profiling window (UTC):", w[0], "->", w[1], "requests", w[2])
        summarize([r for r in rows if w[0] <= r["t"] <= w[1]], "profiling window")

main()
