#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""dtr_evfree.py <run_dir> [<run_dir> ...] (campaign readout tool, 2026-12-23; v2 adds the eviction share): decode token rate (dtr) of a FAST run, whole
window and eviction-free. CPU only, reads only the run's server metrics export and its KFD eviction series.

dtr       = sglang:realtime_tokens{mode=decode} stats.rate (the number reported so far; x108 = the score scale used in notes).
dtr_evfree = sum of that series' 1 s timeslice totals over the slices that overlap no KFD eviction window, divided by the
             number of those slices. Eviction windows: (t_i - 2 s, t_i + 1 s] for every line i of
             <run_dir>/kfd_evict_1hz.csv whose evicted_ms exceeds the previous line's. No csv: every slice is kept (said so).
Prints one line per run and, for two runs, B vs A in percent; --json writes the numbers.
"""
import csv, glob, json, os, sys


def windows(path):
    """(windows, evicted_ms): the eviction windows and the series' total evicted_ms increase."""
    if not os.path.exists(path):
        return None, 0
    rows = [(int(r["epoch_s"]), int(r["evicted_ms"])) for r in csv.DictReader(open(path))]
    out, inc = [], 0
    for (t0, e0), (t1, e1) in zip(rows, rows[1:]):
        if e1 > e0:
            out.append((t1 - 2.0, t1 + 1.0))
            inc += e1 - e0
    return out, inc


def one(rd):
    f = sorted(glob.glob(os.path.join(rd, "agentx_fast_c*/aiperf_artifacts/server_metrics_export.json")))
    f = [x for x in f if "/agentx_fast_c288/" not in x or len(f) == 1]
    if not f:
        raise SystemExit(f"{rd}: no server_metrics_export.json")
    f = f[0]
    d = json.load(open(f))
    s = [x for x in d["metrics"]["sglang:realtime_tokens"]["series"] if x["labels"].get("mode") == "decode"][0]
    sl = s["timeslices"]
    # DTR_CSV_DIR=<dir>: the series is <dir>/<run>.kfd_evict_1hz.csv, else <run_dir>/kfd_evict_1hz.csv
    cdir = os.environ.get("DTR_CSV_DIR")
    run = os.path.basename(rd.rstrip("/"))
    wins, inc = windows(os.path.join(cdir, run + ".kfd_evict_1hz.csv") if cdir else os.path.join(rd, "kfd_evict_1hz.csv"))
    keep = []
    for t in sl:
        a, b = t["start_ns"] / 1e9, t["end_ns"] / 1e9
        if wins and any(a < w1 and b > w0 for w0, w1 in wins):
            continue
        keep.append(t["total"])
    r = {
        "run": os.path.basename(rd.rstrip("/")),
        "dtr": s["stats"]["rate"],
        "dtr_slices_mean": sum(t["total"] for t in sl) / len(sl),
        "dtr_evfree": sum(keep) / len(keep) if keep else float("nan"),
        "slices": len(sl),
        "slices_kept": len(keep),
        "eviction_series": wins is not None,
        "eviction_windows": len(wins or []),
        # campaign eviction share: every increment of the series (from the AgentX start, warmup included)
        # over the scored 1 s slices; count the scored interval instead (Watch out 10 of the record)
        "evicted_ms": inc,
        "eviction_share_pct": round(100.0 * inc / 1e3 / len(sl), 3),
    }
    return r


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    res = [one(a) for a in args]
    for r in res:
        print(
            f"{r['run']}: dtr {r['dtr']:.1f} (x108 {108 * r['dtr']:.0f}); slice mean {r['dtr_slices_mean']:.1f}; "
            f"dtr_evfree {r['dtr_evfree']:.1f} (x108 {108 * r['dtr_evfree']:.0f}) over {r['slices_kept']}/{r['slices']} slices; "
            f"eviction series {r['eviction_series']} ({r['eviction_windows']} windows, {r['evicted_ms']} ms, share {r['eviction_share_pct']} %)"
        )
    if len(res) == 2:
        a, b = res
        print(
            f"B vs A: dtr {100 * (b['dtr'] / a['dtr'] - 1):+.2f} %, dtr_evfree {100 * (b['dtr_evfree'] / a['dtr_evfree'] - 1):+.2f} %"
        )
    if "--json" in sys.argv:
        print(json.dumps(res))


if __name__ == "__main__":
    main()
