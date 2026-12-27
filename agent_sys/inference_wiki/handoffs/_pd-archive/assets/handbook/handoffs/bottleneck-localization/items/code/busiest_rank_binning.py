#!/usr/bin/env python3
# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
"""Matched-load decode cost: token-weighted per-token latency binned by the BUSIEST DP rank's running requests.

Usage: busiest_rank_binning.py --ref REF1.tsv [REF2.tsv ...] --cand CAND1.tsv [CAND2.tsv ...] [--ranks 4]
Inputs: decode-leg TSVs from metrics_sampler.py (5-s samples; columns ts, leg, dp_rank, metric, value).
Per sample: latency proxy = sum(running) / sum(gen_throughput) (ms per token, token-weighted); bucket by max(running)
over DP ranks. The pooled REF per-bucket curve is applied to each run's own token distribution over buckets; the
residual (actual - predicted) is the per-token cost difference at matched load. On GLM-5.2 the proxy agreed with
client ITL within ~0.2 ms and the same-node replicate residuals were -0.17..+0.13 ms (noise floor).
Binning by TOTAL running instead of the busiest rank left a spurious 1.6-2.0 ms/step residual (DP attention steps in
lockstep with padding to the busiest rank; lockstep itself not verified in code).
Generalized from the original analysis script (which hard-coded the reference run prefix); logic unchanged.
"""

import argparse
import collections
import statistics as st

B = [(0, 3), (3, 5), (5, 7), (7, 9), (9, 12), (12, 16), (16, 25)]


def load(path, ranks):
    d = collections.defaultdict(dict)
    for ln in open(path):
        t, leg, r, m, v = ln.rstrip("\n").split("\t")
        if r == "-":
            continue
        try:
            d[round(float(t))][(int(r), m)] = float(v)
        except ValueError:
            continue
    ts = sorted(d)
    act = [t for t in ts if sum(d[t].get((r, "num_running_reqs"), 0) for r in range(ranks)) > 0]
    t0, t1 = act[0], act[-1]
    rows = []
    for t in ts:
        if t < t0 + 600 or t > t1 - 120:  # skip first 10 min of activity, last 2 min
            continue
        x = d[t]
        try:
            run = [x[(r, "num_running_reqs")] for r in range(ranks)]
            gen = [x[(r, "gen_throughput")] for r in range(ranks)]
        except KeyError:
            continue
        if sum(gen) <= 0:
            continue
        rows.append((t, run, gen))
    return rows


def bucket(m):
    for i, (a, c) in enumerate(B):
        if a <= m < c:
            return i
    return len(B) - 1


def bins_of(rows):
    bins = collections.defaultdict(lambda: [0.0, 0.0])
    for _, r, g in rows:
        k = bucket(max(r))
        bins[k][0] += sum(r)
        bins[k][1] += sum(g)
    return bins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", nargs="+", required=True)
    ap.add_argument("--cand", nargs="+", required=True)
    ap.add_argument("--ranks", type=int, default=4)
    a = ap.parse_args()
    res = {}
    for f in a.ref + a.cand:
        rows = load(f, a.ranks)
        W = sum(sum(g) for _, _, g in rows)
        lat = sum(sum(r) for _, r, _ in rows) / W * 1000
        tot = st.mean(sum(r) for _, r, _ in rows)
        mx = st.mean(max(r) for _, r, _ in rows)
        bins = bins_of(rows)
        res[f] = bins
        print(
            f"{f}: n={len(rows)} tokwLat={lat:.2f}ms meanTotRun={tot:.1f} meanBusiestRankRun={mx:.2f} | "
            + " ".join(
                f"{B[k]}:{bins[k][0] / bins[k][1] * 1000:.1f}({bins[k][1] / W * 100:.0f}%)"
                for k in sorted(bins)
            )
        )
    pool = collections.defaultdict(lambda: [0.0, 0.0])
    for f in a.ref:
        for k, v in res[f].items():
            pool[k][0] += v[0]
            pool[k][1] += v[1]
    for f, bins in res.items():
        W = sum(v[1] for v in bins.values())
        act = sum(v[0] for v in bins.values()) / W * 1000
        pred = (
            sum(v[1] / W * pool[k][0] / pool[k][1] for k, v in bins.items() if pool[k][1] > 0)
            * 1000
        )
        print(
            f"{f}: actual {act:.2f} predicted(ref curve, busiest-rank bins) {pred:.2f} resid {act - pred:+.2f}"
        )


if __name__ == "__main__":
    main()
