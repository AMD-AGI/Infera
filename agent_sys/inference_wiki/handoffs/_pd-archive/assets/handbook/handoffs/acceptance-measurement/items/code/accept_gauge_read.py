#!/usr/bin/env python3
# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
"""accept_gauge_read.py <metrics-before.txt> <metrics-after.txt> [--bar 2.0]

Reads two scrapes of a decode server's Prometheus /metrics (one before the load, one taken
WHILE the load is running or right after it), and reports sglang:spec_accept_length /
sglang:spec_accept_rate only for DP ranks whose gauge is non-zero AND changed between the two
scrapes. This is the filter used on GLM-5.2 (written here as one tool; the original runs did it
with grep + a short python verdict):

  * a rank that never served decode reports 0.0 (indistinguishable from "accepts nothing");
  * a rank that served earlier but is idle now keeps its LAST value (the gauge is a recent
    mean, it does not decay), so an unchanged value is not a fresh sample;
  * accept LENGTH (accepted drafts + bonus token per verify step) is not accept RATE
    (accepted drafts / proposed drafts); the bar is on length.

Caveat: a value that happens to be identical in both scrapes on a busy rank is dropped too;
if in doubt use mtp_sampler.sh (time series with verify_calls) instead.
"""

import re
import sys


def parse(path):
    acc, rate = {}, {}
    for line in open(path):
        m = re.match(r"sglang:spec_accept_(length|rate)\{([^}]*)\}\s+([\d.eE+-]+)", line)
        if not m:
            continue
        r = re.search(r'dp_rank="(\d+)"', m.group(2))
        key = r.group(1) if r else "0"
        (acc if m.group(1) == "length" else rate)[key] = float(m.group(3))
    return acc, rate


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    bar = float(sys.argv[sys.argv.index("--bar") + 1]) if "--bar" in sys.argv else 2.0
    acc0, _ = parse(sys.argv[1])
    acc1, rate1 = parse(sys.argv[2])
    active = {k: v for k, v in acc1.items() if v > 0 and acc0.get(k) != v}
    for k in sorted(acc1, key=int):
        tag = "active" if k in active else "IGNORED (zero or unchanged)"
        print(
            f"dp_rank {k}: accept_length {acc1[k]:.4f}  accept_rate {rate1.get(k, float('nan')):.4f}  {tag}"
        )
    if not active:
        print("no active rank: no measurement (send decode traffic and scrape again)")
        sys.exit(2)
    vals = list(active.values())
    mn, mean = min(vals), sum(vals) / len(vals)
    print(f"active ranks: {len(active)}/{len(acc1)}  min={mn:.4f}  mean={mean:.4f}")
    # This verdict is meaningful only with simulation OFF (SGLANG_SIMULATE_ACC_LEN absent from
    # the launch line). With simulation ON the gauge reports the forced value.
    print(f"{'PASS' if mn >= bar else 'FAIL'} (bar {bar} on min accept_length over active ranks)")


if __name__ == "__main__":
    main()
