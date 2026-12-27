#!/usr/bin/env python3
# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
"""Harvest aiter BF16 (a16w16) GEMM fallback shapes from an engine log and write the tuner input csv.

aiter logs one line per (process, shape) that has no tuned row (aiter/tuned_gemm.py get_GEMM_A16W16_config):
  shape is M:.., N:.., K:.. dtype='..' otype='..' bias=.., scaleAB=.., bpreshuffle=.., not found tuned config in
  <merged csv>, will use default config! using <libtype> solution:<idx>
and, for fused MoE, "using 2stage default for (<gfx>, <cu_num>, token, model_dim, inter_dim, expert, topk, ...)".

Usage:
  python3 -I harvest_untuned.py LOG [LOG ...] --out DIR [--exclude TUNED.csv ...] [--prefix decode]
Writes DIR/<prefix>_bf16_untuned_gemm.csv (M,N,K,bias,dtype,outdtype,scaleAB,bpreshuffle) and
DIR/<prefix>_bf16_untuned_fmoe.csv, and prints per (N,K,otype,bpreshuffle) the M set and the fallback library.
--exclude drops shapes already present in earlier tuned csvs (keep only NEW shapes, e.g. after an MTP-width change).

Derived from the GLM-5.2 harvest scripts (mk_untuned + untuned_parse); the original fmoe regex hard-coded
('gfx950', 256); here gfx/cu_num are matched generically. The regexes follow the log format string of the aiter
version read (5ce8f6218); re-check it in your image (grep the raw line once) before trusting a zero count.
"""

import argparse
import collections
import csv
import os
import re

GEMM = re.compile(
    r"shape is M:(\d+), N:(\d+), K:(\d+) dtype='([^']+)' otype='([^']+)' bias=(\w+), scaleAB=(\w+), "
    r"bpreshuffle=(\w+), not found tuned config.*?using (\w+) solution:(-?\d+)"
)
FMOE = re.compile(
    r"using 2stage default for \('([^']+)', (\d+), (\d+), (\d+), (\d+), (\d+), (\d+), <ActivationType\.(\w+): \d+>, "
    r"'([^']+)', '([^']+)', '([^']+)', '([^']+)', (\w+), (\w+)\)"
)
COLS = ["M", "N", "K", "bias", "dtype", "outdtype", "scaleAB", "bpreshuffle"]
FMOE_COLS = [
    "token",
    "model_dim",
    "inter_dim",
    "expert",
    "topk",
    "act_type",
    "dtype",
    "q_dtype_a",
    "q_dtype_w",
    "q_type",
    "use_g1u1",
    "doweight_stage1",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--prefix", default="decode")
    a = ap.parse_args()

    gemm, fmoe = set(), set()
    lines = 0
    lib = collections.defaultdict(collections.Counter)
    for fn in a.logs:
        for line in open(fn, errors="ignore"):
            g = GEMM.search(line)
            if g:
                lines += 1
                M, N, K = int(g[1]), int(g[2]), int(g[3])
                row = (M, N, K, g[6], g[4], g[5], g[7], g[8])
                gemm.add(row)
                lib[(N, K, g[5], g[8])][g[9]] += 1
            f = FMOE.search(line)
            if f:
                fmoe.add(
                    (
                        int(f[3]),
                        f[4],
                        f[5],
                        f[6],
                        f[7],
                        "ActivationType." + f[8],
                        f[9],
                        f[10],
                        f[11],
                        f[12],
                        str(int(f[13] == "True")),
                        str(int(f[14] == "True")),
                    )
                )

    done = set()
    for t in a.exclude:
        for r in csv.DictReader(open(t)):
            done.add(tuple(str(r[c]) for c in COLS))
    new = sorted(
        (r for r in gemm if tuple(map(str, r)) not in done), key=lambda r: (r[1], r[2], r[0])
    )

    by_nk = collections.defaultdict(set)
    for r in gemm:
        by_nk[(r[1], r[2], r[5], r[7])].add(r[0])
    print(
        f"fallback lines {lines}; distinct gemm shapes {len(gemm)}; new after exclude {len(new)}; fmoe {len(fmoe)}"
    )
    for k in sorted(by_nk):
        ms = sorted(by_nk[k])
        print(
            f"  N={k[0]} K={k[1]} otype={k[2]} bpreshuffle={k[3]} lib={dict(lib[k])} nM={len(ms)} "
            f"M={ms if len(ms) <= 16 else str(ms[:8]) + ' ... ' + str(ms[-4:])}"
        )

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"{a.prefix}_bf16_untuned_gemm.csv"), "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(COLS)
        w.writerows(new)
    with open(os.path.join(a.out, f"{a.prefix}_bf16_untuned_fmoe.csv"), "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(FMOE_COLS)
        w.writerows(sorted(fmoe, key=lambda r: r[0]))


if __name__ == "__main__":
    main()
