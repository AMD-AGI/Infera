# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
# Plan a bucketed aiter a16w16 retune from a harvested untuned csv (M,N,K,bias,dtype,outdtype,scaleAB,bpreshuffle).
# Mirrors aiter getPaddedM (csrc/py_itfs_cu/gemm_common.cu:13-41, aiter 5ce8f6218) and the lookup order
# exact M -> gl=0 -> gl=1 (aiter/tuned_gemm.py:221-222). Re-read getPaddedM in YOUR image before trusting it.
# Usage: python3 -I bucket_plan.py <untuned.csv> [--gl 1|0] [--out bucket_untuned.csv]
# Prints, per (N,K,...), how many exact M collapse onto how many bucket rows, and writes the bucket rows
# (one row per distinct padded M) as a tuner input csv.
import argparse
import collections
import csv


def next_pow2(m):
    return 1 if m <= 1 else 1 << (m - 1).bit_length()


def padded_m(M, N, K, gl):
    if gl == 0:
        if M <= 256:
            return (M + 15) // 16 * 16
        if M <= 1024:
            return (M + 31) // 32 * 32
        if M <= 4096:
            return (M + 63) // 64 * 64
        return (M + 127) // 128 * 128
    if gl == 1:
        if M > 8192 and N > 4096:
            return 8192
        return next_pow2(M)
    return M


ap = argparse.ArgumentParser()
ap.add_argument("csv")
ap.add_argument("--gl", type=int, default=1)
ap.add_argument("--out", default=None)
a = ap.parse_args()
rows = list(csv.DictReader(open(a.csv)))
cols = ["M", "N", "K", "bias", "dtype", "outdtype", "scaleAB", "bpreshuffle"]
grp = collections.defaultdict(set)
for r in rows:
    k = tuple(r[c] for c in cols[1:])
    grp[k].add(padded_m(int(r["M"]), int(r["N"]), int(r["K"]), a.gl))
exact = collections.Counter(tuple(r[c] for c in cols[1:]) for r in rows)
tot = 0
out = []
for k in sorted(grp, key=lambda k: (int(k[0]), int(k[1]))):
    b = sorted(grp[k])
    tot += len(b)
    print(
        f"N={k[0]} K={k[1]} exact_M={exact[k]} -> gl{a.gl} buckets={len(b)} {b if len(b) <= 12 else str(b[:6]) + '...' + str(b[-3:])}"
    )
    out += [[m] + list(k) for m in b]
print(f"total exact rows {len(rows)} -> bucket rows {tot}")
if a.out:
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(out)
