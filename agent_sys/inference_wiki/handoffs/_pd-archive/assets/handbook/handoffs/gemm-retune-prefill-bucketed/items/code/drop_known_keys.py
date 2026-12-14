# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
# Drop from a tuner-input csv (M,N,K,bias,dtype,outdtype,scaleAB,bpreshuffle) every row whose key already exists in
# one of the given tuned csvs (for the given gfx / cu_num). Use it twice:
#   1) before tuning: skip bucket rows someone already tuned (e.g. a teammate's M=4096/8192 rows, or a decode csv);
#   2) before mounting: a key present in two merged *bf16_tuned_gemm*.csv files makes aiter rewrite the source csvs and
#      raise at start-up (aiter/jit/core.py update_config_files, read at aiter 5ce8f6218).
# Usage: python3 -I drop_known_keys.py <bucket.csv> <out.csv> [--gfx gfx950] [--cu 256] <tuned.csv> [<tuned.csv> ...]
# Prints per tuned csv the overlapping keys (M,N,K), then the number of rows written.
import argparse
import csv

COLS = ["M", "N", "K", "bias", "dtype", "outdtype", "scaleAB", "bpreshuffle"]


def key(r):
    return (
        int(r["M"]),
        int(r["N"]),
        int(r["K"]),
        r["bias"],
        r["dtype"],
        r["outdtype"],
        r["scaleAB"],
        r["bpreshuffle"],
    )


ap = argparse.ArgumentParser()
ap.add_argument("bucket_csv")
ap.add_argument("out_csv")
ap.add_argument("tuned", nargs="+")
ap.add_argument("--gfx", default="gfx950")
ap.add_argument("--cu", default="256")
a = ap.parse_args()

rows = list(csv.DictReader(open(a.bucket_csv)))
want = {key(r) for r in rows}
known = set()
for f in a.tuned:
    ks = {
        key(r)
        for r in csv.DictReader(open(f))
        if r.get("gfx", a.gfx) == a.gfx and str(r.get("cu_num", a.cu)) == a.cu
    }
    ov = sorted(want & ks)
    print(f"{f}: overlap {len(ov)} {[k[:3] for k in ov]}")
    known |= ks
keep = [r for r in rows if key(r) not in known]
with open(a.out_csv, "w", newline="") as fo:
    w = csv.writer(fo)
    w.writerow(COLS)
    for r in keep:
        w.writerow([r[c] for c in COLS])
print(f"input rows {len(rows)} -> kept {len(keep)} (dropped {len(rows) - len(keep)})")
