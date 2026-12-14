#!/usr/bin/env python3
# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
"""Pre-mount and engagement checks for aiter BF16 (a16w16) tuned csvs, mirroring aiter's merge and lookup.

Mirrors (aiter 5ce8f6218; re-read these in YOUR image, they may differ):
  - merge: aiter/jit/core.py get_config_file / update_config_files: when AITER_CONFIG_GEMM_BF16 is unset, the default
    configs/bf16_tuned_gemm.csv + every configs/model_configs/*bf16_tuned_gemm*.csv (name without 'untuned') are
    concatenated; a duplicate key (untuned columns + cu_num + gfx) rewrites the source csvs and raises at start-up.
  - lookup: aiter/tuned_gemm.py get_GEMM_A16W16_config: key (gfx, cu_num, M, N, K, bias, dtype, outdtype, scaleAB,
    bpreshuffle), tried with exact M, then getPaddedM gl=0, then gl=1 (csrc/py_itfs_cu/gemm_common.cu).
    FlyDSL rows are additionally dropped at run time if the image's FlyDSL catalog lacks the kernel name
    (not checkable offline here; see --flydsl-names).

Usage:
  python3 -I check_tuned_csv.py --aiter-configs <aiter>/aiter/configs --mine NEW_bf16_tuned_gemm.csv [...]
         [--shapes harvested_untuned.csv] [--gfx gfx950 --cu 256] [--flydsl-names names.txt]
Prints: name check, columns, gfx/cu_num set, libtype counts, duplicate keys inside/among your files and against
every image csv (must be 0), and with --shapes, which tier would serve each harvested shape after merging
(exact / gl0 / gl1 / MISS) and from which file.
"""

import argparse
import collections
import csv
import glob
import os
import sys

KEY = ["gfx", "cu_num", "M", "N", "K", "bias", "dtype", "outdtype", "scaleAB", "bpreshuffle"]


def next_pow2(m):
    return 1 if m <= 1 else 1 << (m - 1).bit_length()


def padded_m(M, N, gl):
    if gl == 0:
        if M <= 256:
            return (M + 15) // 16 * 16
        if M <= 1024:
            return (M + 31) // 32 * 32
        if M <= 4096:
            return (M + 63) // 64 * 64
        return (M + 127) // 128 * 128
    if M > 8192 and N > 4096:
        return 8192
    return next_pow2(M)


def norm(r, c):
    v = str(r.get(c, "")).strip()
    return {"true": "True", "false": "False"}.get(v.lower(), v)


def load(fn):
    rows = list(csv.DictReader(open(fn)))
    return rows, [tuple(norm(r, c) for c in KEY) for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--aiter-configs",
        required=True,
        help="<aiter root>/aiter/configs (copied out of the image)",
    )
    ap.add_argument("--mine", nargs="+", required=True)
    ap.add_argument(
        "--shapes", default=None, help="untuned csv (M,N,K,bias,dtype,outdtype,scaleAB,bpreshuffle)"
    )
    ap.add_argument("--gfx", default="gfx950")
    ap.add_argument("--cu", default="256")
    ap.add_argument(
        "--flydsl-names",
        default=None,
        help="text file, one FlyDSL kernel name per line (image catalog)",
    )
    a = ap.parse_args()
    bad = 0

    image = [os.path.join(a.aiter_configs, "bf16_tuned_gemm.csv")]
    image += sorted(
        p
        for p in glob.glob(os.path.join(a.aiter_configs, "model_configs", "*bf16_tuned_gemm*.csv"))
        if "untuned" not in os.path.basename(p)
    )
    image = [p for p in image if os.path.isfile(p)]
    mine_base = {os.path.basename(m) for m in a.mine}
    image = [
        p for p in image if os.path.basename(p) not in mine_base
    ]  # already-mounted copies of mine
    print(f"image csvs merged by aiter: {len(image)}")

    owner = {}
    for p in image:
        _, keys = load(p)
        for k in keys:
            owner.setdefault(k, os.path.basename(p))

    names = None
    if a.flydsl_names:
        names = {line.strip() for line in open(a.flydsl_names) if line.strip()}

    mine_keys = collections.Counter()
    for m in a.mine:
        b = os.path.basename(m)
        ok_name = "bf16_tuned_gemm" in b and "untuned" not in b and b.endswith(".csv")
        rows, keys = load(m)
        missing = [
            c for c in KEY + ["libtype", "solidx", "us", "kernelName"] if rows and c not in rows[0]
        ]
        gc = collections.Counter((r["gfx"], r["cu_num"]) for r in rows)
        libs = collections.Counter(r["libtype"] for r in rows)
        dup_img = [k for k in keys if k in owner]
        print(
            f"== {b}: rows {len(rows)} name_ok {ok_name} missing_cols {missing} gfx/cu {dict(gc)} libtype {dict(libs)}"
        )
        print(f"   overlap with image csvs: {len(dup_img)} {[owner[k] for k in dup_img[:5]]}")
        if names is not None:
            unk = [
                r["kernelName"]
                for r in rows
                if r["libtype"] == "flydsl" and r["kernelName"] not in names
            ]
            print(f"   FlyDSL rows whose kernel is not in the given catalog: {len(unk)}")
            bad += len(unk) > 0
        if (a.gfx, a.cu) not in gc:
            print(
                f"   WARNING: no row for gfx={a.gfx} cu_num={a.cu}: nothing here can match on that GPU"
            )
        bad += (not ok_name) + bool(missing) + bool(dup_img)
        mine_keys.update(keys)
        for k in keys:
            owner.setdefault(k, b)
    dup_mine = [k for k, c in mine_keys.items() if c > 1]
    print(f"duplicate keys inside/among your files: {len(dup_mine)}")
    bad += bool(dup_mine)

    if a.shapes:
        tiers = collections.Counter()
        per_file = collections.Counter()
        for r in csv.DictReader(open(a.shapes)):
            M, N = int(r["M"]), int(r["N"])
            hit = None
            for tier, pm in (("exact", M), ("gl0", padded_m(M, N, 0)), ("gl1", padded_m(M, N, 1))):
                k = (
                    a.gfx,
                    a.cu,
                    str(pm),
                    r["N"],
                    r["K"],
                    norm(r, "bias"),
                    r["dtype"],
                    r["outdtype"],
                    norm(r, "scaleAB"),
                    norm(r, "bpreshuffle"),
                )
                if k in owner:
                    hit = (tier, owner[k])
                    break
            tiers[hit[0] if hit else "MISS"] += 1
            if hit:
                per_file[hit[1]] += 1
        print(
            f"lookup simulation over {sum(tiers.values())} shapes: {dict(tiers)}; served by {dict(per_file)}"
        )
    print("RESULT", "OK" if bad == 0 else f"PROBLEMS={bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
