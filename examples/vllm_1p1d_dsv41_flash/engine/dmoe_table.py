#!/usr/bin/env python3
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
# what: write aiter's fused-MoE tuned table with some of DeepSeek-V4.1's decode a4w4 token buckets taking another
#       bucket's row, for the decode leg's AITER_CONFIG_FMOE.
# why : aiter picks a fused-MoE config by an exact lookup of the token bucket (the next power of two of the gathered
#       tokens) in its tuned table. For the routed experts on a DP2 decode (hidden 5120, 1152 per partition, 384
#       experts, top-6, MXFP4 activations) a few bucket rows are slower in decode steps than a neighbour's. Each
#       target=source pair gives the target bucket the source bucket's whole row (every column but the token). The
#       DSpark draft MoE (128 experts, top-3) and every other shape keep their rows, except:
#       aiter 0.1.32 (ROCm/aiter#9360) gives the 1-4 token buckets of both MoEs `_unsorted` stage-1 kernels, after which
#       stage 2 faults (HSA_STATUS_ERROR_MEMORY_FAULT in gemm2_a4w4_..._bm16_bn256_bk128_...): decode while vLLM captures
#       the draft's graphs, prefill in a step whose last chunk leaves 1-4 tokens.
#       Those rows take the row of the next larger bucket without one. aiter's tables before that have none.
# how : inside the engine image, before a leg starts (engine/leg.sh; decode with DMOE_MAP, prefill without a map):
#         python3 dmoe_table.py --map 4096=2048,512=256 --out $LOG_DIR/fmoe-decode.csv
#       It reads the table aiter merges itself (configs/ + model_configs/), so the result matches the image's aiter.
#       AITER_CONFIG_FMOE naming one file makes that file the whole table.
import argparse
import csv
import os
import sys

SHAPE = {"model_dim": 5120, "inter_dim": 1152, "expert": 384, "topk": 6}

ap = argparse.ArgumentParser()
ap.add_argument(
    "--map",
    default="",
    help="target=source token buckets, e.g. 4096=2048,512=256; empty: only drop the _unsorted rows",
)
ap.add_argument("--out", required=True, help="output CSV")
args = ap.parse_args()
pairs = [tuple(int(x) for x in p.split("=")) for p in args.map.split(",") if p]

os.environ.pop("AITER_CONFIG_FMOE", None)
from aiter.jit.core import AITER_CONFIGS  # noqa: E402

src = AITER_CONFIGS.AITER_CONFIG_FMOE_FILE
with open(src, newline="") as f:
    reader = csv.DictReader(f)
    fields = list(reader.fieldnames or [])
    rows = list(reader)


def as_int(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


# The decode routed-MoE rows with MXFP4 activations, per table (cu_num, gfx) and token bucket.
buckets = {}
for i, r in enumerate(rows):
    if all(as_int(r.get(c)) == v for c, v in SHAPE.items()) and "float4" in (
        r.get("q_dtype_a") or ""
    ):
        buckets.setdefault((r.get("cu_num"), r.get("gfx")), {}).setdefault(
            as_int(r["token"]), []
        ).append(i)
if pairs and not buckets:
    sys.exit(f"dmoe_table: {src} has no MXFP4-activation rows for {SHAPE}")

changed = 0
for table, by_token in sorted(buckets.items()):
    for target, source in pairs:
        if target not in by_token or source not in by_token:
            sys.exit(
                f"dmoe_table: bucket {target} or {source} missing for {SHAPE} cu_num/gfx {table} "
                f"(has {sorted(by_token)})"
            )
        new = {c: v for c, v in rows[by_token[source][0]].items() if c != "token"}
        for i in by_token[target]:
            old = rows[i]
            rows[i] = dict(old, **new)
            changed += 1
            print(
                f"dmoe_table: cu_num/gfx {table} bucket {target}: block_m {old.get('block_m')} "
                f"{old.get('kernelName1')} {old.get('kernelName2')} -> bucket {source}'s block_m "
                f"{new.get('block_m')} {new.get('kernelName1')} {new.get('kernelName2')}"
            )

# The `_unsorted` rows of this hidden / inter size with MXFP4 activations (target and draft MoE).
groups = {}
for r in rows:
    if (
        as_int(r.get("model_dim")) == SHAPE["model_dim"]
        and as_int(r.get("inter_dim")) == SHAPE["inter_dim"]
        and "float4" in (r.get("q_dtype_a") or "")
    ):
        key = tuple(
            r.get(c) for c in ("cu_num", "gfx", "expert", "topk", "q_dtype_w", "q_type", "_tag")
        )
        groups.setdefault(key, []).append(r)
replaced = 0
for key, group in sorted(groups.items(), key=str):
    group.sort(key=lambda r: as_int(r["token"]))
    for i, r in enumerate(group):
        if "_unsorted" not in (r.get("kernelName1") or ""):
            continue
        source = next(
            (s for s in group[i + 1 :] if "_unsorted" not in (s.get("kernelName1") or "")), None
        )
        if source is None:
            sys.exit(
                f"dmoe_table: no larger bucket without an _unsorted kernel for {key} bucket {r['token']}"
            )
        print(
            f"dmoe_table: experts {key[2]} top-{key[3]} bucket {r['token']}: {r['kernelName1']} "
            f"-> bucket {source['token']}'s {source['kernelName1']} {source['kernelName2']}"
        )
        r.update({c: v for c, v in source.items() if c != "token"})
        replaced += 1

os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
with open(args.out + ".tmp", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
os.replace(args.out + ".tmp", args.out)
print(
    f"dmoe_table: {changed} mapped and {replaced} _unsorted rows of {len(rows)} from {src} -> {args.out}"
)
