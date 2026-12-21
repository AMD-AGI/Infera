"""Check the overlay5 hit counters of one tool3 run (KFOV_REPORT dir: kfov_<pid>.json, one per process).
usage: python3 check_hits.py <kfov_dir> --b <B per rank> [--ops moe,indexer,smla,mhc,gemm,topk] [--json out.json]
Sums hits over all process files; per op FAIL when the expected route key is absent, WARN on fallback keys that the
shims' reports say should not appear at this shape. Expected keys (shim docstrings; verify rows T = 6B, MoE rows
R = 24B under DP padding, counters fire at eager warmup / graph capture only):
  gemm     gemm > 0
  smla     smla_n<6B> or smla_gen_n<6B> > 0; smla_orig_is_commit > 0 and no smla_orig_is_image
  mhc      mhc_boundary > 0, mhc_norm > 0; mhc_norm_rowxcd > 0 iff 6B in {108,120,144,156,180,192,240}
  moe      moe_R<24B> > 0
  indexer  idx_source > 0 and idx_plain + idx_page8 + idx_reindex > 0; WARN idx_orig_rows*
  topk     topk > 0; WARN topk_orig_* other than topk_orig_e128 (the 128-expert MoE, expected)
Also FAIL when any process reports isolation not ok or a different op list. Exit 1 on FAIL. Deletes nothing."""
import argparse
import glob
import json
import os
import sys

ROW_XCD = {108, 120, 144, 156, 180, 192, 240}
PREFIX = {"gemm": "gemm", "smla": "smla", "mhc": "mhc", "moe": "moe", "indexer": "idx", "topk": "topk"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--b", type=int, required=True)
    ap.add_argument("--ops", default="moe,indexer,smla,mhc,gemm,topk")
    ap.add_argument("--json")
    a = ap.parse_args()
    ops = [{"idx": "indexer"}.get(o, o) for o in a.ops.split(",") if o]
    files = sorted(glob.glob(os.path.join(a.dir, "kfov_*.json")))
    res = {"files": len(files), "fail": [], "warn": [], "hits": {}}
    if not files:
        res["fail"].append(f"no kfov_*.json in {a.dir}")
    hits = {}
    for f in files:
        d = json.load(open(f))
        if sorted(d.get("ops", [])) != sorted(ops):
            res["fail"].append(f"{os.path.basename(f)}: ops {d.get('ops')} != {ops}")
        iso = d.get("isolation") or {}
        if not iso.get("ok"):
            res["fail"].append(f"{os.path.basename(f)}: isolation {iso}")
        for k, v in d.get("hits", {}).items():
            hits[k] = hits.get(k, 0) + v
        res.setdefault("entries", d.get("entries"))
    res["hits"] = dict(sorted(hits.items()))
    T, R = 6 * a.b, 24 * a.b
    h = lambda k: hits.get(k, 0)   # noqa: E731
    exp = {}
    if "gemm" in ops:
        exp["gemm"] = h("gemm") > 0
    if "smla" in ops:
        exp["smla"] = (h(f"smla_n{T}") + h(f"smla_gen_n{T}")) > 0 and h("smla_orig_is_commit") > 0 \
            and h("smla_orig_is_image") == 0
    if "mhc" in ops:
        rx = h("mhc_norm_rowxcd") > 0
        exp["mhc"] = h("mhc_boundary") > 0 and h("mhc_norm") > 0 and rx == (T in ROW_XCD)
    if "moe" in ops:
        exp["moe"] = h(f"moe_R{R}") > 0
    if "indexer" in ops:
        exp["indexer"] = h("idx_source") > 0 and (h("idx_plain") + h("idx_page8") + h("idx_reindex")) > 0
        res["warn"] += [k for k in hits if k.startswith("idx_orig_rows")]
    if "topk" in ops:
        exp["topk"] = h("topk") > 0
        res["warn"] += [k for k in hits if k.startswith("topk_orig_") and k != "topk_orig_e128"]
    for op, ok in exp.items():
        if not ok:
            res["fail"].append(f"{op}: expected route key missing at B={a.b} "
                               f"({ {k: v for k, v in hits.items() if k.startswith(PREFIX[op])} })")
    res["warn"] += [k for k in hits if k.startswith("moe_check_lt") or k == "topk_check_mismatch"]
    res["ok"] = not res["fail"]
    print(json.dumps(res, indent=1))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(res, fh, indent=1)
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
