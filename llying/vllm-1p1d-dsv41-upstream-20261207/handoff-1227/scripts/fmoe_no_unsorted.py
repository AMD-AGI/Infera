"""fmoe_no_unsorted.py TABLE (12-25): in an aiter fused-MoE table, DeepSeek-V4.1-Flash's a4w4 rows (hidden 5120, 1152 per
partition) whose stage-1 kernel is an `_unsorted` one take the row of the smallest larger bucket without it.
aiter 0.1.32 tunes the 1-4 token buckets to them; the draft's 4-token bucket faulted in gemm2 at graph capture
(HSA_STATUS_ERROR_MEMORY_FAULT, cr-DS-040 and cr-DS3-010). Rewrites TABLE in place."""
import csv, os, sys
path = sys.argv[1]
with open(path, newline="") as f:
    rd = csv.DictReader(f); fields = list(rd.fieldnames); rows = list(rd)
n = lambda v: int(float(v)) if v not in (None, "") else -1
groups = {}
for r in rows:
    if n(r["model_dim"]) == 5120 and n(r["inter_dim"]) == 1152 and "float4" in (r.get("q_dtype_a") or ""):
        groups.setdefault(tuple(r.get(c) for c in ("cu_num", "gfx", "expert", "topk", "q_dtype_w", "q_type", "_tag")), []).append(r)
assert groups, "no a4w4 rows of the shape"
changed = 0
for key, rs in groups.items():
    rs.sort(key=lambda r: n(r["token"]))
    for i, r in enumerate(rs):
        if "unsorted" not in r["kernelName1"]:
            continue
        src = next((s for s in rs[i + 1:] if "unsorted" not in s["kernelName1"]), None)
        assert src is not None, (key, r["token"])
        old = r["kernelName1"], r["kernelName2"]
        r.update({c: v for c, v in src.items() if c != "token"}); changed += 1
        print(f"no_unsorted: experts {key[2]} top {key[3]} bucket {r['token']}: {old} -> bucket {src['token']}'s {r['kernelName1']}, {r['kernelName2']}")
assert changed and not any("unsorted" in r["kernelName1"] for rs in groups.values() for r in rs)
with open(path + ".tmp", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
os.replace(path + ".tmp", path); print(f"no_unsorted: {changed} of {len(rows)} rows changed in {path}")
