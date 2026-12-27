"""Prints aiter's merged fused-MoE rows of DeepSeek-V4.1-Flash's a4w4 shapes (hidden 5120, 1152), per token bucket."""
import csv, os
os.environ.pop("AITER_CONFIG_FMOE", None)
from aiter.jit.core import AITER_CONFIGS
src = AITER_CONFIGS.AITER_CONFIG_FMOE_FILE
rows = list(csv.DictReader(open(src)))
print("table", src, len(rows), "rows; columns", list(rows[0]))
n = lambda v: int(float(v)) if v not in (None, "") else -1
sel = [r for r in rows if n(r["model_dim"]) == 5120 and n(r["inter_dim"]) == 1152 and "float4" in (r.get("q_dtype_a") or "")]
for r in sorted(sel, key=lambda r: (r.get("gfx") or "", n(r["cu_num"]), n(r["expert"]), n(r["token"]))):
    print(r.get("gfx"), r["cu_num"], "experts", r["expert"], "top", r["topk"], "tokens", r["token"], "bm", r["block_m"], r["kernelName1"], "|", r["kernelName2"], "| us", r.get("us"), "err", r.get("err1"), r.get("err2"))
print("unsorted rows in the whole table:", sum("unsorted" in (r["kernelName1"] or "") for r in rows))
