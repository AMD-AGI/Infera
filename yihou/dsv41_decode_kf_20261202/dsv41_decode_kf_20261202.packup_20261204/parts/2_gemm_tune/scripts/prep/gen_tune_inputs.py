#!/usr/bin/env python3
"""From prep/gemm_shapes.csv, write the tuner inputs for every table-driven GEMM whose decode M
is not tuned exactly (KB gemm_retune decode exact-M rule). No GPU; nothing is tuned here.
Usage: python3 -I gen_tune_inputs.py <gemm_shapes.csv> <out_dir>
Writes:
  triton_w32x32_exact_m.json  {"N=..-K=..": {"graph": [M..], "eager": [M..]}}  (Triton sweep --M lists)
  bmm_mxscale_bpreshuffle_untuned.csv   b,m,n,k,w_scale_block
  bf16_untuned_gemm.csv                 M,N,K,bias,dtype,outdtype,scaleAB,bpreshuffle
"""
import csv
import json
import os
import sys
from collections import defaultdict


def main():
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    rows = [r for r in csv.DictReader(open(src)) if r["status"] in ("nearest_tuned_M", "untuned")]
    tri = defaultdict(lambda: {"graph": set(), "eager": set()})
    bmm, bf16 = set(), set()
    for r in rows:
        m, n, k, g = int(r["M"]), int(r["N"]), int(r["K"]), int(r["G"])
        if r["table"].startswith("triton"):
            tri[f"N={n}-K={k}"]["eager" if r["phase"] == "eager" else "graph"].add(m)
        elif r["table"].startswith("*batched"):
            bmm.add((g, m, n, k, "32x32"))
        elif r["table"].startswith("bf16"):
            bf16.add((m, n, k))
    with open(os.path.join(out, "triton_w32x32_exact_m.json"), "w") as f:
        json.dump({nk: {p: sorted(v[p]) for p in v} for nk, v in sorted(tri.items())}, f, indent=1)
    with open(os.path.join(out, "bmm_mxscale_bpreshuffle_untuned.csv"), "w") as f:
        f.write("b,m,n,k,w_scale_block\n")
        for t in sorted(bmm):
            f.write(",".join(map(str, t)) + "\n")
    with open(os.path.join(out, "bf16_untuned_gemm.csv"), "w") as f:
        f.write("M,N,K,bias,dtype,outdtype,scaleAB,bpreshuffle\n")
        for m, n, k in sorted(bf16, key=lambda t: (t[1], t[2], t[0])):
            f.write(f"{m},{n},{k},False,torch.bfloat16,torch.bfloat16,False,False\n")
    print({k: (len(v["graph"]), len(v["eager"])) for k, v in tri.items()}, len(bmm), len(bf16))


if __name__ == "__main__":
    main()
