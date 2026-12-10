"""Effective experts per MoE layer per arm from SGLang expert-distribution-recorder stat dumps (2026-12-10).
Usage: python3 -I eff_experts.py <root> arm=<run dir name> ...   (needs torch; dumps in <root>/<run>/calib/expert/*.pt)
Prints: layers, experts, mean/min exp(entropy) over layers, mean share of the top 10% experts."""
import glob
import sys

import torch

root = sys.argv[1]
for spec in sys.argv[2:]:
    arm, run = spec.split("=", 1)
    tot = None
    for f in sorted(glob.glob(f"{root}/{run}/calib/expert/*.pt")):
        c = torch.load(f, map_location="cpu", weights_only=False)["logical_count"].double()
        c = c.sum(0) if c.dim() == 3 else c
        tot = c if tot is None else tot + c
    p = (tot / tot.sum(1, keepdim=True)).clamp_min(1e-30)
    eff = (-(p * p.log()).sum(1)).exp()
    k = max(1, p.shape[1] // 10)
    top = p.sort(1, descending=True).values[:, :k].sum(1)
    print(f"{arm} layers {p.shape[0]} experts {p.shape[1]} eff_experts mean {eff.mean():.1f} min {eff.min():.1f} top10% share {top.mean():.3f}")
