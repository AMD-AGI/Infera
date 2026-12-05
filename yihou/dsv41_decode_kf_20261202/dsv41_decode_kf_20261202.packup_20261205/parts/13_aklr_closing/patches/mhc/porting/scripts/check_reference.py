"""CPU: the new reference against (a) the committed hc_boundary_post + hc_sinkhorn references composed, and (b) an
independent float32 restatement (the Forge workset's op_mhc reference shape: mixes over residual_out, the norm
of y), at the small Point's drawn inputs and at hidden 5120 / n_tokens 6."""
import sys

import torch

sys.path.insert(0, "/var/tmp/yihou/aklr_pr/mhc/AKLR")
from aklr.plugins.sglang.models.deepseek_v4_hc_boundary.reference import HcBoundaryReference  # noqa: E402
from aklr.plugins.sglang.models.deepseek_v4_hc_boundary_norm.reference import HcBoundaryNormReference  # noqa: E402
from aklr.plugins.sglang.models.deepseek_v4_hc_sinkhorn.reference import HcSinkhornReference  # noqa: E402
from tests.op_case import OpCase  # noqa: E402

case = OpCase.of("deepseek_v4_hc_boundary_norm_mxfp8@1.0")
inp = case.inputs()
print({k: (tuple(v.shape), v.dtype) if hasattr(v, "shape") else v for k, v in inp.items()})


def synthetic(m, h, seed=0):
    g = torch.Generator().manual_seed(seed)
    post = torch.rand(m, 4, generator=g) * 2
    comb = torch.rand(m, 4, 4, generator=g)
    comb = comb / comb.sum(1, keepdim=True)
    pre = torch.rand(m, 4, generator=g)
    return dict(
        x=torch.randn(m, h, generator=g).bfloat16(), residual=torch.randn(m, 4, h, generator=g).bfloat16(),
        post=post, comb=comb, pre_prev=pre, hc_fn=torch.randn(24, 4 * h, generator=g) * 0.02,
        hc_scale=torch.rand(3, generator=g) * 0.5 + 0.25, hc_base=torch.randn(24, generator=g) * 0.5,
        norm_weight=(1 + 0.1 * torch.randn(h, generator=g)).bfloat16(), rms_eps=1e-20, norm_eps=1e-20,
        sinkhorn_iters=20,
    )


for name, a in (("small point", {**inp, "sinkhorn_iters": 20}), ("m6 h5120", synthetic(6, 5120))):
    out = HcBoundaryNormReference().reference(**a)
    # (a) composition of the committed references
    n_slices = a["residual"].shape[2] // 64
    pm = torch.empty(n_slices, a["residual"].shape[0], 24)
    b = HcBoundaryReference().reference(
        residual=a["residual"], pre_prev=a["pre_prev"], hc_fn=a["hc_fn"], part_mix=pm, x=a["x"], post=a["post"],
        comb=a["comb"])
    s = HcSinkhornReference().reference(
        part_mix=b["part_mix"], part_sq=b["part_sq"], hc_scale=a["hc_scale"], hc_base=a["hc_base"],
        rms_eps=a["rms_eps"], hc_eps=1e-6, k=4 * a["residual"].shape[2], sinkhorn_iters=20)
    assert torch.equal(out["residual_out"], b["residual_out"]) and torch.equal(out["y"], b["y"])
    d = {k: (out[k + "_out"] - s[k]).abs().max().item() for k in ("pre", "post", "comb")}
    # (b) independent fp32 restatement of the norm + MXFP8 dequant
    yf = out["y"].float()
    norm32 = (yf * torch.rsqrt(yf.square().mean(-1, keepdim=True) + a["norm_eps"]) * a["norm_weight"].float())
    deq = out["x_fp8"].float() * torch.exp2(out["x_scale"].float() - 127.0).repeat_interleave(32, 1)
    nd = (out["norm"].float() - norm32).abs().max().item()
    sq = 10 * torch.log10(norm32.square().sum() / (deq - norm32).square().sum()).item()
    print(f"{name}: residual_out/y equal to the committed references; coeff max |diff| vs hc_sinkhorn ref {d}; "
          f"norm vs fp32 max |diff| {nd:.3g}; dequant SQNR {sq:.1f} dB; comb row/col sums "
          f"{out['comb_out'].sum(-1).sub(1).abs().max().item():.2e}/{out['comb_out'].sum(-2).sub(1).abs().max().item():.2e}")
