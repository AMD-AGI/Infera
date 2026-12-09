"""Which plausible MX_QK faults give the validate's ~4.6-5.1 dB output SQNR? Same draws as mx_qk_emulate.py.
usage: python3 mx_qk_faults.py [tokens] [seed]"""
import sys
import torch
exec(open(__file__.replace("mx_qk_faults.py", "mx_qk_emulate.py")).read().split("# broken controls")[0].split('print(f"T=')[0])
qt = q[..., 384:]
kt = k[..., 384:]
codes3 = codes[..., :384]
sc32 = scale64.repeat_interleave(2, dim=-1)[..., :12]
def S(kk, qq=None):
    qq = q8 if qq is None else qq
    return torch.einsum("thd,tkd->thk", qq, kk) + torch.einsum("thd,tkd->thk", qt, kt)
faults = {
    "none (intended)": S(k[..., :384]),
    "K scale ignored (2^0)": S(codes3),
    "K scale applied twice": S(codes3 * (sc32 ** 2).repeat_interleave(32, -1)),
    "K scale inverted": S(codes3 / sc32.repeat_interleave(32, -1)),
    "K per-32 scale from byte j (not j//2)": S(codes3 * torch.cat([scale64, scale64[..., -1:].expand(*scale64.shape[:-1], 5)], -1)[..., :12].repeat_interleave(32, -1)),
    "Q scale ignored (q8 not rescaled)": S(k[..., :384], q8 * torch.exp2(-ex)),
    "Q scale off by 2x": S(k[..., :384], q8 * 2),
    "K rows of another key (keys permuted)": S(k[..., :384][:, torch.randperm(NK, generator=g)]),
    "fp8 part dropped (only dims 384-511)": S(torch.zeros_like(codes3)),
    "K dims 256-383 dropped": S(torch.cat([k[..., :256], torch.zeros_like(k[..., 256:384])], -1)),
}
for name, s in faults.items():
    print(f"{sqnr(ref, attend(s)):6.1f} dB  {name}")
