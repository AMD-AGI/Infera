"""CPU emulation: pre_out / post_out against the contract bound (atol = rtol = 1e-3) when the mixing dot runs on
hc_fn split into two bf16 terms (hi = bf16 round-toward-zero of w, lo = bf16(w - hi)), accumulated exactly (float64),
everything else float64 as the reference. Inputs N(0, 1) as the bench draws them."""
import sys
import torch

def bf16_rtz(w):
    b = w.contiguous().view(torch.int32) & ~0xFFFF
    return b.view(torch.float32)

def run(M, seed, H=5120, HC=4, MIX=24):
    g = torch.Generator().manual_seed(seed)
    ro = torch.randn(M, HC * H, generator=g).bfloat16().double()
    w = torch.randn(MIX, HC * H, generator=g)
    scale = torch.randn(3, generator=g).double()
    base = torch.randn(MIX, generator=g).double()
    hi = bf16_rtz(w)
    lo = (w - hi).bfloat16().float()
    r = torch.rsqrt(ro.square().sum(-1) / ro.shape[1] + 1e-20)[:, None]
    res = {}
    for name, ww in (("exact", w.double()), ("split2", hi.double() + lo.double())):
        mix = ro @ ww.T
        pre = torch.sigmoid(mix[:, :HC] * r * scale[0] + base[:HC]) + 1e-6
        post = 2 * torch.sigmoid(mix[:, HC:2 * HC] * r * scale[1] + base[HC:2 * HC])
        res[name] = (pre.float(), post.float())
    out = {}
    for i, n in enumerate(("pre", "post")):
        a, y = res["split2"][i].float(), res["exact"][i].float()
        bad = ~torch.isclose(a, y, rtol=1e-3, atol=1e-3)
        mult = ((a - y).abs() / (1e-3 + 1e-3 * y.abs())).max().item()
        out[n] = (int(bad.sum()), round(mult, 3))
    return out, abs(scale).tolist()

if __name__ == "__main__":
    rows = [int(a) for a in sys.argv[1:]] or [144]
    for M in rows:
        for s in range(6):
            print(M, s, *run(M, 7 * M + s), flush=True)
