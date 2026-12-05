"""CPU emulation (with SPLIT, the candidate's mixing dot also on the two-term bf16 split of hc_fn): pre_out / post_out against the contract bound (atol = rtol = 1e-3) when residual_out comes from the
FMA-contracted hc_post chain (1-ulp bf16 flips against the reference's separately rounded chain), the mixing dot and
everything after it float64 on that residual_out (as the reference on its own). Inputs N(0, 1) as the bench draws."""
import sys
import torch

def fma(a, b, c):
    return (a.double() * b.double() + c.double()).float()

def run(M, seed, H=5120, HC=4, MIX=24):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(M, H, generator=g).bfloat16().float()
    res = torch.randn(M, HC, H, generator=g).bfloat16().float()
    post = torch.randn(M, HC, generator=g)
    comb = torch.randn(M, HC, HC, generator=g)
    w32 = torch.randn(MIX, HC * H, generator=g)
    w = w32.double()
    hi = (w32.contiguous().view(torch.int32) & ~0xFFFF).view(torch.float32)
    w_split = hi.double() + (w32 - hi).bfloat16().double()
    scale = torch.randn(3, generator=g).double()
    base = torch.randn(MIX, generator=g).double()
    ro = {"ref": [], "fma": []}
    for k in range(HC):
        v = x * post[:, k:k+1]
        u = v.clone()
        for j in range(HC):
            v = v + res[:, j] * comb[:, j, k:k+1]
            u = fma(res[:, j], comb[:, j, k:k+1].expand_as(u), u)
        ro["ref"].append(v.bfloat16())
        ro["fma"].append(u.bfloat16())
    outs = {}
    for name, rs in ro.items():
        flat = torch.stack(rs, 1).double().flatten(1)
        mix = flat @ (w_split if name == "fma" and SPLIT else w).T
        r = torch.rsqrt(flat.square().sum(-1) / flat.shape[1] + 1e-20)[:, None]
        pre = torch.sigmoid(mix[:, :HC] * r * scale[0] + base[:HC]) + 1e-6
        pst = 2 * torch.sigmoid(mix[:, HC:2 * HC] * r * scale[1] + base[HC:2 * HC])
        outs[name] = (pre.float(), pst.float())
    out = {}
    for i, n in enumerate(("pre", "post")):
        a, y = outs["fma"][i], outs["ref"][i]
        bad = ~torch.isclose(a, y, rtol=1e-3, atol=1e-3)
        out[n] = (int(bad.sum()), round(((a - y).abs() / (1e-3 + 1e-3 * y.abs())).max().item(), 3))
    return out

SPLIT = True
if __name__ == "__main__":
    rows = [int(a) for a in sys.argv[1:]] or [144]
    tot = {"pre": 0, "post": 0}
    n = 0
    for M in rows:
        for s in range(3):
            o = run(M, 31 * M + s)
            n += M * 4
            for k in tot:
                tot[k] += o[k][0]
            print(M, s, o, flush=True)
    print("coefficient elements per output", n, "violations", tot)
