"""CPU emulation: how often does fp contraction (FMA) of the hc_post chain and the collapse move y outside its
contract bound (atol = rtol = 1e-2 vs the reference), at the schema's inputs distribution (all N(0, 1))?
fma(a, b, c) in fp32 emulated as round_fp32(float64(a) * float64(b) + float64(c)) (the product is exact in float64;
the add may round once more: rare double rounding)."""
import sys
import torch

def f32(t):
    return t.to(torch.float32)

def fma(a, b, c):
    return f32(a.double() * b.double() + c.double())

def run(M, seed, H=5120, HC=4):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(M, H, generator=g).bfloat16().float()
    res = torch.randn(M, HC, H, generator=g).bfloat16().float()
    post = torch.randn(M, HC, generator=g)
    comb = torch.randn(M, HC, HC, generator=g)
    pp = torch.randn(M, HC, generator=g)
    # reference: separate roundings
    ro_ref, ro_fma = [], []
    for k in range(HC):
        v = x * post[:, k:k+1]
        for j in range(HC):
            v = v + res[:, j] * comb[:, j, k:k+1]
        ro_ref.append(v.bfloat16().float())
        w = x * post[:, k:k+1]
        for j in range(HC):
            w = fma(res[:, j], comb[:, j, k:k+1].expand_as(w), w)
        ro_fma.append(w.bfloat16().float())
    y_ref = torch.zeros(M, H)
    for k in range(HC):
        y_ref = y_ref + pp[:, k:k+1] * ro_ref[k]
    y_ref = y_ref.bfloat16().float()
    out = {}
    for name, ros, contract_y in (("fma_ro+fma_y", ro_fma, True), ("fma_y_only", ro_ref, True), ("fma_ro_only", ro_fma, False)):
        y = torch.zeros(M, H)
        for k in range(HC):
            y = fma(ros[k], pp[:, k:k+1].expand_as(y), y) if contract_y else y + pp[:, k:k+1] * ros[k]
        y = y.bfloat16().float()
        bad = ~torch.isclose(y, y_ref, rtol=1e-2, atol=1e-2)
        out[name] = int(bad.sum())
    ro_flips = sum(int((a != b).sum()) for a, b in zip(ro_ref, ro_fma))
    return out, ro_flips

if __name__ == "__main__":
    rows = [int(a) for a in sys.argv[1:]] or [84, 144, 180, 240]
    tot = {}
    elems = 0
    flips = 0
    for M in rows:
        for s in range(3):
            o, f = run(M, 1000 * M + s)
            elems += M * 5120
            flips += f
            for k, v in o.items():
                tot[k] = tot.get(k, 0) + v
            print(M, s, o, "ro 1-ulp flips", f, flush=True)
    print("y elements", elems, "violations", tot, "per element", {k: v / elems for k, v in tot.items()},
          "ro flips per ro element", flips / (4 * elems))
