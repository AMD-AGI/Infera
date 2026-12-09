"""CPU emulation of dsv4_sparse_decode's MX_QK numerics (sparse_mla.py _mx_q / _qk_scores, round-3 kernel in PR #512
061ebd0e3) on the contract's input distributions, vs the fp32 reference: does the intended precision loss explain the
validate SQNR of ~5 dB at rows 180/192/240 (min 25 dB)?
Inputs as AKLR draws them: q bf16 N(0,1) [T, 64, 512]; keys = 448 e4m3 codes (N(0,1) clamped, cast) times 2^(e-127) with
e in {124..127} per 64 codes, + 64 bf16 rope N(0,1); 128 SWA + 512 compressed keys per token; sink N(0,1); sm_scale
512^-0.5. Variants of the score: ref (fp32 q . k), mx (Q dims 0-383 quantized per head to e4m3 with a power-of-two
scale e = ceil(log2(amax/256)), K codes exact with their scales; dims 384-511 bf16), plus deliberately broken
controls (K scale ignored; K scale applied per 32 dims shifted by one group) to show what a mapping bug looks like.
usage: python3 mx_qk_emulate.py [tokens] [seed]"""
import sys
import torch

T = int(sys.argv[1]) if len(sys.argv) > 1 else 16
g = torch.Generator().manual_seed(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
H, D, NK = 64, 512, 128 + 512
sm = 512 ** -0.5
q = torch.randn(T, H, D, generator=g).to(torch.bfloat16).float()
codes = torch.randn(T, NK, 448, generator=g).clamp(-448, 448).to(torch.float8_e4m3fn).float()
e = torch.randint(124, 128, (T, NK, 7), generator=g).float()
scale64 = torch.exp2(e - 127)                                  # per 64 codes
nope = codes * scale64.repeat_interleave(64, dim=-1)
rope = torch.randn(T, NK, 64, generator=g).to(torch.bfloat16).float()
k = torch.cat([nope, rope], -1)                                # [T, NK, 512] decoded keys (= values)
sink = torch.randn(H, generator=g)


def attend(s):
    s = s * sm
    m = torch.maximum(s.amax(-1, keepdim=True), sink[None, :, None])
    p = torch.exp(s - m)
    den = p.sum(-1, keepdim=True) + torch.exp(sink[None, :, None] - m)
    return torch.einsum("thk,tkd->thd", p / den, k)


def sqnr(ref, x):
    return 10 * torch.log10(ref.pow(2).sum() / (ref - x).pow(2).sum()).item()


ref_s = torch.einsum("thd,tkd->thk", q, k)
ref = attend(ref_s)
# MX: Q dims 0-383 per head pow2-scaled to e4m3
qa = q[..., :384]
amax = qa.abs().amax(-1, keepdim=True)
ex = torch.ceil(torch.log2(amax.clamp_min(1e-30) / 256)).clamp(-120, 120)
q8 = (qa * torch.exp2(-ex)).to(torch.float8_e4m3fn).float() * torch.exp2(ex)
s_mx = torch.einsum("thd,tkd->thk", q8, k[..., :384]) + torch.einsum("thd,tkd->thk", q[..., 384:], k[..., 384:])
out_mx = attend(s_mx)
out_mx_bf16 = out_mx.to(torch.bfloat16).float()
# broken controls
k_noscale = torch.cat([codes[..., :384], k[..., 384:]], -1)
s_ns = torch.einsum("thd,tkd->thk", torch.cat([q8, q[..., 384:]], -1), k_noscale)
sc32 = scale64.repeat_interleave(2, dim=-1)[..., :12]          # per-32 scales of dims 0-383
sc32_shift = torch.roll(sc32, 1, dims=-1)
k_shift = torch.cat([codes[..., :384] * sc32_shift.repeat_interleave(32, -1), k[..., 384:]], -1)
s_sh = torch.einsum("thd,tkd->thk", torch.cat([q8, q[..., 384:]], -1), k_shift)
print(f"T={T} H={H} keys/token={NK}  score std {ref_s.mul(sm).std():.3f}")
print(f"score SQNR mx vs ref: {sqnr(ref_s, s_mx):.1f} dB")
print(f"output SQNR mx vs ref: {sqnr(ref, out_mx):.1f} dB  (after bf16 out: {sqnr(ref, out_mx_bf16):.1f} dB)  [contract min 25]")
print(f"control: K scale ignored -> output SQNR {sqnr(ref, attend(s_ns)):.1f} dB")
print(f"control: K per-32 scales shifted one group -> output SQNR {sqnr(ref, attend(s_sh)):.1f} dB")
print(f"control: scores zeroed (uniform attention) -> output SQNR {sqnr(ref, attend(torch.zeros_like(ref_s))):.1f} dB")
