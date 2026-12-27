# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
"""MXFP4 activation quant-dequant: the workset's original rule vs the production (aiter) rule.

Why this file exists: the phase-2 workset's MoE reference used rule A below. When the KernelForge
moe_mxfp4 task compared that reference with the production aiter a4w4 path on the same inputs it scored
only 13.0 / 12.8 dB (bs10 / bs12). Probing aiter's HIP activation quantizer
(dynamic_per_group_scaled_quant<bf16, fp4>, used by fused_dynamic_mxfp4_quant_moe_sort) showed rule B:
its e8m0 bytes equal ceil(log2(amax/6)) + 127 for 100 % of 55,296 groups, and with that scale +
round-to-nearest-even all 1,769,472 elements matched bit-exactly. With rule B for both GEMM inputs the
fp32 oracle scores 46.3 / 50.7 dB vs production (pristine), and the KF gate (30 dB) became meaningful.

End-to-end SNR vs production with the activation rule fixed to B and the intermediate (GEMM2 input)
rule varied (bs10 / bs12): B 46.3 / 50.7 dB; Quark-even + RNE 21.1 / 21.3; rule A 16.9 / 16.8;
no quant 16.2. Rule A for both inputs (the workset as exported): 13.0 / 12.8 dB.

Rule B is copied from the KF task driver (the protected oracle); rule A from the exported workset.
Weights: the checkpoint quantizer is Quark scale_calculation_mode "even"; aiter's dynamic_mxfp4_quant
matches Quark even-round scale + RNE bit-exactly (also on a grid-midpoint stress set), so weights need
no change. Other conventions confirmed: low nibble = even element; gate rows first (up-first scores
2.0 dB); SiLU(gate) * up; top-k weight applied after GEMM2; shared expert id 256 is a normal expert.

Lesson for any quantized op: write the reference from the production quantizer's source, then prove
bit-exactness of scales and elements on real tensors before the workset is exported.
"""

import torch

FP4_GRID = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def quant_dequant_mxfp4_rule_a_workset(x: torch.Tensor) -> torch.Tensor:
    """Rule A (as exported in the workset; WRONG vs production): scale = 2^(floor(log2 amax) - 2),
    nearest grid point with ties to the smaller magnitude (argmin picks the first)."""
    shape = x.shape
    g = x.float().reshape(-1, 32)
    amax = g.abs().amax(dim=-1, keepdim=True).clamp_min(2.0**-126)
    scale = torch.pow(2.0, torch.floor(torch.log2(amax)) - 2.0)
    grid = torch.tensor(FP4_GRID, dtype=torch.float32, device=x.device)
    q = (g / scale).clamp(-6.0, 6.0)
    idx = (q.abs().unsqueeze(-1) - grid).abs().argmin(dim=-1)
    return (grid[idx] * q.sign() * scale).reshape(shape)


def quant_dequant_mxfp4_rule_b_aiter(x: torch.Tensor) -> torch.Tensor:
    """Rule B (aiter HIP activation quant, measured bit-exact):
    scale = 2**ceil(log2(amax/6)) (smallest power of two with amax/scale <= 6, never clips),
    elements = round-to-nearest-even onto the E2M1 grid."""
    shape = x.shape
    g = x.float().reshape(-1, 32)
    amax = g.abs().amax(dim=-1, keepdim=True)
    e = torch.ceil(torch.log2(amax / 6.0)).clamp(-127.0, 127.0)
    e = torch.where(amax > 0, e, torch.full_like(e, -127.0))
    scale = torch.pow(2.0, e)
    q = (g / scale).clamp(-6.0, 6.0)
    a = q.abs()
    grid = torch.tensor(FP4_GRID, dtype=torch.float32, device=x.device)
    d = (a.unsqueeze(-1) - grid).abs()
    cand = d == d.min(dim=-1, keepdim=True).values
    even = torch.tensor([1, 0, 1, 0, 1, 0, 1, 0], dtype=torch.bool, device=x.device)  # 0, 1, 2, 4
    pick = torch.where((cand.sum(-1) > 1).unsqueeze(-1), cand & even, cand)
    r = grid[pick.to(torch.float32).argmax(dim=-1)]
    return (r * q.sign() * scale).reshape(shape)


def snr_db(ref: torch.Tensor, test: torch.Tensor) -> float:
    """SNR as used by the KF drivers: 10 log10(mean(ref^2) / mean((test - ref)^2))."""
    import math

    ref, test = ref.float(), test.float()
    noise = torch.mean((test - ref) ** 2).item()
    signal = torch.mean(ref**2).item()
    if not math.isfinite(noise):
        return -100.0
    if noise <= 0.0:
        return 100.0
    return 10.0 * math.log10(signal / noise) if signal > 0 else 0.0
