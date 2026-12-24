"""PROTECTED case builder + reference: the mHC sublayer boundary chain of the DSv4.1-Flash D engine at decode rows.

Production chain per boundary (SGLang 5d521f0d2a; 80 boundaries per verify step = 2 per layer):
  deepseek_v4_fused_mhc.hc_boundary -> mhc_boundary_hip.hc_boundary_fused_deferred(x, residual, post, comb, pre_prev,
  hc_fn, hc_scale, hc_base, 4, 20, rms_eps 1e-20, hc_eps 1e-6)  [_hc_boundary_partial_kernel, HAS_POST + HAS_COMBINE]
  then the next norm: deepseek_v4_gfx95_dense -> rmsnorm_with_sinkhorn(y, norm_weight, 1e-20, coefficients,
  emit_fp8=True)  [_rmsnorm_sinkhorn_kernel: reduce + sinkhorn of the coefficients hosted in the RMSNorm + MXFP8 launch].
This is the FULL boundary (pending hc_post applied + collapse). The stats-only form (x = post = comb = pre_prev = None)
occurs once per step (first layer) and is not modelled. Capture caveat: cap_l4k recorded only the first call per
(site, rows) = that stats-only form; the full form's argument shapes are from the rows 128/256/512 records
(x [M,5120] bf16, residual [M,4,5120] bf16, post [M,4] f32, comb [M,4,4] f32, pre_prev [M,4] f32) and the code read
of _hc_boundary_partial_kernel (forge2 review 2026-12-02).

Inputs: x, residual, post, comb, pre_prev (activations, shared across copies); hc_fn [24, 20480] f32, hc_scale [3] f32,
hc_base [24] f32, norm_weight [5120] bf16 (per-layer weights: rotated per copy = cold). M = 6 x graph bucket.
Outputs (8): residual_out [M,4,5120] bf16, y [M,5120] bf16, pre [M,4] f32, post [M,4] f32, comb [M,4,4] f32,
x_fp8 [M,5120] e4m3, x_scale [M,160] ue8m0 bytes, norm [M,5120] bf16.
Reference (independent fp32 torch of the kernel docstrings / published semantics):
  residual_out[:,k] = bf16(post[:,k] * x + sum_j comb[:,j,k] * residual[:,j]); R = residual_out (bf16 values)
  y = bf16(sum_k pre_prev[:,k] * R[:,k])
  mixes = R.flatten(1) @ hc_fn.T * rsqrt(mean(R^2) + rms_eps)
  pre = sigmoid(mixes[:4]*s0 + b[:4]) + eps; post_out = 2*sigmoid(mixes[4:8]*s1 + b[4:8])
  comb_out = sinkhorn(softmax_row(mixes[8:]*s2 + b[8:]) + eps, 20 iterations, eps)
  norm = bf16(y * rsqrt(mean(y^2) + 1e-20) * w); x_fp8 * 2^(x_scale - 127) compared with norm.
Score = per-output SNR (all 8 outputs, fp8 dequantized); the case value is the minimum.
"""
import torch

import wsk  # noqa: E402  (scripts dir is on sys.path: forge_driver.py / tests)

HC, HID, MIX = 4, 5120, 24
ITERS, RMS_EPS, HC_EPS, NORM_EPS = 20, 1e-20, 1e-6, 1e-20
BUCKETS_S = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20]
BUCKETS_M = [22, 24, 26, 28, 30, 32, 40]
GATE_CEILING_DB = 30.0  # [I] fp8 e4m3 output bounds the attainable SNR (~31 dB); template sec. 6 left mHC TODO
GATE_DB = GATE_CEILING_DB  # pre-seal default; sealed gate.json = min(ceiling, incumbent worst SNR - 3 dB)

CASES = [{"case_id": f"mhc_M{6 * b}", "B": b, "M": 6 * b, "bin": "S" if b <= 20 else "M", "weight": 79,
          "sets": ["full", "forge"]} for b in BUCKETS_S + BUCKETS_M]


def cold_bytes(c):
    return MIX * HC * HID * 4 + HID * 2


def build(c, n):
    M = c["M"]
    g = wsk.gen(wsk.case_seed(c["case_id"], -1))
    dev = wsk.DEV
    x = (torch.randn(M, HID, generator=g, device=dev) * 0.5).to(torch.bfloat16)
    residual = torch.randn(M, HC, HID, generator=g, device=dev).to(torch.bfloat16)
    post = 2 * torch.sigmoid(torch.randn(M, HC, generator=g, device=dev))
    cm = torch.softmax(torch.randn(M, HC, HC, generator=g, device=dev), dim=-1)
    for _ in range(5):
        cm = cm / cm.sum(1, keepdim=True)
        cm = cm / cm.sum(2, keepdim=True)
    pre_prev = torch.sigmoid(torch.randn(M, HC, generator=g, device=dev)) + HC_EPS
    copies = []
    for i in range(n):
        gi = wsk.gen(wsk.case_seed(c["case_id"], i))
        hc_fn = torch.randn(MIX, HC * HID, generator=gi, device=dev) * 0.02
        hc_scale = torch.rand(3, generator=gi, device=dev) * 0.5 + 0.25
        hc_base = torch.randn(MIX, generator=gi, device=dev) * 0.5
        w = (1.0 + 0.1 * torch.randn(HID, generator=gi, device=dev)).to(torch.bfloat16)
        copies.append(dict(x=x, residual=residual, post=post, comb=cm.contiguous(), pre_prev=pre_prev,
                           hc_fn=hc_fn, hc_scale=hc_scale, hc_base=hc_base, norm_weight=w))
    return copies


def reference(c, inp):
    x = inp["x"].float()
    res = inp["residual"].float()
    post_in, comb_in, pre_prev = inp["post"].float(), inp["comb"].float(), inp["pre_prev"].float()
    ro = post_in[:, :, None] * x[:, None, :] + torch.einsum("mjk,mjh->mkh", comb_in, res)
    R = ro.to(torch.bfloat16).float()
    y = (pre_prev[:, :, None] * R).sum(1)
    yb = y.to(torch.bfloat16).float()
    r = R.flatten(1)
    rs = torch.rsqrt(r.square().mean(-1, keepdim=True) + RMS_EPS)
    mixes = (r @ inp["hc_fn"].float().t()) * rs
    s, b = inp["hc_scale"].float(), inp["hc_base"].float()
    pre = torch.sigmoid(mixes[:, :HC] * s[0] + b[:HC]) + HC_EPS
    post = 2 * torch.sigmoid(mixes[:, HC:2 * HC] * s[1] + b[HC:2 * HC])
    cm = (mixes[:, 2 * HC:] * s[2] + b[2 * HC:]).view(-1, HC, HC)
    cm = torch.softmax(cm, dim=-1) + HC_EPS
    cm = cm / (cm.sum(1, keepdim=True) + HC_EPS)
    for _ in range(ITERS - 1):
        cm = cm / (cm.sum(2, keepdim=True) + HC_EPS)
        cm = cm / (cm.sum(1, keepdim=True) + HC_EPS)
    norm = yb * torch.rsqrt(yb.square().mean(-1, keepdim=True) + NORM_EPS) * inp["norm_weight"].float()
    return [ro, y, pre, post, cm, norm]


OUT_SPEC = [("residual_out", (HC, HID), torch.bfloat16), ("y", (HID,), torch.bfloat16), ("pre", (HC,), torch.float32),
            ("post", (HC,), torch.float32), ("comb", (HC, HC), torch.float32), ("x_fp8", (HID,), torch.float8_e4m3fn),
            ("x_scale", (HID // 32,), torch.uint8), ("norm", (HID,), torch.bfloat16)]


def score(c, inp, out, ref):
    M = c["M"]
    if len(out) != len(OUT_SPEC):
        return {"arity": float("-inf")}
    for t, (name, shp, dt) in zip(out, OUT_SPEC):
        if tuple(t.shape) != (M, *shp) or t.dtype != dt:
            return {name: float("-inf")}
    ro, y, pre, post, comb, xq, xs, norm = out
    deq = xq.float() * torch.exp2(xs.float() - 127.0).repeat_interleave(32, dim=1)
    return {"residual_out": wsk.snr_db(ref[0], ro.float()), "y": wsk.snr_db(ref[1], y.float()),
            "pre": wsk.snr_db(ref[2], pre), "post": wsk.snr_db(ref[3], post), "comb": wsk.snr_db(ref[4], comb),
            "norm": wsk.snr_db(ref[5], norm.float()), "x_fp8_dequant": wsk.snr_db(ref[5], deq)}
