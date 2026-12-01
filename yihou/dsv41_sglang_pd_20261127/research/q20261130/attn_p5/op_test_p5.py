"""Op-level check of P5 (P4 sparse prefill + fused inverse RoPE + MXFP8 store epilogue) vs the P4 path it replaces.

yihou, dsv41 SGLang PD, 2026-11-30. Run inside an SGLang container with the P5 overlay mounted:
  python /attn_p5/op_test_p5.py [--tokens 16384] [--iters 20] [--kinds r2,r0] [--qmul 1] [--out x.json]

What the model does per full-row prefill layer today (P4, wo_a fp8 32x32 blocks, inv_rope=None):
  o = _p4_vllm_sparse_prefill(...)                        bf16 [T, H, 512], RoPE'd
  codes, sc = aiter inverse_rope_group_quant(o, pos, cos_bf16, sin_bf16, num_groups=G, quant_group_size=32)
  z = _wo_a_bmm(codes [T,G,D], W [G,R,D], sc [T,G,D/32], Ws)
P5: codes, sc come straight out of the sparse kernel's store epilogue (fp32 cos|sin table); same _wo_a_bmm.
Arms: p4q (P4 + inverse_rope_group_quant) = current; p5 = new; opusq (OPUS bf16 + inverse_rope_group_quant).
Reference: fp32 attention + sink + fp32 inverse RoPE on sampled rows (no quant); z_ref = ref @ dequant(W)^T.
Shapes: one request, ISL --tokens, positions 0..T-1, H 64, d 512, SWA 128, top-k 512 uniform random, q/kv/sink N(0,1)
bf16, G 8, R 1024 (DSv4.1-Flash o_groups / o_lora_rank), compressed-layer YaRN rope (base 160000, factor 16,
original 65536) as the model builds it for ratio-1/2 layers.
"""

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, "/attn")  # op_test_p4 helpers (same synthetic inputs as P4's op test)
from op_test_p4 import build_swa, build_topk, errs, ref_rows, time_it  # noqa: E402

from aiter.ops.inverse_rope_group_quant import inverse_rope_group_quant  # noqa: E402
from sglang.kernels.ops.attention.dsv4.opus_sparse_prefill_hip import opus_sparse_prefill  # noqa: E402
from sglang.kernels.ops.attention.dsv4.rope import precompute_freqs_cis  # noqa: E402
from sglang.srt.layers.attention.deepseek_v4_backend_hip_radix import DeepseekV4HipRadixBackend as B  # noqa: E402
from sglang.srt.models.deepseek_common.amd.deepseek_v4_wo_a_fp8 import (  # noqa: E402
    _wo_a_bmm,
    wo_a_weight_scale_to_e8m0,
)

H, D, G, R = 64, 512, 8, 1024


def dequant(codes, sc):
    T = codes.shape[0]
    c = codes.float().view(T, -1, 32)
    return (c * torch.exp2(sc.float().view(T, -1, 1) - 127.0)).view(T, -1)


def inv_rope_ref(o, pos, freqs):
    """fp32 inverse interleaved RoPE of the last 64 dims of [n, H, 512]."""
    o = o.float().clone()
    x = torch.view_as_complex(o[..., -64:].reshape(*o.shape[:-1], 32, 2).contiguous())
    f = freqs[pos.long()].to(torch.complex64)[:, None, :]
    o[..., -64:] = torch.view_as_real(x * f.conj()).reshape(*o.shape[:-1], 64)
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=16384)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--qmul", type=float, default=1.0)
    ap.add_argument("--kinds", default="r2,r0")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    gen = torch.Generator(device=dev).manual_seed(1234)
    T = a.tokens
    scale = D ** -0.5
    q = (torch.randn((T, H, D), device=dev, generator=gen) * a.qmul).to(torch.bfloat16)
    sink = torch.randn((H,), device=dev, generator=gen).float()
    swa_kv = torch.randn((T, D), device=dev, generator=gen).to(torch.bfloat16)
    swa_csr = build_swa(T, dev)
    pos = torch.arange(T, device=dev, dtype=torch.int64)
    freqs = precompute_freqs_cis(64, 1048576, 65536, 160000, 16, 32, 1).to(dev)  # complex64 [P, 32]
    fr = torch.view_as_real(freqs)
    cos_b, sin_b = fr[..., 0].to(torch.bfloat16).contiguous(), fr[..., 1].to(torch.bfloat16).contiguous()
    cs32 = torch.cat([fr[: 1 << 16, :, 0], fr[: 1 << 16, :, 1]], -1).float().contiguous()  # model: 64k-row table
    p5 = {"positions": pos, "cos_sin": cs32}
    # random fp8 wo_a weight with power-of-two 32x32 block scales, converted like the model's loader
    w = (torch.randn((G * R, H * D // G), device=dev, generator=gen) * 0.5).to(torch.float8_e4m3fn)
    ws = torch.exp2(torch.randint(-9, -5, (G * R // 32, H * D // G // 32), device=dev, generator=gen).float())
    Wk, Wsk = wo_a_weight_scale_to_e8m0(w, ws, G, R)
    Wdq = (w.float().view(G * R // 32, 32, -1, 32) * ws[:, None, :, None]).view(G, R, -1)  # [G, R, D]
    rows = sorted(set([0, 1, 2, 127, 128, 511, 1023, 1024, 4095] + torch.randint(0, T, (120,), generator=torch.Generator().manual_seed(7)).tolist()))
    rows = [r for r in rows if r < T]
    rows_t = torch.tensor(rows, device=dev)
    res = dict(tokens=T, heads=H, qmul=a.qmul, kinds={})

    def zmm(codes, sc):
        return _wo_a_bmm(codes.view(T, G, -1), Wk, sc.view(T, G, -1), Wsk)

    for kind in a.kinds.split(","):
        if kind == "r0":
            kv, csr, ekv, ecsr = swa_kv, swa_csr, None, None
        else:
            ratio = 2 if kind == "r2" else 1
            kv = torch.randn((T // ratio, D), device=dev, generator=gen).to(torch.bfloat16)
            csr = build_topk(T, ratio, dev, gen)
            ekv, ecsr = swa_kv, swa_csr
        kw = {} if ekv is None else dict(extend_kv=ekv, extend_csr=ecsr)

        def f_p4q():
            o = B._p4_vllm_sparse_prefill(q, kv, csr, sink, scale, **kw)
            return inverse_rope_group_quant(o, pos, cos_b, sin_b, num_groups=G, quant_group_size=32)

        def f_opusq():
            o = opus_sparse_prefill(q, kv, csr, sink, scale, **kw)
            return inverse_rope_group_quant(o, pos, cos_b, sin_b, num_groups=G, quant_group_size=32)

        def f_p5():
            return B._p4_vllm_sparse_prefill(q, kv, csr, sink, scale, **kw, p5=p5)

        c4, s4 = f_p4q()
        c5, s5 = f_p5()
        co, so = f_opusq()
        torch.cuda.synchronize()
        assert isinstance(c5, torch.Tensor) and c5.dtype == torch.float8_e4m3fn, type(c5)
        assert c4.shape == (T, G, H * D // G) or c4.numel() == c5.numel(), (c4.shape, c5.shape)
        c4, s4, co, so = c4.reshape(T, -1), s4.reshape(T, -1), co.reshape(T, -1), so.reshape(T, -1)
        sdt = str(s4.dtype)  # aiter returns float8_e8m0fnu; compare raw bytes
        s4, so = s4.view(torch.uint8), so.view(torch.uint8)
        a4, a5, ao = dequant(c4, s4), dequant(c5, s5), dequant(co, so)
        o_ref = inv_rope_ref(ref_rows(q, kv, csr, sink, scale, ekv, ecsr, rows), rows_t, freqs).reshape(len(rows), -1)
        z4, z5, zo = zmm(c4, s4), zmm(c5, s5), zmm(co, so)
        z_ref = torch.einsum("tgd,grd->tgr", o_ref.view(len(rows), G, -1), Wdq)
        r = dict(
            n_main=int(csr[1][-1]), n_extra=0 if ecsr is None else int(ecsr[1][-1]),
            act_vs_ref={k: errs(x[rows], o_ref) for k, x in (("opusq", ao), ("p4q", a4), ("p5", a5))},
            woa_vs_ref={k: errs(z.reshape(T, -1)[rows], z_ref.reshape(len(rows), -1)) for k, z in (("opusq", zo), ("p4q", z4), ("p5", z5))},
            act_p5_vs_p4q_all=errs(a5, a4), woa_p5_vs_p4q_all=errs(z5.reshape(T, -1), z4.reshape(T, -1)),
            act_p4q_vs_opusq_all=errs(a4, ao), act_p5_vs_opusq_all=errs(a5, ao),
            scale_byte_equal_frac=float((s5 == s4).float().mean()),
            scale_byte_absdiff_max=int((s5.int() - s4.int()).abs().max()),
            code_byte_equal_frac=float((c5.view(torch.uint8) == c4.view(torch.uint8)).float().mean()),
            p5_nan=int(torch.isnan(a5).sum()), irgq_scale_dtype=sdt, p5_scale_dtype=str(s5.dtype), p4q_nan=int(torch.isnan(a4).sum()),
        )
        r["us_per_call"] = {
            "p4q": time_it(f_p4q, a.iters),
            "p5": time_it(f_p5, a.iters),
            "p4_only": time_it(lambda: B._p4_vllm_sparse_prefill(q, kv, csr, sink, scale, **kw), a.iters),
            "opusq": time_it(f_opusq, a.iters),
        }
        res["kinds"][kind] = r
        print(kind, json.dumps(r, indent=1), flush=True)
        del c4, s4, c5, s5, co, so, a4, a5, ao, z4, z5, zo
        torch.cuda.empty_cache()
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
