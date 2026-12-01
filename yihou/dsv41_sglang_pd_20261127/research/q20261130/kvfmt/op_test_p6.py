"""Op-level check of P6 (vLLM fp8_e4m3 KV format in SGLang: uniform 512-B e4m3 rows, unit scale, read in place) vs
the P5 path (V4 584-B rows: 448 e4m3 + 7 ue8m0 per 64 + 64 bf16 RoPE; dequant to bf16 -> P4 cast -> _sparse_mla_fp8).

yihou, dsv41 SGLang PD, 2026-11-30. Run inside yihou-inproc-kvfmt-a (P6 overlay mounted):
  python /kvfmt/op_test_p6.py [--tokens 16384] [--iters 20] [--kinds r2,r0,r2big] [--out x.json]

Part A (store): the model's fused q/kv norm + RoPE + SWA store kernel (fused_qk_norm_rope_swa_store) writing V4 rows
(P5) and the new uniform rows (P6, uniform_store=True) from the same raw kv; both vs the bf16 normed/RoPE'd kv the
kernel leaves in place and vs an fp32 norm + RoPE reference. q_out must be identical.
Part B (attention): SWA rows = the part-A K (stored in both formats at random slot ids of a pool 2x larger),
compressed rows = random bf16 latent rows (V4 via fused_store_cache, uniform via the pool's saturating cast) at
random slots. P5 = dequantize_k_cache_paged_dsv4 of both caches by id + B._p4_vllm_sparse_prefill (+ P5 epilogue
off: bf16 out); P6 = B._p6_inplace_sparse over [rows, 1, 512] pool views with global row ids. Reference: fp32
attention over the bf16 rows before any quantization (ref_rows of op_test_p4) on sampled query rows.
r2big puts the compressed pool at 4.6M rows (2.4 GB > 2^31 B, ADDR64 path, as in serving).
"""

import argparse
import json
import sys

import torch

sys.path.insert(0, "/attn")
from op_test_p4 import build_swa, build_topk, errs, ref_rows, time_it  # noqa: E402

from sglang.kernels.ops.attention.dsv4.attn import fused_store_cache  # noqa: E402
from sglang.kernels.ops.attention.dsv4.dequant_k_cache import dequantize_k_cache_paged_dsv4  # noqa: E402
from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout  # noqa: E402
from sglang.kernels.ops.attention.dsv4.rope import precompute_freqs_cis  # noqa: E402
from sglang.kernels.ops.attention.fused_qk_norm_rope_store import fused_qk_norm_rope_swa_store  # noqa: E402
from sglang.srt.layers.attention.deepseek_v4_backend_hip_radix import (  # noqa: E402
    DeepseekV4HipRadixBackend as B,
    _p6_remap_csr,
)

H, D, PS = 64, 512, 64  # heads, head dim, SWA page size (tokens)
V4 = KVLayout.V4


def v4_buf(rows, page_size, dev):
    pages = -(-rows // page_size)
    return torch.zeros((pages, V4.page_bytes(page_size)), dtype=torch.uint8, device=dev)


def uni_buf(rows, page_size, dev):
    pages = -(-rows // page_size)
    return torch.zeros((pages, page_size * 512), dtype=torch.float8_e4m3fn, device=dev)


def uni_store(buf, ids, x):
    buf.view(torch.uint8).view(-1, 512)[ids.long()] = (
        x.float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)
    )


def ref_norm_rope(kv, w, eps, pos, freqs):
    x = kv.float()
    y = x * torch.rsqrt((x * x).mean(-1, keepdim=True) + eps) * w.float()
    pe = torch.view_as_complex(y[:, 448:].reshape(-1, 32, 2).contiguous())
    y[:, 448:] = torch.view_as_real(pe * freqs[pos.long()].to(torch.complex64)).reshape(-1, 64)
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=16384)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--kinds", default="r2,r0,r2big")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    gen = torch.Generator(device=dev).manual_seed(4321)
    T = a.tokens
    scale = D ** -0.5
    eps = 1e-6
    res = dict(tokens=T, heads=H, swa_page_size=PS)

    # ---------------- Part A: store ----------------
    pos = torch.arange(T, device=dev, dtype=torch.int64)
    freqs = precompute_freqs_cis(64, 1048576, 65536, 10000, 16, 32, 1).to(dev)  # base rope (SWA layers)
    fr = torch.view_as_real(freqs)
    cos_c, sin_c = fr[..., 0].float().contiguous(), fr[..., 1].float().contiguous()
    raw_kv = (torch.randn((T, D), device=dev, generator=gen) * 3.0).to(torch.bfloat16)
    w = (1.0 + 0.5 * torch.randn((D,), device=dev, generator=gen)).to(torch.bfloat16)
    w[:8] = 40.0  # a few large weights: exercises e4m3 saturation (|x| > 448 after norm)
    q_in = torch.randn((T, H * D), device=dev, generator=gen).to(torch.bfloat16)
    swa_rows_n = 2 * T
    swa_ids = torch.randperm(swa_rows_n, device=dev, generator=gen)[:T].to(torch.int32)
    bv4, buni = v4_buf(swa_rows_n, PS, dev), uni_buf(swa_rows_n, PS, dev)
    kv_a, kv_b = raw_kv.clone(), raw_kv.clone()
    common = dict(q_norm_weight=None, kv_norm_weight=w, q_rms_eps=eps, kv_rms_eps=eps, rope_head_dim=64,
                  cos_cache=cos_c, sin_cache=sin_c, positions=pos, swa_loc=swa_ids, swa_page_size=PS,
                  dtype=torch.bfloat16)
    qa = fused_qk_norm_rope_swa_store(q=q_in, kv=kv_a, swa_cache=bv4, **common)
    qb = fused_qk_norm_rope_swa_store(q=q_in, kv=kv_b, swa_cache=buni, uniform_store=True, **common)
    torch.cuda.synchronize()
    k_bf16 = kv_b  # normed + RoPE'd in place (bf16)
    k_ref = ref_norm_rope(raw_kv, w, eps, pos, freqs)
    k_v4 = dequantize_k_cache_paged_dsv4(bv4, swa_ids, page_size=PS, layout=V4).view(T, D).float()
    k_uni = buni.view(-1, 512)[swa_ids.long()].float()
    sat = (k_bf16.float().abs() > 448).float().mean()
    res["store"] = dict(
        q_out_equal=bool(torch.equal(qa, qb)), kv_inplace_equal=bool(torch.equal(kv_a, kv_b)),
        frac_abs_gt_448=float(sat),
        v4_vs_bf16=errs(k_v4, k_bf16.float()), uni_vs_bf16=errs(k_uni, k_bf16.float()),
        v4_vs_fp32=errs(k_v4, k_ref), uni_vs_fp32=errs(k_uni, k_ref), bf16_vs_fp32=errs(k_bf16.float(), k_ref),
        uni_nan=int(torch.isnan(k_uni).sum()), v4_nan=int(torch.isnan(k_v4).sum()),
        uni_vs_bf16_nope=errs(k_uni[:, :448], k_bf16.float()[:, :448]),
        uni_vs_bf16_rope=errs(k_uni[:, 448:], k_bf16.float()[:, 448:]),
        v4_vs_bf16_rope=errs(k_v4[:, 448:], k_bf16.float()[:, 448:]),
    )
    # same rows through the pool's saturating index_put store (compressed / non-fused SWA path)
    buni2 = uni_buf(swa_rows_n, PS, dev)
    uni_store(buni2, swa_ids, k_bf16)
    res["store"]["triton_vs_indexput_byte_equal"] = float(
        (buni2.view(torch.uint8).view(-1, 512)[swa_ids.long()] == buni.view(torch.uint8).view(-1, 512)[swa_ids.long()])
        .float().mean())
    res["store"]["us"] = dict(
        v4=time_it(lambda: fused_qk_norm_rope_swa_store(q=q_in, kv=raw_kv.clone(), swa_cache=bv4, **common), a.iters),
        uniform=time_it(lambda: fused_qk_norm_rope_swa_store(q=q_in, kv=raw_kv.clone(), swa_cache=buni,
                                                              uniform_store=True, **common), a.iters),
    )
    # A2: the ROCm JIT K-norm-RoPE + in-place q RoPE launch (the model's _compute_kv_to_cache(q_rope=q) path):
    # V4 layout (P5) vs UNIFORM_FP8 layout (P6) from the same raw kv / q
    from sglang.kernels.ops.attention.dsv4.norm_rope import fused_k_norm_rope_flashmla

    q3a = q_in.view(T, H, D).clone()
    q3b = q_in.view(T, H, D).clone()
    jv4, juni = v4_buf(swa_rows_n, PS, dev), uni_buf(swa_rows_n, PS, dev)
    kw2 = dict(kv_weight=w, eps=eps, freqs_cis=freqs, positions=pos, out_loc=swa_ids, page_size=PS)
    fused_k_norm_rope_flashmla(kv=raw_kv, kvcache=jv4, layout=V4, q=q3a, **kw2)
    fused_k_norm_rope_flashmla(kv=raw_kv, kvcache=juni.view(torch.uint8), layout=KVLayout.UNIFORM_FP8, q=q3b, **kw2)
    torch.cuda.synchronize()
    jk_v4 = dequantize_k_cache_paged_dsv4(jv4, swa_ids, page_size=PS, layout=V4).view(T, D).float()
    jk_uni = juni.view(-1, 512)[swa_ids.long()].float()
    res["store_jit_q"] = dict(
        q_equal=bool(torch.equal(q3a, q3b)), uni_nan=int(torch.isnan(jk_uni).sum()),
        v4_vs_fp32=errs(jk_v4, k_ref), uni_vs_fp32=errs(jk_uni, k_ref), uni_vs_v4=errs(jk_uni, jk_v4),
        uni_vs_triton_uni=errs(jk_uni, k_uni),
        uni_byte_equal_triton=float((juni.view(torch.uint8).view(-1, 512)[swa_ids.long()]
                                     == buni.view(torch.uint8).view(-1, 512)[swa_ids.long()]).float().mean()),
        us=dict(v4=time_it(lambda: fused_k_norm_rope_flashmla(kv=raw_kv, kvcache=jv4, layout=V4, q=q3a.clone(), **kw2), a.iters),
                uniform=time_it(lambda: fused_k_norm_rope_flashmla(kv=raw_kv, kvcache=juni.view(torch.uint8),
                                                                   layout=KVLayout.UNIFORM_FP8, q=q3b.clone(), **kw2), a.iters)),
    )
    print("store_jit_q", json.dumps(res["store_jit_q"], indent=1), flush=True)
    del jv4, juni, q3a, q3b
    print("store", json.dumps(res["store"], indent=1), flush=True)
    del bv4, buni, buni2, kv_a, qa, qb
    torch.cuda.empty_cache()

    # ---------------- Part B: attention ----------------
    gq = torch.Generator(device=dev).manual_seed(1234)
    q = torch.randn((T, H, D), device=dev, generator=gq).to(torch.bfloat16)
    sink = torch.randn((H,), device=dev, generator=gq).float()
    swa_kv = k_bf16  # realistic K rows (normed, RoPE'd, a few saturating lanes)
    swa_csr = build_swa(T, dev)
    sv4, suni = v4_buf(swa_rows_n, PS, dev), uni_buf(swa_rows_n, PS, dev)
    fused_store_cache(input=swa_kv, cache=sv4, indices=swa_ids, page_size=PS, type="flashmla", layout=V4)
    uni_store(suni, swa_ids, swa_kv)
    rows = sorted(set([0, 1, 2, 127, 128, 511, 1023, 1024, 4095]
                      + torch.randint(0, T, (120,), generator=torch.Generator().manual_seed(7)).tolist()))
    rows = [r for r in rows if r < T]
    res["attn"] = {}
    for kind in a.kinds.split(","):
        if kind == "r0":
            ratio = 0
        else:
            ratio = 2 if kind.startswith("r2") else 1
        r = {}
        if ratio == 0:
            ws = dequantize_k_cache_paged_dsv4(sv4, swa_ids, page_size=PS, layout=V4).view(T, D)

            def f_p5():
                w_ = dequantize_k_cache_paged_dsv4(sv4, swa_ids, page_size=PS, layout=V4).view(T, D)
                return B._p4_vllm_sparse_prefill(q, w_, swa_csr, sink, scale)

            g_csr = _p6_remap_csr(swa_csr, swa_ids)

            def f_p6():
                return B._p6_inplace_sparse(q, suni.view(-1, 1, 512), g_csr, sink, scale)

            ref = ref_rows(q, swa_kv, swa_csr, sink, scale, None, None, rows)
            r.update(n_main=int(swa_csr[1][-1]), c_pool_rows=0)
        else:
            nc = T // ratio
            c_rows_n = 4_600_000 if kind.endswith("big") else 2 * nc
            c_page = PS // ratio
            gc = torch.Generator(device=dev).manual_seed(99)
            ckv = torch.randn((nc, D), device=dev, generator=gc).to(torch.bfloat16)
            c_ids = (torch.randperm(c_rows_n - 1, device=dev, generator=gc)[:nc] + 1).to(torch.int32)
            if kind.endswith("big"):
                c_ids = (c_rows_n - 1 - torch.arange(nc, device=dev)).to(torch.int32)  # top of the pool
            cv4, cuni = v4_buf(c_rows_n, c_page, dev), uni_buf(c_rows_n, c_page, dev)
            fused_store_cache(input=ckv, cache=cv4, indices=c_ids, page_size=c_page, type="flashmla", layout=V4)
            uni_store(cuni, c_ids, ckv)
            csr = build_topk(T, ratio, dev, gen)

            def f_p5():
                cw = dequantize_k_cache_paged_dsv4(cv4, c_ids, page_size=c_page, layout=V4).view(nc, D)
                sw = dequantize_k_cache_paged_dsv4(sv4, swa_ids, page_size=PS, layout=V4).view(T, D)
                return B._p4_vllm_sparse_prefill(q, cw, csr, sink, scale, extend_kv=sw, extend_csr=swa_csr)

            g_csr, g_swa = _p6_remap_csr(csr, c_ids), _p6_remap_csr(swa_csr, swa_ids)

            def f_p6():
                return B._p6_inplace_sparse(q, cuni.view(-1, 1, 512), g_csr, sink, scale,
                                            extra_rows=suni.view(-1, 1, 512), extra_csr=g_swa)

            ref = ref_rows(q, ckv, csr, sink, scale, swa_kv, swa_csr, rows)
            r.update(n_main=int(csr[1][-1]), n_extra=int(swa_csr[1][-1]), c_pool_rows=c_rows_n,
                     c_pool_bytes=cuni.numel())
        o5, o6 = f_p5(), f_p6()
        torch.cuda.synchronize()
        assert o6 is not None, "P6 kernel could not address the call"
        r.update(
            p5_vs_ref=errs(o5[rows].float(), ref), p6_vs_ref=errs(o6[rows].float(), ref),
            p6_vs_p5_all=errs(o6.float(), o5.float()), p6_nan=int(torch.isnan(o6).sum()),
            us=dict(p5=time_it(f_p5, a.iters), p6=time_it(f_p6, a.iters)),
        )
        res["attn"][kind] = r
        print(kind, json.dumps(r, indent=1), flush=True)
        if ratio:
            del cv4, cuni, ckv
        torch.cuda.empty_cache()
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
