"""Op-level check of the P4 prefill sparse-MLA path (vLLM's gfx950 fp8 kernel, vendored) vs SGLang's current paths.

maintainer, dsv41 SGLang PD, 2026-11-30. Run inside the SGLang container with the P4 overlay mounted:
  python /attn/op_test_p4.py [--tokens 16384] [--iters 20]

Arms (all called exactly as _forward_prefill_opus calls them; inputs = the bf16 workspaces it builds):
  opus  sglang opus_sparse_prefill (bf16 kv, bf16 dots)            = the default path
  p3    DeepseekV4HipRadixBackend._p3_fp8_sparse_prefill          = current serving path (SGLANG_DSV4_P3_FP8_SPARSE_PREFILL)
  p4    DeepseekV4HipRadixBackend._p4_vllm_sparse_prefill         = new (SGLANG_DSV4_P4_VLLM_SPARSE_PREFILL)
  p4k   p4's kernel only (fp8 buffer pre-built), to split cast cost from kernel cost
Reference: fp32 torch attention with sink on a sample of query rows, from the same bf16 inputs.

Shapes: one request, ISL = --tokens, no prefix, H = 64 (DSv4.1-Flash num_attention_heads, attention TP 1), d = 512,
SWA window 128, index_topk 512. Layer kinds (DSv4.1 compress_ratios: 2x ratio 0, 18x ratio 2, 20x ratio 1):
  r0: SWA only; r2: compressed history T/2 rows, top-k min(pos//2, 512) + SWA; r1: history T rows, top-k
  min(pos+1, 512) + SWA. Top-k picks are uniform random (the real indexer picks are not reproduced).
"""

import argparse
import json
import math

import torch

from sglang.kernels.ops.attention.dsv4.opus_sparse_prefill_hip import opus_sparse_prefill
from sglang.srt.layers.attention.deepseek_v4_backend_hip_radix import DeepseekV4HipRadixBackend as B
from sglang.srt.layers.attention.p4_vsmla import driver as p4drv

H, D, WIN, TOPK = 64, 512, 128, 512


def csr_from_lists(starts, lens, idx_flat, dev):
    indptr = torch.zeros(len(lens) + 1, dtype=torch.int32, device=dev)
    torch.cumsum(lens.to(dev), 0, out=indptr[1:])
    return idx_flat.to(torch.int32).to(dev), indptr


def build_swa(T, dev):
    pos = torch.arange(T, device=dev)
    lo = (pos - (WIN - 1)).clamp(min=0)
    lens = (pos - lo + 1).to(torch.int32)
    # entries lo..pos per row
    indptr = torch.zeros(T + 1, dtype=torch.int32, device=dev)
    torch.cumsum(lens, 0, out=indptr[1:])
    n = int(indptr[-1])
    row = torch.repeat_interleave(torch.arange(T, device=dev), lens.long())
    off = torch.arange(n, device=dev) - indptr[:-1].long()[row]
    idx = (lo[row] + off).to(torch.int32)
    return (idx, indptr)


def build_topk(T, ratio, dev, gen):
    pos = torch.arange(T, device=dev)
    avail = (pos + 1) if ratio == 1 else (pos + 1) // ratio
    lens = avail.clamp(max=TOPK).to(torch.int32)
    indptr = torch.zeros(T + 1, dtype=torch.int32, device=dev)
    torch.cumsum(lens, 0, out=indptr[1:])
    # uniform random distinct picks: argsort of random keys over [0, avail) per row, done in row blocks
    out = torch.empty(int(indptr[-1]), dtype=torch.int32, device=dev)
    nrows_hist = T // ratio
    for b0 in range(0, T, 1024):
        b1 = min(T, b0 + 1024)
        r = torch.rand((b1 - b0, nrows_hist), device=dev, generator=gen)
        col = torch.arange(nrows_hist, device=dev)
        r = torch.where(col[None, :] < avail[b0:b1, None], r, 2.0)
        sel = torch.topk(r, TOPK, dim=1, largest=False).indices  # smallest keys = random subset of valid cols
        sel, _ = torch.sort(sel, dim=1)  # sorted: valid ones first only if all valid; filter below
        for i in range(b1 - b0):
            L = int(lens[b0 + i])
            if L == 0:
                continue
            s = sel[i][sel[i] < avail[b0 + i]][:L]
            out[int(indptr[b0 + i]) : int(indptr[b0 + i]) + L] = s.to(torch.int32)
    return (out, indptr)


def ref_rows(q, kv, csr, sink, scale, ext_kv, ext_csr, rows):
    outs = []
    for r in rows:
        keys = []
        for src, c in ((kv, csr), (ext_kv, ext_csr)):
            if src is None:
                continue
            idx, ip = c
            ii = idx[int(ip[r]) : int(ip[r + 1])].long()
            keys.append(src[ii].float())
        K = torch.cat(keys, 0)  # [n, 512]
        s = (q[r].float() @ K.T) * scale  # [H, n]
        m = torch.maximum(s.max(dim=1).values, sink.float())
        p = torch.exp(s - m[:, None])
        den = p.sum(1) + torch.exp(sink.float() - m)
        outs.append((p @ K) / den[:, None])
    return torch.stack(outs)


def errs(a, b):
    a, b = a.float(), b.float()
    d = (a - b).abs()
    return dict(max_abs=float(d.max()), mean_abs=float(d.mean()),
                rel_fro=float(d.norm() / b.norm().clamp_min(1e-30)),
                max_rel=float((d / b.abs().clamp_min(1e-2)).max()))


def time_it(fn, iters):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    ev[0].record()
    for _ in range(iters):
        fn()
    ev[1].record()
    torch.cuda.synchronize()
    return ev[0].elapsed_time(ev[1]) * 1000.0 / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=16384)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--qmul", type=float, default=1.0, help="scale q to sharpen the softmax")
    ap.add_argument("--kinds", default="r2,r0,r1")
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
    rows = sorted(set([0, 1, 2, 127, 128, 511, 1023, 1024, 4095] + torch.randint(0, T, (120,), generator=torch.Generator().manual_seed(7)).tolist()))
    rows = [r for r in rows if r < T]
    res = dict(tokens=T, heads=H, qmul=a.qmul, kinds={})
    for kind in a.kinds.split(","):
        if kind == "r0":
            kv, csr, ekv, ecsr = swa_kv, swa_csr, None, None
        else:
            ratio = 2 if kind == "r2" else 1
            kv = torch.randn((T // ratio, D), device=dev, generator=gen).to(torch.bfloat16)
            csr = build_topk(T, ratio, dev, gen)
            ekv, ecsr = swa_kv, swa_csr
        kw = {} if ekv is None else dict(extend_kv=ekv, extend_csr=ecsr)
        o_opus = opus_sparse_prefill(q, kv, csr, sink, scale, **kw)
        o_p3 = B._p3_fp8_sparse_prefill(q, kv, csr, sink, scale, **kw)
        o_p4 = B._p4_vllm_sparse_prefill(q, kv, csr, sink, scale, **kw)
        torch.cuda.synchronize()
        ref = ref_rows(q, kv, csr, sink, scale, ekv, ecsr, rows)
        r = dict(
            n_main=int(csr[1][-1]), n_extra=0 if ecsr is None else int(ecsr[1][-1]),
            vs_ref={k: errs(o[rows], ref) for k, o in (("opus", o_opus), ("p3", o_p3), ("p4", o_p4))},
            p4_vs_p3_all=errs(o_p4, o_p3), p4_vs_opus_all=errs(o_p4, o_opus), p3_vs_opus_all=errs(o_p3, o_opus),
            p4_nan=int(torch.isnan(o_p4).sum()),
        )
        # kernel-only P4: same one-buffer layout, pre-built
        nk = kv.shape[0]
        ne = 0 if ekv is None else ekv.shape[0]
        buf = torch.empty((nk + ne, D), device=dev, dtype=torch.float8_e4m3fn)
        buf[:nk].copy_(kv.clamp(-448, 448))
        if ekv is not None:
            buf[nk:].copy_(ekv.clamp(-448, 448))
        one = torch.ones(1, device=dev)
        pk = dict(kv_scale=one, attn_sink=sink)
        if ekv is not None:
            pk.update(extra_kv=buf[nk:].view(ne, 1, D), extra_indptr=ecsr[1], extra_indices=ecsr[0], extra_kv_scale=one)
        qc = q.contiguous()
        f_p4k = lambda: p4drv.sparse_mla_fp8_fwd(qc, buf[:nk].view(nk, 1, D), csr[1], csr[0], scale, **pk)
        o_p4k = f_p4k()[0]
        r["p4k_vs_p4_maxabs"] = float((o_p4k.float() - o_p4.float()).abs().max())
        r["us_per_call"] = {
            "opus": time_it(lambda: opus_sparse_prefill(q, kv, csr, sink, scale, **kw), a.iters),
            "p3": time_it(lambda: B._p3_fp8_sparse_prefill(q, kv, csr, sink, scale, **kw), a.iters),
            "p4": time_it(lambda: B._p4_vllm_sparse_prefill(q, kv, csr, sink, scale, **kw), a.iters),
            "p4k": time_it(f_p4k, a.iters),
        }
        res["kinds"][kind] = r
        print(kind, json.dumps(r, indent=1), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
