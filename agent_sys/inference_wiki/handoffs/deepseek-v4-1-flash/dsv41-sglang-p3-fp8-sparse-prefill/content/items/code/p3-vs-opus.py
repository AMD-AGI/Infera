#!/usr/bin/env python3
"""Op-level check of the P3 overlay against SGLang's OPUS sparse prefill on identical inputs (SGLang image, 1 GPU).

Builds random bf16 workspaces (compressed main + SWA extend) and padded index lists, turns them into CSRs with SGLang's own
combined_to_csr (capacity buffers, as in the engine), then runs
  ref = opus_sparse_prefill(q, comp, topk_csr, sink, scale, extend_kv=swa, extend_csr=swa_csr)   (today's path)
  p3  = the overlay helper (aiter sparse_mla_fwd, e4m3 workspaces, fp8 dots)
  p3b = same helper with dot_precision bf16 on bf16 workspaces (isolates sink/CSR semantics from fp8 error)
and reports ms/call and max-abs / rel-L2 of p3, p3b vs ref. Also the SWA-only (ratio 0) form.
Usage: python3 p3_vs_opus.py [--q 16384] [--heads 64] [--topk 512] [--win 128] [--rows 65536]
"""
import argparse, json, math
import torch

p = argparse.ArgumentParser()
p.add_argument("--q", type=int, default=16384)
p.add_argument("--heads", type=int, default=64)
p.add_argument("--topk", type=int, default=512)
p.add_argument("--win", type=int, default=128)
p.add_argument("--rows", type=int, default=65536)
p.add_argument("--iters", type=int, default=10)
p.add_argument("--out", default="")
a = p.parse_args()

from sglang.kernels.ops.attention.dsv4.opus_sparse_prefill_hip import combined_to_csr, opus_sparse_prefill
from aiter.ops.triton.attention.sparse_mla import sparse_mla_fwd

torch.manual_seed(0)
dev, D, C, H = "cuda", 512, a.q, a.heads
q = (torch.randn(C, H, D, device=dev) * 0.5).to(torch.bfloat16)
comp = (torch.randn(a.rows, D, device=dev) * 0.5).to(torch.bfloat16)
swa = (torch.randn(a.rows, D, device=dev) * 0.5).to(torch.bfloat16)
sink = torch.randn(H, device=dev, dtype=torch.float32) * 0.1
scale = 1.0 / math.sqrt(D)


def padded(width):  # [C, width] indices with ragged lengths and -1 padding, like the engine's combined lists
    idx = torch.randint(0, a.rows, (C, width), device=dev, dtype=torch.int32)
    lens = torch.randint(width // 2, width + 1, (C,), device=dev, dtype=torch.int32)
    cols = torch.arange(width, device=dev)[None, :]
    idx = torch.where(cols < lens[:, None], idx, torch.full_like(idx, -1))
    return idx.contiguous(), lens


topk_csr = combined_to_csr(*padded(a.topk), 0, a.rows)
swa_csr = combined_to_csr(*padded(a.win), 0, a.rows)
one = torch.ones(1, device=dev, dtype=torch.float32)


def e4m3(x):
    return x.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(x.shape[0], 1, x.shape[-1])


def helper(kv, csr, ext_kv=None, ext_csr=None, fp8=True):  # same body as the overlay's _p3_fp8_sparse_prefill
    conv = e4m3 if fp8 else (lambda x: x.view(x.shape[0], 1, x.shape[-1]))
    indices, indptr = csr
    kw = dict(kv_lora_rank=512, qk_rope_head_dim=0, dot_precision="fp8" if fp8 else "bf16",
              attn_sink=sink, has_invalid=False, kv_splits=1)
    if fp8:
        kw["kv_scale"] = one
    if ext_kv is not None:
        kw.update(extra_kv=conv(ext_kv), extra_indptr=ext_csr[1], extra_indices=ext_csr[0])
        if fp8:
            kw["extra_kv_scale"] = one
    return sparse_mla_fwd(q.contiguous(), conv(kv), indptr, indices, scale, **kw)[0]


cases = {
    "two_seg": (lambda: opus_sparse_prefill(q, comp, topk_csr, sink, scale, extend_kv=swa, extend_csr=swa_csr),
                lambda: helper(comp, topk_csr, swa, swa_csr, True),
                lambda: helper(comp, topk_csr, swa, swa_csr, False)),
    "swa_only": (lambda: opus_sparse_prefill(q, swa, swa_csr, sink, scale),
                 lambda: helper(swa, swa_csr, None, None, True),
                 lambda: helper(swa, swa_csr, None, None, False)),
}


def timed(fn):
    for _ in range(3):
        o = fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(a.iters):
        o = fn()
    e.record(); torch.cuda.synchronize()
    return o.float(), s.elapsed_time(e) / a.iters


res = {"shape": vars(a)}
for name, (fr, fp3, fp3b) in cases.items():
    r = {}
    try:
        ref, r["opus_ms"] = timed(fr)
    except Exception as ex:
        res[name] = {"opus_error": f"{type(ex).__name__}: {str(ex)[:300]}"}
        continue
    for tag, fn in (("p3", fp3), ("p3_bf16", fp3b)):
        try:
            out, ms = timed(fn)
            d = out[..., : ref.shape[-1]] - ref
            r[tag] = dict(ms=ms, max_abs=d.abs().max().item(), rel_l2=(d.norm() / ref.norm()).item())
        except Exception as ex:
            r[tag] = {"error": f"{type(ex).__name__}: {str(ex)[:300]}"}
    res[name] = r
print(json.dumps(res, indent=1))
if a.out:
    open(a.out, "w").write(json.dumps(res, indent=1))
