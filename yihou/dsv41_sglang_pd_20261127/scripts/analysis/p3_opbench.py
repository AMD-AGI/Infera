#!/usr/bin/env python3
"""P3 op bench: aiter sparse_mla_fwd at the SGLang P full-layer shape, three cache forms, synthetic data.

  A  bf16 workspace [R,1,512], bf16 dots          (what OPUS/P0 compute on, roughly)
  B  fp8_scalar e4m3 workspace [R,1,512] unit scale, dot_precision="fp8"   (P3 = vLLM's argument set)
  C  fp8_scalar e4m3 workspace, dot_precision="bf16"                       (isolates the dot precision)

Two segments like the DSv4 encoder full layer: top-k (default 512) compressed rows + SWA window (default 128) rows, attn sink,
inverse RoPE on output. Reports ms per call (CUDA events) and error of B/C vs A (max abs, mean abs, rel-L2).
Usage (in the SGLang image, one GPU): python3 p3_opbench.py [--q 16384] [--heads 64] [--topk 512] [--win 128] [--iters 20]
"""
import argparse, json, math, sys
import torch

p = argparse.ArgumentParser()
p.add_argument("--q", type=int, default=16384)
p.add_argument("--heads", type=int, default=64)
p.add_argument("--topk", type=int, default=512)
p.add_argument("--win", type=int, default=128)
p.add_argument("--rows", type=int, default=262144, help="workspace rows per segment")
p.add_argument("--iters", type=int, default=20)
p.add_argument("--warm", type=int, default=5)
p.add_argument("--out", default="")
p.add_argument("--no-invrope", action="store_true", help="omit the inverse-RoPE epilogue (aiter image refuses it for fp8_scalar)")
a = p.parse_args()

from aiter.ops.triton.attention.sparse_mla import sparse_mla_fwd  # noqa: E402

torch.manual_seed(0)
dev = "cuda"
D = 512
C, H = a.q, a.heads
q = (torch.randn(C, H, D, device=dev) * 0.5).to(torch.bfloat16)
kv_main = (torch.randn(a.rows, 1, D, device=dev) * 0.5).to(torch.bfloat16)
kv_win = (torch.randn(a.rows, 1, D, device=dev) * 0.5).to(torch.bfloat16)
idx_main = torch.randint(0, a.rows, (C, a.topk), device=dev, dtype=torch.int32).reshape(-1).contiguous()
idx_win = torch.randint(0, a.rows, (C, a.win), device=dev, dtype=torch.int32).reshape(-1).contiguous()
ptr_main = (torch.arange(C + 1, device=dev, dtype=torch.int32) * a.topk).contiguous()
ptr_win = (torch.arange(C + 1, device=dev, dtype=torch.int32) * a.win).contiguous()
sink = torch.zeros(H, device=dev, dtype=torch.float32)
pos = torch.randint(0, 100000, (C,), device=dev, dtype=torch.int64)
inv_freq = 1.0 / (10000 ** (torch.arange(0, 32, device=dev, dtype=torch.float32) / 32))
ang = torch.arange(131072, device=dev, dtype=torch.float32)[:, None] * inv_freq[None, :]
cos_sin = torch.cat([ang.cos(), ang.sin()], dim=1).contiguous()  # [P, 64]
scale = 1.0 / math.sqrt(D)
one = torch.ones(1, device=dev, dtype=torch.float32)
f8 = torch.float8_e4m3fn
kv_main8, kv_win8 = kv_main.to(f8), kv_win.to(f8)


def run(form):
    common = dict(kv_lora_rank=D, qk_rope_head_dim=0, attn_sink=sink, has_invalid=False,
                  extra_indptr=ptr_win, extra_indices=idx_win)
    if not a.no_invrope:
        common.update(inv_rope_positions=pos, inv_rope_cos_sin_cache=cos_sin)
    if form == "A":
        return sparse_mla_fwd(q, kv_main, ptr_main, idx_main, scale, extra_kv=kv_win, dot_precision="bf16", **common)[0]
    prec = "fp8" if form == "B" else "bf16"
    return sparse_mla_fwd(q, kv_main8, ptr_main, idx_main, scale, kv_scale=one, extra_kv=kv_win8, extra_kv_scale=one,
                          dot_precision=prec, **common)[0]


res = {"shape": vars(a)}
outs = {}
for form in ("A", "B", "C"):
    try:
        for _ in range(a.warm):
            o = run(form)
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(a.iters):
            o = run(form)
        e.record(); torch.cuda.synchronize()
        res[form] = {"ms": s.elapsed_time(e) / a.iters}
        outs[form] = o.float()
    except Exception as ex:  # report and keep going: availability of each form is itself a result
        res[form] = {"error": f"{type(ex).__name__}: {str(ex)[:300]}"}
ref = outs.get("A")
for form in ("B", "C"):
    if ref is not None and form in outs:
        d = (outs[form] - ref)
        res[form].update(max_abs=d.abs().max().item(), mean_abs=d.abs().mean().item(),
                         rel_l2=(d.norm() / ref.norm()).item())
print(json.dumps(res, indent=1))
if a.out:
    open(a.out, "w").write(json.dumps(res, indent=1))
