"""1-GPU microbench of the DSA sparse-MLA prefill forward (ROCm triton backend) at the GLM-5.2-MXFP4 prefill shape:
TP1 -> 64 query heads, d_v 512 + rope 64 = 576-byte FP8 KV rows, top-k 2048, one 8192-token chunked-prefill batch,
indices into a production-sized KV pool (default 10.74M rows = 6.2 GB per layer, > 2 GB so 64-bit offsets matter).

Needs the patches-smla copy of sglang/kernels/ops/attention/dsa/triton_sparse_mla.py mounted (the .sh does it); the
default behaviour of that file is unchanged, it only adds explicit-config and compact-KV entry points.

Variants (time per call, CUDA events, caches flushed between calls unless --no-flush):
  prod                 triton_sparse_mla_fwd(...) exactly as dsa_backend calls it (physical indices, autotuned)
  big/BN,W,S[,ac]      the same single-pass kernel pinned to BLOCK_N / num_warps / num_stages [/ async copy], big pool
  transform/paged      the PAGED top-k transform prod runs before the kernel (logical -> physical through page_table_1)
  transform/ragged     the RAGGED one that replaces it (logical + request offset; torch, as dsa_backend's unfused path)
  gather/torch|triton  copy the batch's sum(ctx) KV rows into a compact (< 2 GB) buffer
  ragged/default       triton_sparse_mla_fwd_ragged = gather + single-pass kernel on the compact KV (i32 offsets,
                       _RAGGED_DEFAULT_CFG or SGLANG_SMLA_RAGGED_CFG) -- the end-to-end replacement for prod
  compact/BN,W,S[,ac][,i64]  kernel only on the pre-gathered compact KV
  compact/auto         kernel only, autotuned under its own key (SEQ_BUCKET=2)
Each output is compared with prod: max|diff| (bf16 outputs; ~0 / a few bf16 ulps expected, larger = broken config),
and for prod and the fastest compact variant also against an fp32 torch reference on --ref-rows query rows.

  python3 bench_sparse_mla_prefill.py [--ctx 500000] [--ctx 131072,131072,131072,131072] [--sweep quick|full|none]
"""

import argparse
import itertools
import math
import os
import sys
import time

import torch

from sglang.kernels.ops.attention.dsa import triton_sparse_mla as tsm
from sglang.kernels.ops.attention.dsa.transform_index import transform_index_page_table_prefill

ap = argparse.ArgumentParser()
ap.add_argument("--seq", type=int, default=8192, help="new tokens in the batch (split evenly over the requests)")
ap.add_argument("--ctx", action="append", default=None,
                help="comma list of per-request KV lengths (incl. this chunk); repeat for more scenarios")
ap.add_argument("--pool-rows", type=int, default=10_740_000, help="KV pool rows (production PP rank: ~10.74M)")
ap.add_argument("--heads", type=int, default=64)
ap.add_argument("--topk", type=int, default=2048)
ap.add_argument("--overlap", type=float, default=0.7,
                help="share of each row's top-k drawn from a per-request hot set (adjacent queries pick similar keys)")
ap.add_argument("--q-dtype", default="bf16", choices=["bf16", "fp8"])
ap.add_argument("--sm-scale", type=float, default=1.0 / math.sqrt(192))
ap.add_argument("--iters", type=int, default=20)
ap.add_argument("--warmup", type=int, default=3)
ap.add_argument("--no-flush", action="store_true", help="do not evict L2/MALL between calls")
ap.add_argument("--sweep", default="quick", choices=["none", "quick", "full"])
ap.add_argument("--ref-rows", type=int, default=32, help="query rows checked against an fp32 torch reference (0 = off)")
a = ap.parse_args()
scenarios = a.ctx or ["500000"]

if not hasattr(tsm, "triton_sparse_mla_fwd_ragged"):
    sys.exit("patched triton_sparse_mla.py (patches-smla) is not mounted")

dev = "cuda"
torch.manual_seed(0)
fp8 = torch.float8_e4m3fnuz if tsm._IS_FNUZ else torch.float8_e4m3fn
H, DV, DT, DIM, TOPK = a.heads, 512, 64, 576, a.topk
props = torch.cuda.get_device_properties(0)
print(f"device {props.name} ({getattr(props, 'gcnArchName', '?')}), {props.multi_processor_count} CUs; "
      f"torch {torch.__version__}; triton {__import__('triton').__version__}; "
      f"SGLANG_SMLA_* env: {[k + '=' + v for k, v in os.environ.items() if k.startswith('SGLANG_SMLA')]}")

t0 = time.time()
kv = torch.empty(a.pool_rows, 1, DIM, device=dev, dtype=fp8)
kv.view(torch.uint8).random_(0, 0x40)  # finite non-negative e4m3 values below 2, no temporaries
print(f"KV pool {a.pool_rows} rows x {DIM} B = {kv.numel() / 1e9:.2f} GB (> 2 GB: {kv.numel() > tsm._I32_MAX}), "
      f"filled in {time.time() - t0:.1f} s")
flush_buf = None if a.no_flush else torch.empty(1 << 30, device=dev, dtype=torch.uint8)


def bench(fn):
    out = None
    for _ in range(a.warmup):
        out = fn()
    torch.cuda.synchronize()
    tot = 0.0
    for _ in range(a.iters):
        if flush_buf is not None:
            flush_buf.zero_()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        out = fn()
        e1.record()
        e1.synchronize()
        tot += e0.elapsed_time(e1)
    return tot / a.iters, out


def as_out(x):
    return x[0] if isinstance(x, tuple) else x


def make_inputs(ctx_list):
    """Logical top-k (causal, overlapping within a request), its physical and ragged forms, page tables."""
    reqs = len(ctx_list)
    ext = [a.seq // reqs] * reqs
    ext[-1] += a.seq - sum(ext)
    total_ctx = sum(ctx_list)
    assert total_ctx <= a.pool_rows, "pool smaller than the batch's contexts"
    assert all(c >= e for c, e in zip(ctx_list, ext))
    # Each request's tokens live at random pool rows (a real pool after hours of radix-cache churn).
    perm = torch.randperm(a.pool_rows, device=dev)[:total_ctx].to(torch.int32)
    cu = [0]
    for c in ctx_list:
        cu.append(cu[-1] + c)
    max_ctx = max(ctx_list)
    page_table = torch.zeros(reqs, max_ctx, dtype=torch.int32, device=dev)
    logical = torch.empty(a.seq, TOPK, dtype=torch.int32, device=dev)
    offsets = torch.empty(a.seq, 1, dtype=torch.int32, device=dev)
    row = 0
    for r, (c, e) in enumerate(zip(ctx_list, ext)):
        page_table[r, :c] = perm[cu[r]:cu[r + 1]]
        pos = torch.arange(c - e, c, device=dev, dtype=torch.int64)  # query positions; key j <= pos is visible
        u = torch.rand(e, TOPK, device=dev)
        lim = (pos + 1).unsqueeze(1).to(torch.float32)
        rnd = torch.minimum((u * lim).to(torch.int64), (pos.unsqueeze(1)))
        n_hot = int(a.overlap * TOPK)
        if n_hot:
            hot = torch.randint(0, c - e + 1, (n_hot,), device=dev)  # shared hot keys from the cached prefix
            rnd[:, :n_hot] = hot
        if pos[0] + 1 < TOPK:  # short contexts: real top-k pads with -1
            rnd = torch.where(torch.arange(TOPK, device=dev)[None, :] <= pos[:, None], rnd, -1)
        logical[row:row + e] = rnd.to(torch.int32)
        offsets[row:row + e] = cu[r]
        row += e
    phys = transform_index_page_table_prefill(page_table, logical, ext, page_size=1)
    ragged = torch.where(logical >= 0, logical + offsets, logical).contiguous()
    kv_rows = perm  # requests concatenated in order = page_table_1_flattened
    return ext, page_table, logical, offsets, phys, ragged, kv_rows


def torch_ref(qn, qr, kv_src, idx_rows, rows):
    """fp32 sparse attention for the given query rows (kv rows gathered by idx)."""
    outs = []
    for t in rows:
        ids = idx_rows[t]
        valid = ids >= 0
        k = kv_src[ids.clamp(min=0).long(), 0].float()  # [topk, 576]
        q = torch.cat([qn[t], qr[t]], dim=-1).float()  # [H, 576]
        s = (q @ k.t()) * a.sm_scale
        s = s.masked_fill(~valid[None, :], float("-inf"))
        p = torch.softmax(s, dim=-1)
        outs.append(p @ k[:, :DV])
    return torch.stack(outs)


QUICK = [(32, 2, 2), (32, 4, 2), (64, 2, 2), (64, 4, 2), (64, 4, 1), (32, 2, 1), (16, 2, 2), (32, 8, 2),
         (64, 8, 2), (64, 4, 3), (32, 4, 3)]
FULL = list(itertools.product((16, 32, 64), (1, 2, 4, 8), (1, 2, 3)))

for sc in scenarios:
    ctx_list = [int(x) for x in sc.split(",") if x]
    ext, page_table, logical, offsets, phys, ragged, kv_rows = make_inputs(ctx_list)
    q = (torch.randn(a.seq, H, DV + DT, device=dev) * 0.5).to(torch.bfloat16 if a.q_dtype == "bf16" else fp8)
    q_nope, q_rope = q[..., :DV], q[..., DV:]  # strided views, as dsa_backend passes them
    total_ctx = sum(ctx_list)
    gbytes = a.seq * TOPK * DIM / 1e9
    tflop = 2.0 * a.seq * H * TOPK * (DIM + DV) / 1e12
    print(f"\n=== ctx {ctx_list} (extend {ext}), seq {a.seq}, H {H}, topk {TOPK}, overlap {a.overlap}, q {a.q_dtype}; "
          f"gathered KV per call {gbytes:.2f} GB, {tflop:.2f} TFLOP; compact KV {total_ctx * DIM / 1e9:.3f} GB "
          f"(fits i32: {tsm.ragged_kv_fits_i32(total_ctx, kv)}); flush {flush_buf is not None}")
    rows = []

    def report(name, t, out=None, ref=None, extra=""):
        d = ""
        if out is not None and ref is not None:
            d = f"max|diff| vs prod {(as_out(out).float() - ref).abs().max().item():.4g}"
        print(f"{name:30s} {t:8.3f} ms  {gbytes / t:6.2f} TB/s  {tflop / t * 1e3:6.0f} TFLOPS  {d} {extra}", flush=True)
        rows.append((name, t))

    maxlen = min(max(ctx_list), TOPK)
    prod_fn = lambda: tsm.triton_sparse_mla_fwd(q_nope, q_rope, kv, phys.unsqueeze(1), a.sm_scale, DV,
                                                topk_length=None, max_topk_length=maxlen)
    t_prod, ref = bench(prod_fn)
    ref = as_out(ref).float()
    k = tsm._sparse_mla_fwd_split_dim_kernel
    report("prod", t_prod, extra=f"autotune pick: {getattr(k, 'best_config', None)}")

    t_tp, _ = bench(lambda: transform_index_page_table_prefill(page_table, logical, ext, page_size=1))
    report("transform/paged", t_tp)
    t_tr, _ = bench(lambda: torch.where(logical >= 0, logical + offsets, logical))
    report("transform/ragged", t_tr)

    t_gt, kv_c_t = bench(lambda: tsm.sparse_mla_gather_kv_rows(kv, kv_rows, method="torch"))
    report("gather/torch", t_gt, extra=f"{2 * total_ctx * DIM / t_gt / 1e9:.2f} TB/s copy")
    t_gk, kv_c = bench(lambda: tsm.sparse_mla_gather_kv_rows(kv, kv_rows, method="triton"))
    same = torch.equal(kv_c.view(torch.uint8), kv_c_t.view(torch.uint8))
    report("gather/triton", t_gk, extra=f"{2 * total_ctx * DIM / t_gk / 1e9:.2f} TB/s copy; equals torch: {same}")
    del kv_c_t

    t_rd, out = bench(lambda: tsm.triton_sparse_mla_fwd_ragged(q_nope, q_rope, kv, kv_rows, ragged, a.sm_scale, DV))
    report("ragged/default (gather+kern)", t_rd, out, ref,
           extra=f"cfg {os.environ.get(tsm._RAGGED_CFG_ENV) or tsm._RAGGED_DEFAULT_CFG}")

    def compact(cfg, i32=True, seq_bucket=tsm._SEQ_BUCKET_RAGGED):
        return lambda: tsm._triton_sparse_mla_fwd_single(q_nope, q_rope, kv_c, ragged, a.sm_scale, DV,
                                                         cfg=cfg, i32_page=i32, seq_bucket=seq_bucket)

    def big(cfg):
        return lambda: tsm._triton_sparse_mla_fwd_single(q_nope, q_rope, kv, phys, a.sm_scale, DV, cfg=cfg)

    variants = []
    if a.sweep != "none":
        grid = QUICK if a.sweep == "quick" else FULL
        variants += [(f"big/{bn},{w},{s}", big((bn, w, s, None))) for bn, w, s in grid]
        variants += [(f"compact/{bn},{w},{s}", compact((bn, w, s, None))) for bn, w, s in grid]
        variants += [(f"compact/{bn},{w},{s},ac1", compact((bn, w, s, True))) for bn, w, s in grid]
        i64_grid = grid if a.sweep == "full" else [(32, 2, 2), (64, 4, 2), (64, 2, 2)]
        variants += [(f"compact/{bn},{w},{s},i64", compact((bn, w, s, None), i32=False)) for bn, w, s in i64_grid]
    variants.append(("compact/auto", compact(None)))
    best_compact = None
    for name, fn in variants:
        try:
            t, out = bench(fn)
        except Exception as e:  # out of resources etc.
            print(f"{name:30s} failed: {type(e).__name__}: {str(e).splitlines()[0][:160]}", flush=True)
            continue
        extra = ""
        if name == "compact/auto":
            extra = f"autotune pick: {getattr(k, 'best_config', None)}"
        report(name, t, out, ref, extra=extra)
        diff = (as_out(out).float() - ref).abs().max().item()
        if name.startswith("compact/") and diff < 0.05 and (best_compact is None or t < best_compact[1]):
            best_compact = (name, t, fn)
        del out

    if a.ref_rows:
        rsel = torch.linspace(0, a.seq - 1, a.ref_rows, device="cpu").long().tolist()
        r_ref = torch_ref(q_nope, q_rope, kv, phys, rsel)
        print(f"fp32 torch reference on {a.ref_rows} query rows: prod max|diff| "
              f"{(ref[rsel] - r_ref).abs().max().item():.4g} (ref max|out| {r_ref.abs().max().item():.3g})")
        if best_compact is not None:
            _, o = bench(best_compact[2])
            print(f"  {best_compact[0]} max|diff| {(as_out(o).float()[rsel] - r_ref).abs().max().item():.4g}")
            del o

    rows.sort(key=lambda x: x[1])
    kern = [r for r in rows if r[0].startswith(("prod", "big/", "compact/", "ragged/"))]
    print("fastest: " + ", ".join(f"{n} {t:.3f} ms (x{t_prod / t:.2f})" for n, t in kern[:6]))
    if best_compact is not None:
        e2e = best_compact[1] + t_gk + t_tr
        print(f"end-to-end estimate, best correct compact kernel {best_compact[0]}: gather {t_gk:.3f} + ragged "
              f"transform {t_tr:.3f} + kernel {best_compact[1]:.3f} = {e2e:.3f} ms vs prod {t_prod:.3f} + paged "
              f"transform {t_tp:.3f} = {t_prod + t_tp:.3f} ms  (x{(t_prod + t_tp) / e2e:.2f})")
    del kv_c, q, phys, ragged, logical, page_table
    torch.cuda.empty_cache()
