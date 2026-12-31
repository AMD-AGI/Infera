#!/usr/bin/env python3
"""1-GPU sanity + micro-benchmark of the MXFP4 DSA indexer K cache (patches-fp4idx).

Runs inside the sglang container (needs the image's sglang + aiter, one gfx950 GPU),
with patches-fp4idx mounted or on PYTHONPATH (it imports
sglang.kernels.ops.attention.dsa.fp4_index_hip, unchanged in its kernels).

For GLM-5.2's indexer shape (32 heads x 128, top-2048) on random keys/queries it
builds, from the same bf16 q / k (optionally Hadamard-rotated, as production):
  * the fp32 reference logits  sum_h w_h * relu(q_h . k)
  * the FP8 path  (ue8m0 per-128 block FP8 q / k; AITER paged logits on the
    preshuffled cache for decode / verify, aiter fp8_mqa_logits for prefill)
  * the FP4 path  (store_fp4_index_k + indexer_q_fp4_head_gate; AITER FlyDSL
    fp4_rowgroup for decode / verify, fp4_prefill over gathered keys for prefill)
and reports top-k recall vs the reference (and FP4 vs FP8), logits correlation, and
kernel times (FP8 vs FP4). Exit code 1 if FP4 top-k recall falls well below FP8's.

  python3 scripts/bench_fp4idx.py                       # defaults: decode + verify + prefill
  python3 scripts/bench_fp4idx.py --ctx 32768,131072 --prefill-prefix 65536
"""

from __future__ import annotations

import argparse
import math
import sys
import time

import torch

HEADS, DIM, PAGE = 32, 128, 64


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------- data


def hadamard(x: torch.Tensor) -> torch.Tensor:
    try:
        from fast_hadamard_transform import hadamard_transform

        return hadamard_transform(x.contiguous(), scale=DIM**-0.5)
    except ImportError:
        h = torch.ones(1, 1, device=x.device, dtype=torch.float32)
        while h.shape[0] < DIM:
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        return (x.float() @ h * DIM**-0.5).to(x.dtype)


def make_keys(n: int, gen, rotate: bool, outlier_channels: int) -> torch.Tensor:
    k = torch.randn(n, DIM, generator=gen, device="cuda")
    if outlier_channels:
        # LayerNorm'd keys still carry a few large channels; Hadamard spreads them
        k[:, :outlier_channels] *= 8.0
    k = k.to(torch.bfloat16)
    return hadamard(k) if rotate else k


def make_queries(
    rows: int, keys_per_row, gen, rotate: bool, planted: float, outlier_channels: int
):
    """queries [rows, H, D] bf16; with planted > 0 each row's heads lean towards
    the mean of a few hundred of its keys, so the top-k has a real head."""
    q = torch.randn(rows, HEADS, DIM, generator=gen, device="cuda")
    if outlier_channels:
        q[..., :outlier_channels] *= 2.0
    q = q.to(torch.bfloat16)
    if rotate:
        q = hadamard(q.view(-1, DIM)).view(rows, HEADS, DIM)
    if planted > 0:
        # in the keys' (already rotated) frame
        q = q.float()
        for r in range(rows):
            keys = keys_per_row(r)
            idx = torch.randint(0, keys.shape[0], (256,), generator=gen, device="cuda")
            q[r] += planted * keys[idx].float().mean(0) * math.sqrt(256)
        q = q.to(torch.bfloat16)
    return q


def make_gate(rows: int, gen) -> torch.Tensor:
    return (torch.randn(rows, HEADS, generator=gen, device="cuda") * 2.0).to(
        torch.bfloat16
    )


def gate_weights(gate: torch.Tensor, softmax_scale: float) -> torch.Tensor:
    # the bf16 rounding point after the heads**-0.5 scale, as both paths keep it
    return (gate.float() * HEADS**-0.5).to(torch.bfloat16).float() * softmax_scale


def ref_logits(q, k, w, budget_bytes=2 << 30) -> torch.Tensor:
    """fp32 sum_h w[r, h] * relu(q[r, h] . k[j]) for rows q [R, H, D] over k [N, D]."""
    out = torch.empty(q.shape[0], k.shape[0], device=q.device, dtype=torch.float32)
    kf = k.float()
    step = max(1, budget_bytes // (HEADS * k.shape[0] * 4))
    for r0 in range(0, q.shape[0], step):
        r1 = min(q.shape[0], r0 + step)
        s = torch.einsum("rhd,nd->rhn", q[r0:r1].float(), kf).relu_()
        out[r0:r1] = torch.einsum("rhn,rh->rn", s, w[r0:r1])
    return out


# ---------------------------------------------------------------- FP8 helpers


def fp8_dtype():
    try:
        from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype as d

        return d
    except Exception:  # noqa: BLE001
        return torch.float8_e4m3fn


def ue8m0_quant(x: torch.Tensor, dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """x [..., 128] -> (fp8, power-of-two scale [..., 1]) as act_quant(ue8m0) does."""
    fmax = torch.finfo(dtype).max
    amax = x.float().abs().amax(-1, keepdim=True).clamp_min(1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(amax / fmax)))
    return (x.float() / scale).to(dtype), scale


def time_ms(fn, iters: int) -> float:
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def topk_recall(a: torch.Tensor, b: torch.Tensor, lens: torch.Tensor, k: int) -> float:
    """mean |topk(a) & topk(b)| / k over rows longer than k (cols >= len masked)."""
    rows = (lens > k).nonzero().flatten()
    if rows.numel() == 0:
        return float("nan")
    cols = torch.arange(a.shape[1], device=a.device)
    tot = 0.0
    for r0 in range(0, rows.numel(), 64):
        rr = rows[r0 : r0 + 64]
        mask = cols[None, :] >= lens[rr, None]
        ia = a[rr].masked_fill(mask, -float("inf")).topk(k, dim=1).indices
        ib = b[rr].masked_fill(mask, -float("inf")).topk(k, dim=1).indices
        hit = torch.zeros(rr.numel(), a.shape[1], device=a.device, dtype=torch.bool)
        hit.scatter_(1, ia, True)
        tot += hit.gather(1, ib).sum().item()
    return tot / (rows.numel() * k)


def corr(a: torch.Tensor, b: torch.Tensor, lens: torch.Tensor) -> float:
    cols = torch.arange(a.shape[1], device=a.device)
    m = cols[None, :] < lens[:, None]
    x, y = a[m].double(), b[m].double()
    x, y = x - x.mean(), y - y.mean()
    return (x @ y / (x.norm() * y.norm())).item()


# ---------------------------------------------------------------- decode / verify


def bench_decode(args, ctx: int, next_n: int, gen) -> dict:
    from sglang.kernels.ops.attention.dsa import fp4_index_hip as f4

    B = args.decode_batch
    rows = B * next_n
    softmax_scale = DIM**-0.5
    pages_per_req = -(-ctx // PAGE)
    total_pages = B * pages_per_req + 1
    # each request's keys on shuffled pages (page 0 unused, as the pool reserves it)
    perm = torch.randperm(total_pages - 1, generator=gen, device="cuda") + 1
    tables = perm[: B * pages_per_req].view(B, pages_per_req).to(torch.int32)
    keys = make_keys(B * ctx, gen, not args.no_hadamard, args.outliers).view(B, ctx, DIM)
    slots = (
        tables.long()[:, :, None] * PAGE + torch.arange(PAGE, device="cuda")
    ).view(B, -1)[:, :ctx]
    # row j of request b sees ctx - next_n + 1 + j keys (verify); decode: ctx
    lens = (
        torch.arange(next_n, device="cuda")[None, :].expand(B, next_n) + ctx - next_n + 1
    ).reshape(-1).to(torch.int32)
    q = make_queries(
        rows,
        lambda r: keys[r // next_n, : int(lens[r])],
        gen,
        not args.no_hadamard,
        args.planted,
        args.outliers,
    )
    gate = make_gate(rows, gen)
    w = gate_weights(gate, softmax_scale)
    max_len = pages_per_req * PAGE

    ref = torch.full((rows, max_len), -float("inf"), device="cuda")
    for b in range(B):
        r = slice(b * next_n, (b + 1) * next_n)
        ref[r, :ctx] = ref_logits(q[r], keys[b], w[r])
    out = {"ctx": ctx, "next_n": next_n, "rows": rows}

    # ---- FP4: store, quantize, row-group logits
    payload = torch.zeros(total_pages, f4.PAYLOAD_PAGE_BYTES, dtype=torch.uint8, device="cuda")
    scale = torch.zeros(total_pages, f4.SCALE_PAGE_BYTES, dtype=torch.uint8, device="cuda")
    f4.store_fp4_index_k(keys.view(-1, DIM), payload, scale, slots.reshape(-1).contiguous())
    q4, w4 = f4.indexer_q_fp4_head_gate(q.contiguous(), gate, softmax_scale)
    starts = torch.arange(0, rows + 1, next_n, dtype=torch.int32, device="cuda")
    # the decode graphs' full-width table (req_to_token row / 64) and the exact one
    wide = torch.zeros(B, args.graph_cols, dtype=torch.int32, device="cuda")
    wide[:, :pages_per_req] = tables

    def fp4_call(tbl):
        return f4.fp4_paged_mqa_logits(q4, w4.squeeze(-1), payload, scale, tbl, starts, lens, max_len)

    l4 = fp4_call(tables.contiguous())
    l4w = fp4_call(wide)
    out["fp4_vs_ref_recall"] = topk_recall(l4, ref, lens, args.topk)
    out["fp4_corr"] = corr(l4, ref, lens)
    cols = torch.arange(max_len, device="cuda")
    valid = cols[None, :] < lens[:, None]
    out["fp4_wide_table_equal"] = bool(torch.equal(l4[valid], l4w[valid]))
    out["fp4_ms"] = time_ms(lambda: fp4_call(wide), args.iters)

    # ---- FP8: preshuffled cache, ue8m0 q, AITER paged logits (decode) / verify
    try:
        from aiter.ops.cache import indexer_k_quant_and_cache

        from sglang.kernels.ops.attention.dsa import (
            aiter_paged_mqa_logits,
            aiter_paged_mqa_logits_persistent_schedule,
            aiter_paged_mqa_logits_verify,
        )

        dt = fp8_dtype()
        buf = torch.zeros(total_pages, PAGE * 132, dtype=torch.uint8, device="cuda")
        kv_cache = buf.view(-1, PAGE, 132).view(dt)
        indexer_k_quant_and_cache(
            keys.view(-1, DIM).contiguous(), kv_cache, slots.reshape(-1).contiguous(), 128, "ue8m0", preshuffle=True
        )
        q8, qs = ue8m0_quant(q, dt)
        w8 = (w * qs.squeeze(-1)).contiguous()
        kv4d = kv_cache.view(total_pages, PAGE, 1, 132)
        if next_n == 1:
            sched = aiter_paged_mqa_logits_persistent_schedule(lens, max_len)

            def fp8_call():
                return aiter_paged_mqa_logits(
                    q8, kv4d, w8, lens, tables, max_len, preshuffle=True, kv_block_size=PAGE,
                    persistent_schedule=sched,
                )
        else:
            req_lens = lens.view(B, next_n)[:, -1].contiguous()

            def fp8_call():
                return aiter_paged_mqa_logits_verify(
                    q8, kv4d, w8, req_lens, tables, max_len, q_offset=rows, B=B, next_n=next_n,
                    kv_block_size=PAGE,
                )

        l8 = fp8_call()
        out["fp8_vs_ref_recall"] = topk_recall(l8, ref, lens, args.topk)
        out["fp4_vs_fp8_recall"] = topk_recall(l4, l8, lens, args.topk)
        out["fp8_corr"] = corr(l8, ref, lens)
        out["fp8_ms"] = time_ms(fp8_call, args.iters)
    except Exception as e:  # noqa: BLE001
        out["fp8_error"] = f"{type(e).__name__}: {e}"
    return out


# ---------------------------------------------------------------- prefill


def bench_prefill(args, prefix: int, gen) -> dict:
    from sglang.kernels.ops.attention.dsa import fp4_index_hip as f4

    R = args.prefill_rows
    N = prefix + R
    softmax_scale = DIM**-0.5
    pages = -(-N // PAGE)
    total_pages = pages + 1
    table = (torch.randperm(total_pages - 1, generator=gen, device="cuda")[:pages] + 1).to(torch.int32)
    keys = make_keys(N, gen, not args.no_hadamard, args.outliers)
    slots = (table.long()[:, None] * PAGE + torch.arange(PAGE, device="cuda")).view(-1)[:N]
    ks = torch.zeros(R, dtype=torch.int32, device="cuda")
    ke = (torch.arange(R, device="cuda") + prefix + 1).to(torch.int32)
    sample = torch.linspace(0, R - 1, args.prefill_check_rows, device="cuda").long()
    q = make_queries(R, lambda r: keys[: prefix + r + 1], gen, not args.no_hadamard, 0.0, args.outliers)
    if args.planted > 0:  # planted signal on the checked rows only (cheap)
        for r in sample.tolist():
            idx = torch.randint(0, prefix + r + 1, (256,), generator=gen, device="cuda")
            q[r] = (q[r].float() + args.planted * keys[idx].float().mean(0) * 16).to(torch.bfloat16)
    gate = make_gate(R, gen)
    w = gate_weights(gate, softmax_scale)
    lens_s = ke[sample]
    ref = ref_logits(q[sample], keys, w[sample])
    out = {"prefix": prefix, "rows": R}

    # ---- FP4: store into pages, gather + stage (fp4_dcp_gather_index_k at DCP1), fp4_prefill
    payload = torch.zeros(total_pages, f4.PAYLOAD_PAGE_BYTES, dtype=torch.uint8, device="cuda")
    scale = torch.zeros(total_pages, f4.SCALE_PAGE_BYTES, dtype=torch.uint8, device="cuda")
    f4.store_fp4_index_k(keys, payload, scale, slots.contiguous())
    lens_req = torch.tensor([N], dtype=torch.int32, device="cuda")

    def fp4_keys():
        rows = f4.gather_fp4_index_k_rows(payload, scale, table[None, :].contiguous(), lens_req, N, N)
        return f4.stage_fp4_index_k_rows(rows)

    k4 = fp4_keys()
    q4, wb = f4.indexer_q_fp4_head_gate(q.contiguous(), gate, 1.0, torch.bfloat16)
    wb = wb.squeeze(-1)
    plans: dict = {}
    ks_cpu = ks.cpu()

    def fp4_call():
        return f4.fp4_ragged_mqa_logits(q4, wb, softmax_scale, k4, ks, ke, plans, ks_cpu=ks_cpu)

    l4 = fp4_call()
    out["fp4_vs_ref_recall"] = topk_recall(l4[sample], ref, lens_s, args.topk)
    out["fp4_corr"] = corr(l4[sample], ref, lens_s)
    out["fp4_ms"] = time_ms(fp4_call, max(1, args.iters // 2))
    out["fp4_gather_ms"] = time_ms(fp4_keys, max(1, args.iters // 2))

    # ---- FP8: per-token ue8m0 keys, the prefill logits kernel production picks
    try:
        from sglang.srt.layers.attention.dsa.dsa_indexer_hip import _prefill_mqa_logits_fn

        dt = fp8_dtype()
        k8, kscale = ue8m0_quant(keys, dt)
        kscale = kscale.view(-1).contiguous()
        q8, qs = ue8m0_quant(q, dt)
        w8 = (w * qs.squeeze(-1)).contiguous()
        fn = _prefill_mqa_logits_fn()

        def fp8_call():
            return fn(q8, k8, kscale, w8, ks, ke, clean_logits=False)

        l8 = fp8_call()
        out["fp8_kernel"] = getattr(fn, "__module__", "?") + "." + getattr(fn, "__name__", "?")
        out["fp8_vs_ref_recall"] = topk_recall(l8[sample], ref, lens_s, args.topk)
        out["fp4_vs_fp8_recall"] = topk_recall(l4[sample], l8[sample], lens_s, args.topk)
        out["fp8_corr"] = corr(l8[sample], ref, lens_s)
        out["fp8_ms"] = time_ms(fp8_call, max(1, args.iters // 2))
    except Exception as e:  # noqa: BLE001
        out["fp8_error"] = f"{type(e).__name__}: {e}"
    return out


# ---------------------------------------------------------------- main


def fmt(d: dict) -> str:
    parts = []
    for k, v in d.items():
        parts.append(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}")
    return " ".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ctx", default="4096,32768,131072", help="decode context lengths")
    ap.add_argument("--next-n", default="1,4", help="1 = decode, 4 = MTP K3 target verify")
    ap.add_argument("--decode-batch", type=int, default=32, help="requests per decode rank")
    ap.add_argument(
        "--graph-cols", type=int, default=16448,
        help="page-table width of the decode graphs (req_to_token row width / 64)",
    )
    ap.add_argument("--prefill-prefix", default="16384,65536", help="cached prefix lengths")
    ap.add_argument("--prefill-rows", type=int, default=8192, help="chunked-prefill rows")
    ap.add_argument("--prefill-check-rows", type=int, default=128)
    ap.add_argument("--topk", type=int, default=2048)
    ap.add_argument("--planted", type=float, default=0.5, help="0 = pure noise queries")
    ap.add_argument("--outliers", type=int, default=4, help="large key channels before rotation")
    ap.add_argument("--no-hadamard", action="store_true")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-rel-recall", type=float, default=0.97,
                    help="fail if FP4 recall < this x FP8 recall (vs reference)")
    args = ap.parse_args()

    from sglang.kernels.ops.attention.dsa import fp4_index_hip as f4

    log(f"device {torch.cuda.get_device_name()}  aiter FP4 logits: {f4.aiter_has_fp4_mqa_logits()}")
    if not f4.aiter_has_fp4_mqa_logits():
        log("BLOCKER: this AITER has no FlyDSL FP4 MQA-logits kernels")
        return 2
    gen = torch.Generator(device="cuda").manual_seed(args.seed)
    bad = []
    t0 = time.time()
    for next_n in [int(x) for x in args.next_n.split(",") if x]:
        for ctx in [int(x) for x in args.ctx.split(",") if x]:
            r = bench_decode(args, ctx, next_n, gen)
            log(("decode " if next_n == 1 else "verify ") + fmt(r))
            if not r.get("fp4_wide_table_equal", True):
                bad.append(f"decode ctx={ctx} next_n={next_n}: wide-table logits differ")
            if "fp8_vs_ref_recall" in r and r["fp4_vs_ref_recall"] < args.min_rel_recall * r["fp8_vs_ref_recall"]:
                bad.append(f"decode ctx={ctx} next_n={next_n}: FP4 recall {r['fp4_vs_ref_recall']:.4f}")
            torch.cuda.empty_cache()
    for prefix in [int(x) for x in args.prefill_prefix.split(",") if x]:
        r = bench_prefill(args, prefix, gen)
        log("prefill " + fmt(r))
        if "fp8_vs_ref_recall" in r and r["fp4_vs_ref_recall"] < args.min_rel_recall * r["fp8_vs_ref_recall"]:
            bad.append(f"prefill prefix={prefix}: FP4 recall {r['fp4_vs_ref_recall']:.4f}")
        torch.cuda.empty_cache()
    log(f"done in {time.time() - t0:.0f}s")
    for b in bad:
        log("FAIL " + b)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
