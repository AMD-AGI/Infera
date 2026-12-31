#!/usr/bin/env python3
"""1-GPU bench of the DSA prefill indexer top-k for MXFP4 vs FP8 index-K (patches-fp4idx).

Runs in the sglang container with patches-fp4idx mounted (bench_fp4_prefill_topk.sh mounts the prefill role's
files and env), next to bench_fp4idx.py, whose data helpers it imports.

One 8192-row prefill chunk of one request over a cached prefix (GLM-5.2 indexer: 32 heads x 128, top-2048, 64-key
pages, random page table), scored exactly as Indexer._get_topk_ragged does on gfx950: row-chunked by the ROCm logits
budget (2 GiB), then DSAIndexerMetadata.topk_transform (the real dsa_topk_backend dispatch, PAGED, SGL kernel)
with the arguments of the whole-batch call (no chunking) or of the chunk loop.

Paths (time per layer = all chunks of logits + top-k; the FP4 key gather/stage is reported separately):
  fp4_old  fp4_ragged_mqa_logits(row_align=1): the logits row stride is num_keys, so with num_keys % 4 != 0 the
           top-k falls to the legacy fast_topk_transform_fused (coop_topk_kernel), and the chunk loop first gathers
           attn_metadata.page_table_1[batch_idx_list] ([rows, max_len] int32, the index_elementwise pass)
  fp4_fix  fp4_ragged_mqa_logits as patched: the row stride padded to 256 columns -> topk_transform_packed_v2
  fp8      the prefill FP8 logits production picks (_prefill_mqa_logits_fn, FlyDSL / Gluon) + the same top-k
  fp8_lite fp8_indexer_topk (sampled-threshold candidates + top-k); only where it exists (CUDA SM100), else skipped
Each path's selection (physical KV slots) is scored against the fp32 reference top-k on --check-rows rows
(recall); fp4_fix vs fp4_old must select the same set on every row (they read the same logits).

  python3 bench_fp4_prefill_topk.py                                  # prefixes 16k,65k,262k,655k
  python3 bench_fp4_prefill_topk.py --prefix 65536 --iters 10
Exit: 0 ok, 1 fix differs from old (selection or logits) or loses recall, 2 no AITER FP4 kernels.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import types

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fp4idx as B  # noqa: E402  (data helpers: keys, queries, gate, reference, timing)

HEADS, DIM, PAGE = B.HEADS, B.DIM, B.PAGE
ROCM_LOGITS_BUDGET = 2**31 - 1  # mqa_logits_utils.MQA_LOGITS_MAX_BYTES_ROCM
STATIC_SKIP_ELEMS = 8_000_000  # mqa_logits_utils.MQA_LOGITS_STATIC_SKIP_ELEMS

log = B.log


def make_metadata(table: torch.Tensor, slots: torch.Tensor, lens: torch.Tensor, rows: int):
    """DSAIndexerMetadata of one PAGED extend request, with the attn_metadata fields topk_transform reads."""
    from sglang.srt.layers.attention.dsa.dsa_indexer_metadata import DSAIndexerMetadata
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod

    dev = table.device
    attn = types.SimpleNamespace(
        real_page_table=table[None, :].contiguous(),
        page_size=PAGE,
        prefill_cp_sharded=False,
        page_table_1=slots[None, :].to(torch.int32).contiguous(),
        token_to_batch_idx=torch.zeros(rows, dtype=torch.int32, device=dev),
        cu_seqlens_q=torch.tensor([0, rows], dtype=torch.int32, device=dev),
        topk_indices_offset=None,
        dsa_seqlens_expanded=lens,
        cache_seqlens_int32=lens,
    )
    return DSAIndexerMetadata(attn_metadata=attn, topk_transform_method=TopkTransformMethod.PAGED)


def recall(sel: torch.Tensor, ref_slots: torch.Tensor, k_eff: torch.Tensor, space: int) -> float:
    """mean |sel & ref| / min(k, len) over rows; sel / ref_slots are physical slots, sel -1 padded."""
    hit = torch.zeros(sel.shape[0], space, dtype=torch.bool, device=sel.device)
    hit.scatter_(1, ref_slots.long(), True)
    v = sel.long()
    ok = v >= 0
    h = hit.gather(1, v.clamp_min(0)) & ok
    return (h.sum(1).float() / k_eff.float()).mean().item()


def same_sets(a: torch.Tensor, b: torch.Tensor) -> float:
    """fraction of rows whose selections are the same set"""
    return (a.sort(1).values == b.sort(1).values).all(1).float().mean().item()


def bench_prefix(args, prefix: int, gen) -> dict:
    from sglang.kernels.ops.attention.dsa import fp4_index_hip as f4

    R, K = args.rows, args.topk
    P = prefix + args.prefix_offset
    N = P + R
    softmax_scale = DIM**-0.5
    pages = -(-N // PAGE)
    total_pages = pages + 1  # page 0 unused, as the pool reserves it
    space = total_pages * PAGE
    dev = "cuda"
    table = (torch.randperm(total_pages - 1, generator=gen, device=dev)[:pages] + 1).to(torch.int32)
    slots = (table.long()[:, None] * PAGE + torch.arange(PAGE, device=dev)).view(-1)[:N]
    keys = B.make_keys(N, gen, not args.no_hadamard, args.outliers)
    ks = torch.zeros(R, dtype=torch.int32, device=dev)
    ke = (torch.arange(R, device=dev) + P + 1).to(torch.int32)
    lens = (ke - ks).contiguous()
    ks_cpu = ks.cpu()
    sample = torch.linspace(0, R - 1, args.check_rows, device=dev).long()
    q = B.make_queries(R, None, gen, not args.no_hadamard, 0.0, args.outliers)
    if args.planted > 0:  # a real top-k head on the checked rows only (cheap)
        for r in sample.tolist():
            idx = torch.randint(0, P + r + 1, (256,), generator=gen, device=dev)
            q[r] = (q[r].float() + args.planted * keys[idx].float().mean(0) * 16).to(torch.bfloat16)
    gate = B.make_gate(R, gen)
    w = B.gate_weights(gate, softmax_scale)

    # fp32 reference top-k of the checked rows, as physical slots
    ref = B.ref_logits(q[sample], keys, w[sample])
    lens_s = lens[sample]
    cols = torch.arange(N, device=dev)
    ref.masked_fill_(cols[None, :] >= lens_s[:, None], -float("inf"))
    ref_pos = ref.topk(K, dim=1).indices
    ref_slots = slots[ref_pos]
    k_eff = lens_s.clamp(max=K)
    del ref

    meta = make_metadata(table, slots, lens, R)
    ones = torch.ones(R, dtype=torch.int32, device=dev)
    tok2b = meta.attn_metadata.token_to_batch_idx
    # Indexer._get_topk_ragged's chunking (mqa_logits_should_chunk, ROCm budget cap)
    budget = min(args.budget_bytes, ROCM_LOGITS_BUDGET)
    need_chunk = R * N >= STATIC_SKIP_ELEMS and R * N * 4 > budget
    max_rows = min(R, max(1, budget // (N * 4))) if need_chunk else R
    out = {"prefix": P, "keys": N, "rows": R, "chunks": -(-R // max_rows)}

    def run(logits_fn, dst, with_topk=True):
        if not need_chunk:
            logits = logits_fn(0, R, False)
            if with_topk:
                dst.copy_(meta.topk_transform(logits, K, ks=ks))
            return
        for s in range(0, R, max_rows):
            e = min(R, s + max_rows)
            logits = logits_fn(s, e, True)
            if with_topk:
                dst[s:e] = meta.topk_transform(
                    logits, K, ks=ks[s:e], cu_seqlens_q=ones[s:e], ke_offset=lens[s:e],
                    batch_idx_list=tok2b[s:e], topk_indices_offset_override=None,
                )  # fmt: skip
            del logits

    iters = max(1, args.iters)
    results = {}

    def measure(name, logits_fn):
        dst = torch.full((R, K), -1, dtype=torch.int32, device=dev)
        run(logits_fn, dst)
        torch.cuda.synchronize()
        out[f"{name}_ms"] = B.time_ms(lambda: run(logits_fn, dst), iters)
        out[f"{name}_logits_ms"] = B.time_ms(lambda: run(logits_fn, dst, False), iters)
        out[f"{name}_topk_ms"] = out[f"{name}_ms"] - out[f"{name}_logits_ms"]
        out[f"{name}_recall"] = recall(dst[sample], ref_slots, k_eff, space)
        results[name] = dst
        torch.cuda.empty_cache()

    # ---- FP4 keys: store into pages, then the DCP1 prefill gather + stage (fp4_dcp_gather_index_k)
    payload = torch.zeros(total_pages, f4.PAYLOAD_PAGE_BYTES, dtype=torch.uint8, device=dev)
    scale = torch.zeros(total_pages, f4.SCALE_PAGE_BYTES, dtype=torch.uint8, device=dev)
    f4.store_fp4_index_k(keys, payload, scale, slots.contiguous())
    lens_req = torch.tensor([N], dtype=torch.int32, device=dev)

    def fp4_keys():
        rows = f4.gather_fp4_index_k_rows(payload, scale, table[None, :].contiguous(), lens_req, N, N)
        return f4.stage_fp4_index_k_rows(rows)

    k4 = fp4_keys()
    out["fp4_keys_ms"] = B.time_ms(fp4_keys, iters)
    q4, wb = f4.indexer_q_fp4_head_gate(q.contiguous(), gate, 1.0, torch.bfloat16)
    wb = wb.squeeze(-1)
    plans: dict = {}  # the chunk loop passes metadata -> the batch's plans; the whole-batch call none

    def fp4_fn(row_align):
        def fn(s, e, chunked):
            return f4.fp4_ragged_mqa_logits(
                q4[s:e], wb[s:e], softmax_scale, k4, ks[s:e], ke[s:e],
                plans if chunked else None, ks_cpu=ks_cpu[s:e], row_align=row_align,
            )  # fmt: skip

        return fn

    old_fn, fix_fn = fp4_fn(1), fp4_fn(f4.LOGITS_ROW_ALIGN)
    probe_old, probe_fix = old_fn(0, max_rows, need_chunk), fix_fn(0, max_rows, need_chunk)
    out["old_stride"] = probe_old.stride(0)
    out["fix_stride"] = probe_fix.stride(0)
    out["old_topk"] = "packed_v2" if probe_old.stride(0) % 4 == 0 else "legacy_coop"
    win = torch.arange(N, device=dev)[None, :] < lens[:max_rows, None]
    out["fix_logits_equal"] = bool(torch.equal(probe_old[win], probe_fix[win]))
    del probe_old, probe_fix, win
    torch.cuda.empty_cache()

    measure("fp4_old", old_fn)
    measure("fp4_fix", fix_fn)
    out["fix_vs_old_same_rows"] = same_sets(results["fp4_old"], results["fp4_fix"])
    results.pop("fp4_old")

    # ---- FP8: per-token ue8m0 keys and the prefill logits kernel production picks
    try:
        from sglang.srt.layers.attention.dsa.dsa_indexer_hip import _prefill_mqa_logits_fn

        dt = B.fp8_dtype()
        k8, kscale = B.ue8m0_quant(keys, dt)
        kscale = kscale.view(-1).contiguous()
        q8, qs = B.ue8m0_quant(q, dt)
        w8 = (w * qs.squeeze(-1)).contiguous()
        fn8 = _prefill_mqa_logits_fn()
        out["fp8_kernel"] = getattr(fn8, "__module__", "?") + "." + getattr(fn8, "__name__", "?")

        def fp8_fn(s, e, chunked):
            return fn8(q8[s:e], k8, kscale, w8[s:e], ks[s:e], ke[s:e], clean_logits=False)

        measure("fp8", fp8_fn)
        out["fp4_fix_vs_fp8_same_rows"] = same_sets(results["fp4_fix"], results["fp8"])
    except Exception as e:  # noqa: BLE001
        out["fp8_error"] = f"{type(e).__name__}: {e}"
        k8 = None

    # ---- FP8 lite (sampled-threshold candidates), where the kernel exists
    try:
        from sglang.kernels.ops.attention.dsa.litetopk_prefill import (
            fp8_indexer_topk,
            is_fp8_indexer_supported,
        )

        if not is_fp8_indexer_supported():
            out["fp8_lite"] = "unsupported (CUDA SM100 only; FP8 layers on this GPU never take it)"
        elif k8 is not None:
            from sglang.kernels.ops.attention.topk_page_table import topk_page_table_transform_

            dst = torch.full((R, K), -1, dtype=torch.int32, device=dev)

            def lite():
                fp8_indexer_topk(q8, w8, k8, kscale, ks, ke, K, out_offsets=None, out=dst)
                topk_page_table_transform_(dst, table[None, :].contiguous(), tok2b, PAGE)

            lite()
            out["fp8_lite_ms"] = B.time_ms(lite, iters)
            out["fp8_lite_recall"] = recall(dst[sample], ref_slots, k_eff, space)
    except Exception as e:  # noqa: BLE001
        out["fp8_lite_error"] = f"{type(e).__name__}: {e}"
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefix", default="16384,65536,262144,655360", help="cached prefix lengths")
    ap.add_argument(
        "--prefix-offset", type=int, default=1,
        help="added to each prefix, so num_keys %% 4 != 0 as in most real batches (0 hides the old path's bug)",
    )
    ap.add_argument("--rows", type=int, default=8192, help="chunked-prefill rows")
    ap.add_argument("--check-rows", type=int, default=128, help="rows scored against the fp32 reference")
    ap.add_argument("--topk", type=int, default=2048)
    ap.add_argument("--budget-bytes", type=int, default=ROCM_LOGITS_BUDGET, help="logits budget (ROCm caps at 2 GiB)")
    ap.add_argument("--planted", type=float, default=0.5, help="0 = pure noise queries")
    ap.add_argument("--outliers", type=int, default=4, help="large key channels before rotation")
    ap.add_argument("--no-hadamard", action="store_true")
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from sglang.kernels.ops.attention.dsa import fp4_index_hip as f4

    log(
        f"device {torch.cuda.get_device_name()}  aiter FP4 logits: {f4.aiter_has_fp4_mqa_logits()}  "
        f"SGLANG_USE_GLUON_DSA_PREFILL_LOGITS={os.environ.get('SGLANG_USE_GLUON_DSA_PREFILL_LOGITS', '')}"
    )
    if not f4.aiter_has_fp4_mqa_logits():
        log("BLOCKER: this AITER has no FlyDSL FP4 MQA-logits kernels")
        return 2
    if not hasattr(f4, "LOGITS_ROW_ALIGN"):
        log("BLOCKER: fp4_index_hip.py is not the patched copy (no LOGITS_ROW_ALIGN); mount patches-fp4idx")
        return 2
    gen = torch.Generator(device="cuda").manual_seed(args.seed)
    bad = []
    t0 = time.time()
    for prefix in [int(x) for x in args.prefix.split(",") if x]:
        r = bench_prefix(args, prefix, gen)
        log("prefill " + B.fmt(r))
        if "fp4_old_ms" in r:
            log(
                f"  per layer: fp4_old {r['fp4_old_ms']:.2f} ms (topk {r['fp4_old_topk_ms']:.2f}) -> "
                f"fp4_fix {r['fp4_fix_ms']:.2f} ms (topk {r['fp4_fix_topk_ms']:.2f}); "
                f"fp8 {r.get('fp8_ms', float('nan')):.2f} ms (topk {r.get('fp8_topk_ms', float('nan')):.2f}); "
                f"+ fp4 key gather {r['fp4_keys_ms']:.2f} ms"
            )
        if not r.get("fix_logits_equal", False):
            bad.append(f"prefix={prefix}: padded-stride logits differ from the unpadded ones")
        if r.get("fix_vs_old_same_rows", 0.0) < 0.999:
            bad.append(f"prefix={prefix}: fix selects a different set on {1 - r.get('fix_vs_old_same_rows', 0):.4f} of rows")
        if r.get("fp4_fix_recall", 0.0) < r.get("fp4_old_recall", 1.0) - 1e-3:
            bad.append(f"prefix={prefix}: fix recall {r.get('fp4_fix_recall')} < old {r.get('fp4_old_recall')}")
        torch.cuda.empty_cache()
    log(f"done in {time.time() - t0:.0f}s")
    for b in bad:
        log("FAIL " + b)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
