"""Op-level check of P7: decode-shaped sparse attention over the uniform-FP8 pools (vLLM fp8_e4m3 rows, 512 B, unit
scale) through the backend's own _p6_forward_generic (vendored _sparse_mla_fp8, -1-padded fixed-width lists -> CSR),
vs the current V4 decode path (V4 584-B rows; _fold_lengths_into_index_lists + aiter_sparse_decode_fwd =
pa_decode_sparse, what DeepseekV4HipRadixBackend._forward_attention runs for 64 heads) and vs an fp32 reference over
the bf16 rows before quantization. Plus a CUDA-graph check of _p6_forward_generic.

maintainer, dsv41 SGLang PD, 2026-11-30. Run inside a task-owned-runtime* container (P7 overlay mounted):
  python /kvfmt_decode/op_test_p7.py [--iters 50] [--out x.json]

Shapes (per rank, DSv4.1-Flash: 64 heads, head 512, SWA window 128, index_topk 512): T query rows in {64, 128, 640}
(640 = 128 requests x DSpark block 5, target verify). kinds:
  swa   : SWA list only (width 128, lengths in [1, 128], -1 past the length)   = ratio-0 layers / DSpark draft
  topk  : SWA list + top-k list into the compressed pool (width 512, -1 padded, ~5% -1 inside the length too),
          compressed pool 4.6M rows (2.36 GB > 2^31 B: ADDR64, as at 128k x 128 requests) = ratio-1/2 layers
Rows: K = RMS-normed-like bf16 rows (4 lanes x60; sat_frac_swa reports the fraction > 448), stored V4 by fused_store_cache and
uniform by the pool's saturating cast; fp32 ref over the bf16 rows. Graph check: capture _p6_forward_generic for one
metadata, rewrite the index/length buffers in place (new rows, more -1, some zero-length rows), replay, compare
bitwise with an eager call on the new metadata. fp8-q check: unit-scale e4m3 q (DSpark draft q_out) vs bf16 q.
"""

import argparse
import json
import sys
import types

import torch

sys.path.insert(0, "/attn")
from op_test_p4 import errs, time_it  # noqa: E402

from sglang.kernels.ops.attention.dsv4.attn import fused_store_cache  # noqa: E402
from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout  # noqa: E402
from sglang.srt.layers.attention import deepseek_v4_backend_hip_radix as M  # noqa: E402
from sglang.srt.layers.attention.hip_flash_mla import aiter_sparse_decode_fwd  # noqa: E402

B = M.DeepseekV4HipRadixBackend
H, D, PS = 64, 512, 256  # heads, head dim, SWA / compressed page size in tokens (tree page 256)
V4 = KVLayout.V4
SCALE = D ** -0.5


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


def v4_view(buf, page_size):
    """the backend's V4 view: [pages, page_size, 1, 584] over the page rows (page padding sliced off)."""
    d = V4.bytes_per_token
    return buf[:, : page_size * d].view(buf.shape[0], page_size, 1, d)


def rows_bf16(n, dev, gen):
    x = torch.randn((n, D), device=dev, generator=gen)
    x = x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-6)
    x[:, :4] *= 60.0  # a few large lanes (max ~250 here: below 448, so saturation is not reached; see sat_frac_swa)
    return x.to(torch.bfloat16)


def make_lists(T, width, pool_ids, dev, gen, min_len=1, inner_neg=0.0, zero_rows=0):
    """[T, width] int32 slot ids drawn from pool_ids, -1 past the per-row length; optional -1 inside the length
    and zero-length rows."""
    n = pool_ids.numel()
    pick = torch.randint(0, n, (T, width), device=dev, generator=gen)
    idx = pool_ids[pick].to(torch.int32)
    lens = torch.randint(min_len, width + 1, (T,), device=dev, generator=gen).to(torch.int32)
    if zero_rows:
        lens[torch.randperm(T, device=dev, generator=gen)[:zero_rows]] = 0
    cols = torch.arange(width, device=dev)[None, :]
    idx = torch.where(cols < lens[:, None], idx, torch.full_like(idx, -1))
    if inner_neg > 0:
        m = torch.rand((T, width), device=dev, generator=gen) < inner_neg
        idx = torch.where(m, torch.full_like(idx, -1), idx)
    return idx.contiguous(), lens.contiguous()


def ref_attn(q, sink, dense, lists, rows):
    """fp32 attention over dense bf16 rows (indexed by slot id), keys = entries < length and >= 0 of every list."""
    outs = []
    for r in rows:
        keys = []
        for idx, lens in lists:
            ii = idx[r, : int(lens[r])]
            ii = ii[ii >= 0].long()
            keys.append(dense[ii].float())
        K = torch.cat(keys, 0)
        if K.shape[0] == 0:
            outs.append(torch.zeros((H, D), device=q.device))
            continue
        s = (q[r].float() @ K.T) * SCALE
        m = torch.maximum(s.max(dim=1).values, sink.float())
        p = torch.exp(s - m[:, None])
        den = p.sum(1) + torch.exp(sink.float() - m)
        outs.append((p @ K) / den[:, None])
    return torch.stack(outs)


def fake_backend():
    ns = types.SimpleNamespace(softmax_scale=SCALE, _p6_csr={})
    ns._p6_inplace_sparse = B._p6_inplace_sparse
    return ns


def p7_call(ns, q, swa_u, swa_idx, swa_len, x_u=None, x_idx=None, x_len=None, ratio=0):
    return B._p6_forward_generic(ns, q, swa_u, swa_idx, swa_len, x_u, x_idx, x_len, sink_g[0], None, compress_ratio=ratio)


def v4_call(q, swa_v4, swa_idx, swa_len, x_v4=None, x_idx=None, x_len=None):
    m_swa, m_x = M._fold_lengths_into_index_lists(
        swa_idx.unsqueeze(1), swa_len, None if x_idx is None else x_idx.unsqueeze(1), x_len
    )
    out, _ = aiter_sparse_decode_fwd(
        q.unsqueeze(1), v4_view(swa_v4, PS), m_swa, sink_g[0], SCALE,
        extra_k_cache=None if x_v4 is None else v4_view(x_v4, PS), extra_indices_in_kvcache=m_x,
        topk_length=swa_len, extra_topk_length=x_len,
    )
    return out.squeeze(1)


sink_g = [None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--Ts", default="64,128,640")
    ap.add_argument("--c-rows", type=int, default=4_600_000)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    gen = torch.Generator(device=dev).manual_seed(777)
    res = dict(heads=H, page_size=PS, c_rows=a.c_rows)

    # pools: SWA 917,760 rows (the P6 sanity log's swa pool), compressed a.c_rows rows; both stored V4 and uniform
    n_swa, n_c = 917_760, a.c_rows
    swa_dense = rows_bf16(n_swa, dev, gen)
    c_dense = rows_bf16(n_c, dev, gen)
    all_swa = torch.arange(n_swa, device=dev, dtype=torch.int32)
    all_c = torch.arange(n_c, device=dev, dtype=torch.int32)
    sv4, suni = v4_buf(n_swa, PS, dev), uni_buf(n_swa, PS, dev)
    cv4, cuni = v4_buf(n_c, PS, dev), uni_buf(n_c, PS, dev)
    for buf_v4, buf_u, dense, ids in ((sv4, suni, swa_dense, all_swa), (cv4, cuni, c_dense, all_c)):
        for s in range(0, ids.numel(), 1 << 20):
            e = min(ids.numel(), s + (1 << 20))
            fused_store_cache(input=dense[s:e], cache=buf_v4, indices=ids[s:e], page_size=PS, type="flashmla", layout=V4)
        uni_store(buf_u, ids, dense)
    torch.cuda.synchronize()
    res["sat_frac_swa"] = float((swa_dense.float().abs() > 448).float().mean())
    # the error of the stored rows alone (no attention): V4 vs uniform vs bf16
    sample = torch.randint(0, n_c, (65536,), device=dev, generator=gen)
    from sglang.kernels.ops.attention.dsv4.dequant_k_cache import dequantize_k_cache_paged_dsv4

    k_v4 = dequantize_k_cache_paged_dsv4(cv4, sample.to(torch.int32), page_size=PS, layout=V4).view(-1, D).float()
    k_u = cuni.view(-1, 512)[sample].float()
    res["rows"] = dict(v4_vs_bf16=errs(k_v4, c_dense[sample]), uni_vs_bf16=errs(k_u, c_dense[sample]),
                       uni_nan=int(torch.isnan(k_u).sum()))
    print("rows", json.dumps(res["rows"]), flush=True)
    swa_u, c_u = suni, cuni
    sink_g[0] = torch.randn((H,), device=dev, generator=gen).float()

    res["attn"] = {}
    for T in [int(t) for t in a.Ts.split(",")]:
        q = torch.randn((T, H, D), device=dev, generator=gen).to(torch.bfloat16)
        rows = sorted(set([0, 1, T // 2, T - 1] + torch.randint(0, T, (28,), generator=torch.Generator().manual_seed(T)).tolist()))
        for kind in ("swa", "topk"):
            swa_idx, swa_len = make_lists(T, 128, all_swa, dev, gen)
            if kind == "topk":
                x_idx, x_len = make_lists(T, 512, all_c, dev, gen, inner_neg=0.05)
                lists = [(swa_idx, swa_len), (x_idx, x_len)]
                # dense index space: compressed rows first, then SWA (separate pools -> separate dense tensors)
                ref = ref_attn_two(q, sink_g[0], c_dense, x_idx, x_len, swa_dense, swa_idx, swa_len, rows)
                f7 = lambda ns=None: p7_call(ns or fake_backend(), q, swa_u, swa_idx, swa_len, c_u, x_idx, x_len, 2)
                f4 = lambda: v4_call(q, sv4, swa_idx, swa_len, cv4, x_idx, x_len)
            else:
                ref = ref_attn(q, sink_g[0], swa_dense, [(swa_idx, swa_len)], rows)
                f7 = lambda ns=None: p7_call(ns or fake_backend(), q, swa_u, swa_idx, swa_len)
                f4 = lambda: v4_call(q, sv4, swa_idx, swa_len)
            o7, o4 = f7(), f4()
            torch.cuda.synchronize()
            r = dict(
                p7_vs_ref=errs(o7[rows].float(), ref), v4_vs_ref=errs(o4[rows].float(), ref),
                p7_vs_v4_all=errs(o7.float(), o4.float()), p7_nan=int(torch.isnan(o7).sum()),
                v4_nan=int(torch.isnan(o4).sum()),
            )
            # per-call time: P7 includes the CSR build (cached per forward in the model: built once per
            # (ratio, list) and reused by the layers below the index source); kernel-only = cached CSR
            ns_c = fake_backend()
            f7(ns_c)
            r["us"] = dict(v4=time_it(f4, a.iters), p7_with_csr=time_it(f7, a.iters),
                           p7_cached_csr=time_it(lambda: f7(ns_c), a.iters))
            # fp8 q (unit scale, the DSpark draft's q_out) vs bf16 q, same lists
            q8 = q.float().clamp(-448, 448).to(torch.float8_e4m3fn)
            if kind == "swa":
                o8 = p7_call(fake_backend(), q8, swa_u, swa_idx, swa_len)
            else:
                o8 = p7_call(fake_backend(), q8, swa_u, swa_idx, swa_len, c_u, x_idx, x_len, 2)
            r["fp8q_vs_bf16q"] = errs(o8.float(), o7.float())
            r["fp8q_vs_ref"] = errs(o8[rows].float(), ref)
            res["attn"][f"T{T}_{kind}"] = r
            print(f"T{T}_{kind}", json.dumps(r), flush=True)

    # ---------------- graph check ----------------
    g = {}
    for kind in ("swa", "topk"):
        T = 128
        q = torch.randn((T, H, D), device=dev, generator=gen).to(torch.bfloat16)
        swa_idx, swa_len = make_lists(T, 128, all_swa, dev, gen)
        x_idx, x_len = make_lists(T, 512, all_c, dev, gen, inner_neg=0.05)
        ns = fake_backend()
        if kind == "swa":
            run = lambda: p7_call(ns, q, swa_u, swa_idx, swa_len)
        else:
            run = lambda: p7_call(ns, q, swa_u, swa_idx, swa_len, c_u, x_idx, x_len, 2)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):  # warmup (eager), like sglang's capture warmups; cache reset as in_graph does
                ns._p6_csr = {}
                run()
        torch.cuda.current_stream().wait_stream(s)
        graph = torch.cuda.CUDAGraph()
        ns._p6_csr = {}
        with torch.cuda.graph(graph):
            out_g = run()
        graph.replay()
        torch.cuda.synchronize()
        ns._p6_csr = {}
        first_eager = run().clone()
        first_graph = out_g.clone()
        # rewrite the metadata buffers in place: new rows, more -1, 8 zero-length rows, new q
        n_swa_idx, n_swa_len = make_lists(T, 128, all_swa, dev, gen, zero_rows=8)
        n_x_idx, n_x_len = make_lists(T, 512, all_c, dev, gen, inner_neg=0.2, zero_rows=8)
        swa_idx.copy_(n_swa_idx); swa_len.copy_(n_swa_len); x_idx.copy_(n_x_idx); x_len.copy_(n_x_len)
        q.copy_(torch.randn((T, H, D), device=dev, generator=gen).to(torch.bfloat16))
        graph.replay()
        torch.cuda.synchronize()
        ns._p6_csr = {}
        eager2 = run()
        torch.cuda.synchronize()
        g[kind] = dict(
            first_graph_eq_eager=bool(torch.equal(first_graph, first_eager)),
            replay2_eq_eager2=bool(torch.equal(out_g, eager2)),
            replay2_changed=not bool(torch.equal(out_g, first_graph)),
            replay2_nan=int(torch.isnan(out_g).sum()),
            zero_len_rows_both_lists_max_abs=float(
                out_g[(n_swa_len == 0) & ((n_x_len == 0) if kind == "topk" else True)].float().abs().max()
            ) if bool(((n_swa_len == 0) & ((n_x_len == 0) if kind == "topk" else True)).any()) else None,
        )
        print("graph", kind, json.dumps(g[kind]), flush=True)
    res["graph"] = g
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


def ref_attn_two(q, sink, c_dense, x_idx, x_len, s_dense, s_idx, s_len, rows):
    outs = []
    for r in rows:
        keys = []
        for dense, idx, lens in ((c_dense, x_idx, x_len), (s_dense, s_idx, s_len)):
            ii = idx[r, : int(lens[r])]
            ii = ii[ii >= 0].long()
            keys.append(dense[ii].float())
        K = torch.cat(keys, 0)
        s = (q[r].float() @ K.T) * SCALE
        m = torch.maximum(s.max(dim=1).values, sink.float())
        p = torch.exp(s - m[:, None])
        den = p.sum(1) + torch.exp(sink.float() - m)
        outs.append((p @ K) / den[:, None])
    return torch.stack(outs)


if __name__ == "__main__":
    main()
