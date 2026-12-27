"""PROTECTED case builder + reference: sparse MLA decode attention of the DSv4.1-Flash D engine (verify rows).

Production call (SGLang 5d521f0d2a layers/attention/hip_flash_mla.py aiter_sparse_decode_fwd, aiter 581579ab):
  q [T, 1, 64, 512] bf16; k_cache (SWA) [pages, 256, 1, 584] fp8 view of the gfx950 "trailer" DSv4 record
  (per 256-token block: 256 x (448 fp8 NoPE | 64 bf16 RoPE) then 256 x 8 ue8m0 scale bytes); indices [T, 1, 128] int32
  (flat slot ids); extra_k_cache (compressed) same layout; extra_indices_in_kvcache [T, 1, 512] int32;
  topk_length / extra_topk_length [T] int32; attn_sink [64] fp32; softmax_scale 0.04419417382415922; inv_rope None.
  -> aiter pa_decode_sparse(q3, cache, idx, indptr, sink, scale, skip_reduce=True, extra_*) (gluon _sparse_mla kernel)
  -> sglang gfx_sparse_split_reduce when split-KV partials are returned.
T = 6 x graph bucket. Request r owns 6 consecutive verify rows; row j reads the SWA window base_r + j + [0, 128) and
512 compressed slots per row (per request a base set in its own 8192-slot region; each row keeps 3/4 of it).
KV pools are rotated per copy (cold, as in the model: 40 layers x all requests); q and indices are shared.
Values: synthetic seeded (fp8 NoPE N(0, 0.4), bf16 RoPE N(0, 0.4), exponents 124..129 as aiter's own test pool).
Variant: the 38 compressed layers (2-39) per step; layers 0-1 (SWA only, no extra cache; 2 calls/step, BLOCK_M 16
SPLIT_K 0 in the profile) are NOT modelled here (they keep the stock kernel unless a candidate also wins there).
Capture caveat: cap_l4k recorded only the first call per (site, rows) = layer 0 (SWA only); the compressed-layer arg
shapes ([T,1,512] int32 indices, [*, 256, 1, 584] extra pool) are from the rows 128/256/512 records and the code read
(research/decode_op_shapes.md row 13).
Reference: fp32 gather + softmax with the sink in the denominator over the 640 dequantized keys (independent of aiter).
"""
import torch

import wsk  # noqa: E402  (scripts dir is on sys.path: forge_driver.py / tests)

H, D, ROPE, NOPE = 64, 512, 64, 448
PAGE = 256
ROW = 584
SWA = 128
TOPK = 512
REGION = 8192  # compressed slots owned by one request (32 pages of 256)
SCALE = 0.04419417382415922
BUCKETS_S = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20]
BUCKETS_M = [22, 24, 26, 28, 30, 32, 40]
GATE_CEILING_DB = 25.0  # template sec. 6 (attention bf16 out)
GATE_DB = GATE_CEILING_DB  # pre-seal default; sealed gate.json = min(ceiling, incumbent worst SNR - 3 dB)

CASES = [{"case_id": f"smla_T{6 * b}", "B": b, "T": 6 * b, "bin": "S" if b <= 20 else "M", "weight": 38,
          "sets": ["full", "forge"]} for b in BUCKETS_S + BUCKETS_M]


def cold_bytes(c):
    # bytes actually touched per call: per request 133 SWA slots + 512 compressed slots
    return c["B"] * (SWA + 5 + TOPK) * ROW


def _pool(nb, g):
    """trailer layout (aiter op_tests test_pa_decode_sparse.make_packed_cache 'trailer', seeded): uint8 [nb, 256, 584]"""
    cache = torch.zeros(nb, PAGE, ROW, dtype=torch.uint8, device=wsk.DEV)
    flat = cache.view(nb, PAGE * ROW)
    data_b = NOPE + ROPE * 2
    data = flat[:, : PAGE * data_b].view(nb, PAGE, data_b)
    sreg = flat[:, PAGE * data_b:].view(nb, PAGE, 8)
    nope = (torch.randn(nb, PAGE, NOPE, generator=g, device=wsk.DEV) * 0.4).to(torch.float8_e4m3fn)
    data[:, :, :NOPE] = nope.view(torch.uint8)
    rope = (torch.randn(nb, PAGE, ROPE, generator=g, device=wsk.DEV) * 0.4).to(torch.bfloat16)
    data[:, :, NOPE:] = rope.view(torch.uint8).view(nb, PAGE, ROPE * 2)
    ng = NOPE // 64
    exps = torch.randint(124, 130, (nb, PAGE, ng), generator=g, device=wsk.DEV, dtype=torch.uint8)
    sreg[:, :, :ng] = exps
    return cache


def _deq(cache):
    nb = cache.shape[0]
    flat = cache.view(nb, PAGE * ROW)
    data_b = NOPE + ROPE * 2
    data = flat[:, : PAGE * data_b].view(nb, PAGE, data_b)
    sreg = flat[:, PAGE * data_b:].view(nb, PAGE, 8)
    nope = data[:, :, :NOPE].contiguous().view(torch.float8_e4m3fn).float()
    rope = data[:, :, NOPE:].contiguous().view(torch.bfloat16).float()
    sc = torch.exp2(sreg[:, :, : NOPE // 64].float() - 127.0).repeat_interleave(64, dim=2)
    return torch.cat([nope * sc, rope], dim=2).reshape(nb * PAGE, D)


def build(c, n):
    B, T = c["B"], c["T"]
    g = wsk.gen(wsk.case_seed(c["case_id"], -1))
    q = (torch.randn(T, 1, H, D, generator=g, device=wsk.DEV) * 0.125).to(torch.bfloat16)
    sink = torch.randn(H, generator=g, device=wsk.DEV) * 0.1
    # SWA: request r owns page r; window start offset in [0, 128)
    off = torch.randint(0, PAGE - SWA - 6, (B,), generator=g, device=wsk.DEV)
    rr = torch.arange(B, device=wsk.DEV).repeat_interleave(6)
    jj = torch.arange(6, device=wsk.DEV).repeat(B)
    swa = (rr * PAGE + off[rr] + jj)[:, None] + torch.arange(SWA, device=wsk.DEV)[None, :]
    # compressed: per request a base set of 512 distinct slots in its own REGION-slot region; each of its 6 rows keeps
    # a random 3/4 of the base set and adds 1/4 slots outside it (distinct, sorted) [I: overlap not measured]
    keep, add = TOPK * 3 // 4, TOPK - TOPK * 3 // 4
    rows = []
    for r in range(B):
        perm = torch.randperm(REGION, generator=g, device=wsk.DEV)
        base, other = perm[:TOPK], perm[TOPK:]
        for _ in range(6):
            kb = base[torch.randperm(TOPK, generator=g, device=wsk.DEV)[:keep]]
            ko = other[torch.randperm(other.numel(), generator=g, device=wsk.DEV)[:add]]
            rows.append(torch.cat([kb, ko]).sort().values + r * REGION)
    ext = torch.stack(rows)
    idx = swa.to(torch.int32).view(T, 1, SWA).contiguous()
    eidx = ext.to(torch.int32).view(T, 1, TOPK).contiguous()
    tl_ = torch.full((T,), SWA, dtype=torch.int32, device=wsk.DEV)
    etl = torch.full((T,), TOPK, dtype=torch.int32, device=wsk.DEV)
    copies = []
    for i in range(n):
        gi = wsk.gen(wsk.case_seed(c["case_id"], i))
        kc = _pool(B, gi).view(torch.float8_e4m3fn).unsqueeze(2)
        ec = _pool(B * REGION // PAGE, gi).view(torch.float8_e4m3fn).unsqueeze(2)
        copies.append(dict(q=q, k_cache=kc, indices=idx, attn_sink=sink, softmax_scale=SCALE, extra_k_cache=ec,
                           extra_indices_in_kvcache=eidx, topk_length=tl_, extra_topk_length=etl))
    return copies


def reference(c, inp):
    T = c["T"]
    main = _deq(inp["k_cache"].view(torch.uint8).squeeze(2))
    extra = _deq(inp["extra_k_cache"].view(torch.uint8).squeeze(2))
    kv = torch.cat([main[inp["indices"].view(T, SWA).long()], extra[inp["extra_indices_in_kvcache"].view(T, TOPK).long()]], dim=1)
    q = inp["q"].view(T, H, D).float()
    s = torch.einsum("thd,tkd->thk", q, kv) * SCALE
    sink = inp["attn_sink"].float().view(1, H, 1).expand(T, H, 1)
    comb = torch.cat([s, sink], dim=-1)
    w = torch.softmax(comb, dim=-1)[..., :-1]
    return [torch.einsum("thk,tkd->thd", w, kv).view(T, 1, H, D)]


def score(c, inp, out, ref):
    o = out[0]
    if o.dtype != torch.bfloat16 or tuple(o.shape) != (c["T"], 1, H, D):
        return float("-inf")
    return wsk.snr_db(ref[0], o.float())
