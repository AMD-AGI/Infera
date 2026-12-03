#!/usr/bin/env python3
"""Test of instr/p_smla_rope.py (vllm#67800 + aiter#7997: prefill sparse MLA applies Q's RoPE + fp8 cast itself).

One GPU, engine image (scripts/p_smla_rope_test.sh <name>; the vendored aiter#7997 files are mounted at
/opt/vpd/aiter7997-b7c8a1cc as in arms/k02). Our prefill shapes: per rank TP1 -> 64 heads x 512, N tokens per step
(16,384 on a full step), plain e4m3 SWA cache [blocks, 128, 512] and compressed cache with one per-tensor scale (1.0 as
_register_plain_fp8_kv_scales sets), R sequences with long prefixes, SWA window 128 and top-k 512 ragged lists without
-1 (CSA-like layers) or the SWA list only (SWA-only layers), inverse RoPE + MXFP8 store (gfx950's _alloc_attn_out) and
the bf16 store. Original = the image's path: full-cache fp8 insert (Q RoPE + fp8 cast + KV insert) -> aiter
sparse_mla_fwd on fp8 q. Patched = p_smla_rope's: KV-only insert -> aiter#7997's sparse_mla_fwd on the raw bf16 q. Both
are called through the patched module's own functions (the layer is a stand-in with the attributes they read).

  A. patch: the hook wrapped DeepseekV41ROCMAiterMLAAttention._fused_qnorm_rope_kv_insert and the module's
     _plain_fp8_sparse_mla; the aiter#7997 kernel loads (installed base blobs checked by the module).
  B. numerics at NS (default 2048,8192,16384) x {csa, swa} x {mxfp8, bf16}: the patched insert returns q itself (bf16,
     same storage) and writes the SWA cache bit-identically to the original; outputs (MXFP8 dequantized) patched vs
     original: max abs <= 2^-3 (MXFP8) / 2^-7 (bf16) x max|ref| (aiter#7997's own test bounds), rel. L2 error and min row
     cosine (>= 0.999) printed; the fused kernel really ran (call counter), no fallback.
  C. dispatch: MIN-1 tokens and a profile-run call (metadata None) keep the stock path (fp8 q / no fused call); a
     failing fused kernel falls back to the stock Q op (Q codes bit-identical to the original insert's) with the
     original output, and turns the hook off for the process.
  D. timing at TIME_NS (default 8192,16384), csa and swa: insert + attention per layer, original vs patched, plus each
     part; median of REPS after a MALL flush; step estimate x LAYERS (43).
Env: NS, TIME_NS, R (sequences per step, 3), CTX_MAX (prefix tokens per sequence, 32768), REPS (20), LAYERS (43),
QMAG (q std, 1.0), SEED.
"""
import os
import sys

os.environ.update(VLLM_ROCM_USE_AITER="1", VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA="True", VPD_P_SMLA_ROPE="1")
sys.path.insert(0, "/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/instr")
import p_smla_rope as psr  # noqa: E402  (installs the import hook before the model module loads)

from types import SimpleNamespace as NS  # noqa: E402

import torch  # noqa: E402

H, D, WINDOW, TOPK, BLOCK, CR = 64, 512, 128, 512, 128, 4
NS_ = [int(s) for s in os.environ.get("NS", "2048,8192,16384").split(",")]
TIME_NS = [int(s) for s in os.environ.get("TIME_NS", "8192,16384").split(",")]
R = int(os.environ.get("R", "3"))
CTX_MAX = int(os.environ.get("CTX_MAX", "32768"))
REPS = int(os.environ.get("REPS", "20"))
LAYERS = int(os.environ.get("LAYERS", "43"))
QMAG = float(os.environ.get("QMAG", "1.0"))
SEED = int(os.environ.get("SEED", "0"))
MAXPOS = 1 << 18
dev = torch.device("cuda")
fp8 = torch.float8_e4m3fn
fails = []


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        fails.append(msg)


print(f"device {torch.cuda.get_device_name()}  torch {torch.__version__}", flush=True)
# ---- A
import vllm._custom_ops  # noqa: E402,F401  (torch.ops._C)

try:
    import vllm.models.deepseek_v41.amd.rocm as rmod
except Exception as e:  # noqa: BLE001
    print(f"RESULT FAIL (import of vllm.models.deepseek_v41.amd.rocm: {e!r})")
    sys.exit(1)
cls = rmod.DeepseekV41ROCMAiterMLAAttention
check(hasattr(cls._fused_qnorm_rope_kv_insert, "_vpd_orig"), "A: _fused_qnorm_rope_kv_insert is the p_smla_rope wrapper")
check(hasattr(rmod._plain_fp8_sparse_mla, "_vpd_orig"), "A: rocm._plain_fp8_sparse_mla is the p_smla_rope wrapper")
check(bool(getattr(rmod, "_ON_GFX950", False)), "A: gfx950")
fwd = psr.kernel()
check(fwd is not None, f"A: aiter#7997 sparse_mla_fwd loads ({psr._st['src']})")
if fails:
    print("RESULT FAIL (patch / kernel not available)")
    sys.exit(1)
orig_insert = cls._fused_qnorm_rope_kv_insert._vpd_orig
new_insert = cls._fused_qnorm_rope_kv_insert
orig_plain = rmod._plain_fp8_sparse_mla._vpd_orig
new_plain = rmod._plain_fp8_sparse_mla

inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float64) / 64))
_ang = torch.arange(MAXPOS, dtype=torch.float64)[:, None] * inv_freq[None, :]
COS_SIN = torch.cat([_ang.cos(), _ang.sin()], 1).float().contiguous().to(dev)
del _ang


def make_step(n, seed, swa_only):
    """One prefill step of n tokens over R sequences: inputs, two identical cache sets, ragged lists."""
    g = torch.Generator().manual_seed(seed)
    gg = torch.Generator(device=dev).manual_seed(seed)
    cuts = sorted(torch.randint(1, n, (R - 1,), generator=g).tolist()) if R > 1 else []
    lens = [b - a for a, b in zip([0] + cuts, cuts + [n])]
    pos, slot, seq_base, seq_cbase = [], [], [], []
    base = cbase = 0
    for ln in lens:
        ctx = int(torch.randint(0, CTX_MAX + 1, (1,), generator=g))
        p = torch.arange(ctx, ctx + ln)
        pos.append(p)
        slot.append(base + p)
        seq_base.append(torch.full((ln,), base))
        seq_cbase.append(torch.full((ln,), cbase))
        tot = ctx + ln
        base += (tot + BLOCK - 1) // BLOCK * BLOCK
        cbase += (tot // CR + BLOCK - 1) // BLOCK * BLOCK + BLOCK
    pos = torch.cat(pos).to(dev)
    slot = torch.cat(slot).to(dev)
    sbase = torch.cat(seq_base).to(dev)
    cb = torch.cat(seq_cbase).to(dev)
    swa = (torch.randn(base // BLOCK, BLOCK, D, generator=gg, device=dev)).to(fp8)
    # SWA window: positions max(0, p - 127) .. p of the token's own sequence
    off = torch.arange(WINDOW, device=dev) - (WINDOW - 1)
    wp = pos[:, None] + off[None, :]
    keep = wp >= 0
    swa_idx = (sbase[:, None] + wp)[keep].to(torch.int32)
    swa_ptr = torch.zeros(n + 1, dtype=torch.int32, device=dev)
    swa_ptr[1:] = keep.sum(1).cumsum(0)
    comp = topk_idx = topk_ptr = None
    if not swa_only:
        comp = (torch.randn(cbase // BLOCK, BLOCK, D, generator=gg, device=dev)).to(fp8)
        avail = (pos + 1) // CR
        k = avail.clamp(max=TOPK)
        r = (torch.rand(n, TOPK, generator=gg, device=dev) * avail[:, None].clamp(min=1)).long()
        keepk = torch.arange(TOPK, device=dev)[None, :] < k[:, None]
        topk_idx = (cb[:, None] + r)[keepk].to(torch.int32)
        topk_ptr = torch.zeros(n + 1, dtype=torch.int32, device=dev)
        topk_ptr[1:] = k.cumsum(0)
    q = (torch.randn(n, H, D, generator=gg, device=dev) * QMAG).to(torch.bfloat16)
    kv = torch.randn(n, D, generator=gg, device=dev).to(torch.bfloat16)
    sink = torch.randn(H, generator=gg, device=dev)
    return dict(q=q, kv=kv, pos=pos, slot=slot, swa=swa, swa_idx=swa_idx, swa_ptr=swa_ptr, comp=comp,
                topk_idx=topk_idx, topk_ptr=topk_ptr, sink=sink)


def make_layer(cache, sink):
    one = torch.ones(1, dtype=torch.float32, device=dev)
    return NS(_plain_fp8_kv=True, _use_aiter_sparse_mla=True, use_pcp=False, accepts_unnormed_unroped_query=False,
              swa_cache_layer=NS(kv_cache=cache, prefix="swa", block_size=BLOCK), rotary_emb=NS(cos_sin_cache=COS_SIN),
              _flashinfer_fp8_q_scale=one, _flashinfer_fp8_q_scale_inv=one.clone(), _flashinfer_fp8_kv_scale=one.clone(),
              eps=1e-6, n_local_heads=H, padded_heads=H, head_dim=D, scale=D**-0.5, attn_sink=sink, kv_mxfp8=False,
              _pads_q_by_copy=False)


def new_out(n, mxfp8):
    if mxfp8:
        return None, (torch.empty(n, H * D, dtype=fp8, device=dev), torch.empty(n, H * D // 32, dtype=torch.uint8,
                                                                                 device=dev))
    return torch.empty(n, H, D, dtype=torch.bfloat16, device=dev), None


def rows(out, outq):
    if outq is None:
        return out.float().view(out.shape[0], -1)
    codes, sc = outq
    n = codes.shape[0]
    return (codes.float().view(n, -1, 32) * torch.exp2(sc.float() - 127).view(n, -1, 1)).view(n, -1)


def attn(plain, layer, s, qx, cache, out, outq):
    plain(layer, qx, out, cache, s["swa_idx"], s["swa_ptr"], s["comp"], s["topk_idx"], s["topk_ptr"],
          positions=s["pos"], output_mxfp8=outq)


def md_of(s):
    return {"swa": NS(slot_mapping=s["slot"], block_size=BLOCK)}


def run_orig(s, cache, mxfp8):
    layer = make_layer(cache, s["sink"])
    q8 = orig_insert(layer, s["q"], s["kv"], s["pos"], md_of(s))
    out, outq = new_out(s["q"].shape[0], mxfp8)
    attn(orig_plain, layer, s, q8, cache, out, outq)
    return q8, rows(out, outq)


def run_new(s, cache, mxfp8):
    layer = make_layer(cache, s["sink"])
    qx = new_insert(layer, s["q"], s["kv"], s["pos"], md_of(s))
    out, outq = new_out(s["q"].shape[0], mxfp8)
    attn(new_plain, layer, s, qx, cache, out, outq)
    return qx, rows(out, outq)


def compare(a, b):
    d = (a - b).abs()
    ref = b.abs().max().item()
    rel = ((a - b).norm() / b.norm().clamp(min=1e-30)).item()
    cos = torch.nn.functional.cosine_similarity(a, b, dim=1)
    nz = b.abs().amax(1) > 0
    return d.max().item(), ref, rel, (cos[nz].min().item() if nz.any() else 1.0), (d > 0).float().mean().item()


# ---- B
for n in NS_:
    for kind in ("csa", "swa"):
        s = make_step(n, SEED + n + (0 if kind == "csa" else 1), kind == "swa")
        for mxfp8 in (True, False):
            ca, cb = s["swa"].clone(), s["swa"].clone()
            n_attn0, n_ins0 = psr._st["n_attn"], psr._st["n_fused"]
            q8, ref = run_orig(s, ca, mxfp8)
            qx, got = run_new(s, cb, mxfp8)
            torch.cuda.synchronize()
            tag = f"B: N {n} {kind} {'mxfp8' if mxfp8 else 'bf16'}"
            check(q8.dtype == fp8 and qx.dtype == torch.bfloat16 and qx.data_ptr() == s["q"].data_ptr(),
                  f"{tag}: original insert -> fp8 q, patched -> the raw bf16 q itself")
            check(psr._st["n_fused"] == n_ins0 + 1 and psr._st["n_attn"] == n_attn0 + 1 and not psr._st["broken"],
                  f"{tag}: KV-only insert + fused kernel ran (no fallback)")
            check(torch.equal(ca.view(torch.uint8), cb.view(torch.uint8)), f"{tag}: SWA cache bit-identical")
            mx, refmax, rel, cmin, frac = compare(got, ref)
            tol = 2 ** (-3 if mxfp8 else -7) * refmax
            print(f"     {tag}: max abs {mx:.3e} (max|ref| {refmax:.3e}), rel L2 {rel:.3e}, min row cos {cmin:.6f}, "
                  f"elements differing {100 * frac:.3f}%", flush=True)
            check(bool(got.isfinite().all()) and mx <= tol and cmin >= 0.999,
                  f"{tag}: patched vs original within {tol:.3e} abs, row cos >= 0.999")
            del ca, cb, q8, qx, ref, got
        del s
        torch.cuda.empty_cache()

# ---- C
n = psr._MIN - 1
s = make_step(n, SEED + 7, False)
c0 = psr._st["n_fused"]
q_small = new_insert(make_layer(s["swa"].clone(), s["sink"]), s["q"], s["kv"], s["pos"], md_of(s))
check(q_small.dtype == fp8 and psr._st["n_fused"] == c0, f"C: {n} tokens (< {psr._MIN}) keeps the fp8 Q pass")
n = psr._MIN
s = make_step(n, SEED + 8, False)
q_prof = new_insert(make_layer(s["swa"].clone(), s["sink"]), s["q"], s["kv"], s["pos"], None)
check(psr._st["n_fused"] == c0 and q_prof.dtype == torch.bfloat16, "C: profile run (metadata None) -> stock (no insert)")
ca, cb = s["swa"].clone(), s["swa"].clone()
q8, ref = run_orig(s, ca, True)
real = psr._st["fwd"]


def boom(*a, **k):
    raise ValueError("test: fused kernel refused")


psr._st["fwd"] = boom
qx, got = run_new(s, cb, True)
torch.cuda.synchronize()
check(psr._st["broken"], "C: a failing fused call turns the hook off")
layer = make_layer(cb, s["sink"])
check(torch.equal(psr._q_fp8(layer, s["q"], s["pos"], cb).view(torch.uint8), q8.view(torch.uint8)),
      "C: fallback Q op (Q-only full-cache op) gives the original insert's fp8 q bit for bit")
mx, refmax, rel, cmin, frac = compare(got, ref)
check(mx == 0.0 or cmin >= 0.99999, f"C: fallback output = original (max abs {mx:.3e}, min row cos {cmin:.7f})")
q_after = new_insert(make_layer(s["swa"].clone(), s["sink"]), s["q"], s["kv"], s["pos"], md_of(s))
check(q_after.dtype == fp8, "C: after the failure the insert keeps the fp8 Q pass")
psr._st["fwd"], psr._st["broken"] = real, False
del s, ca, cb, q8, ref, qx, got
torch.cuda.empty_cache()

# ---- D
flush = torch.empty(1 << 29, dtype=torch.uint8, device=dev)


def bench(fn, reps=REPS):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        flush.zero_()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b))
    ts.sort()
    return ts[len(ts) // 2] * 1000.0


for n in TIME_NS:
    for kind in ("csa", "swa"):
        s = make_step(n, SEED + 100 + n, kind == "swa")
        ca, cb = s["swa"].clone(), s["swa"].clone()
        la, lb = make_layer(ca, s["sink"]), make_layer(cb, s["sink"])
        md = md_of(s)
        out, outq = new_out(n, True)
        q8 = orig_insert(la, s["q"], s["kv"], s["pos"], md)
        t_ins_o = bench(lambda: orig_insert(la, s["q"], s["kv"], s["pos"], md))
        t_ins_n = bench(lambda: new_insert(lb, s["q"], s["kv"], s["pos"], md))
        t_att_o = bench(lambda: attn(orig_plain, la, s, q8, ca, out, outq))
        t_att_n = bench(lambda: attn(new_plain, lb, s, s["q"], cb, out, outq))
        t_o = bench(lambda: attn(orig_plain, la, s, orig_insert(la, s["q"], s["kv"], s["pos"], md), ca, out, outq))
        t_n = bench(lambda: attn(new_plain, lb, s, new_insert(lb, s["q"], s["kv"], s["pos"], md), cb, out, outq))
        print(f"D: N {n:6d} {kind}: insert {t_ins_o:8.1f} -> {t_ins_n:8.1f} us, attention {t_att_o:8.1f} -> "
              f"{t_att_n:8.1f} us, layer {t_o:8.1f} -> {t_n:8.1f} us (saves {t_o - t_n:7.1f} us/layer, "
              f"x{LAYERS} = {(t_o - t_n) * LAYERS / 1000:.2f} ms/step)", flush=True)
        check(not psr._st["broken"], f"D: N {n} {kind}: fused path stayed on")
        del s, ca, cb, la, lb, out, outq, q8
        torch.cuda.empty_cache()

print(f"counters: {dict((k, v) for k, v in psr._st.items() if k.startswith('n_'))}")
print("RESULT " + ("PASS" if not fails else f"FAIL ({len(fails)}: {fails[:3]})"))
sys.exit(1 if fails else 0)
