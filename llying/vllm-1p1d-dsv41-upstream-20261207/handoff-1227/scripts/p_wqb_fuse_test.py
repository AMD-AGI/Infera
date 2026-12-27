#!/usr/bin/env python3
"""Test of instr/p_wqb_fuse.py (prefill wq_b GEMM writes the attention's fp8 q: RoPE + q_scale + e4m3 in the epilogue
of a vendored aiter 0.1.29 FlyDSL mxpsh kernel, instr/vendor/flydsl-mxpsh-q8rope) on top of instr/p_smla_rope.py (k02).

One GPU, engine image (scripts/p_wqb_fuse_test.sh <name>; both vendor dirs mounted under /opt/vpd as the arm does).
Real layer shapes: per rank 64 heads x 512, qr [M, 1280] bf16, wq_b [32768, 1280] e4m3 with 32x32 e8m0 block scales
(WEIGHTS=real: layer LAYER's wq_b / q_norm from the checkpoint, else random), preshuffled (16, 16) like the engine.
Stock = the image's ops: rocm_mxfp8_block32_gemm_quant (mxfp8_e4m3_quantize + aiter FlyDSL GEMM, bf16 q) -> Q-only
fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert (fp8 q). k39 = stock GEMM -> KV-only insert -> aiter#7997
raw-q attention. New = fused GEMM (fp8 q) -> KV-only insert -> native fp8-q attention.

  A. patch / load: forward, _wq_b_proj, _fused_qnorm_rope_kv_insert wrapped (ours outermost, over p_smla_rope's); the
     vendored kernel loads (blob checks); tuned tile per M printed.
  B. GEMM numerics, M in NS (2048,16384,32768,30001) x PACKS (0,1): epi "q8" (no RoPE) vs the stock bf16 q cast
     (clamp +-448, e4m3 RNE): every code equal; epi "q8rope" vs the stock fp8 q: the 448 nope columns of every head
     equal, RoPE columns equal except <= 1e-4 of codes one e4m3 step away (printed); a QMAG=300 run (saturation) has no
     NaN and the same agreement.
  C. dispatch through the hooks (stand-in layer, thread-local positions, metadata stub): a >= MIN step -> fp8 q equal to
     B's; MIN-1 tokens and a metadata-None (profile) call -> the stock bf16 q (the latter compiles once, "warmed");
     the insert hook on fp8 q -> KV-only insert, SWA cache bit-identical to the stock insert's, q returned as is; on bf16
     q -> p_smla_rope's (raw q); a failing kernel -> stock bf16 q (bit-identical) and the hook off.
  D. one layer end to end at NS_ATT (16384) x {csa, swa}: MXFP8 attention output new vs stock: max abs <= 2^-3 x
     max|ref|, min row cos >= 0.999 (k02's bounds; expected ~identical), new vs k39 printed.
  E. timing at TIME_NS (16384,32768), csa / swa: GEMM stock (bf16) vs fused (pack 0 / 1), attention raw (k02) vs
     native fp8 q, cos|sin gather, and the layer chain k39 vs new; median of REPS after a MALL flush; ms/step = per-layer
     saving x LAYERS (20 full layers in a 32k step); peak-memory delta of the chain.
Env: NS, NS_ATT, TIME_NS, PACKS, WEIGHTS (random|real), LAYER (3), R (3), CTX_MAX (32768), REPS (20), LAYERS (20), QMAG
(qr std, 1.0), SEED.
"""
import os
import sys

os.environ.update(VLLM_ROCM_USE_AITER="1", VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA="True", VPD_P_SMLA_ROPE="1",
                  VPD_P_WQB_FUSE="1")
sys.path.insert(0, "/shared_nfs/liyingli/vllm-pd-dpsk/w-up/instr")
import p_smla_rope as psr  # noqa: E402  (k02's hook first, as the .pth order does)
import p_wqb_fuse as pwf  # noqa: E402

from types import SimpleNamespace as NS  # noqa: E402

import torch  # noqa: E402

H, D, KQ, WINDOW, TOPK, BLOCK, CR = 64, 512, 1280, 128, 512, 128, 4
N_OUT = H * D
NS_ = [int(s) for s in os.environ.get("NS", "2048,16384,32768,30001").split(",")]
NS_ATT = [int(s) for s in os.environ.get("NS_ATT", "16384").split(",")]
TIME_NS = [int(s) for s in os.environ.get("TIME_NS", "16384,32768").split(",")]
PACKS = [int(s) for s in os.environ.get("PACKS", "0,1").split(",")]
WEIGHTS = os.environ.get("WEIGHTS", "random")
LAYER = int(os.environ.get("LAYER", "3"))
CKPT = os.environ.get("CKPT", "/shared_nfs/huggingface_models/deepseek-ai/DeepSeek-V4.1-Flash")
R = int(os.environ.get("R", "3"))
CTX_MAX = int(os.environ.get("CTX_MAX", "32768"))
REPS = int(os.environ.get("REPS", "20"))
LAYERS = int(os.environ.get("LAYERS", "20"))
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
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.kernels.linear.mxfp8.rocm_block32_gemm import rocm_mxfp8_block32_gemm_quant
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize
except Exception as e:  # noqa: BLE001
    print(f"RESULT FAIL (imports: {e!r})")
    sys.exit(1)
cls = rmod.DeepseekV41ROCMAiterMLAAttention
ins = cls._fused_qnorm_rope_kv_insert
check(getattr(ins, "_vpd_wqb", False), "A: _fused_qnorm_rope_kv_insert outermost wrapper is p_wqb_fuse's")
check(hasattr(getattr(ins, "_vpd_orig", None), "_vpd_orig"), "A: ... wrapping p_smla_rope's wrapper")
check(hasattr(cls._wq_b_proj, "_vpd_orig") and hasattr(cls.forward, "_vpd_orig"), "A: _wq_b_proj / forward wrapped")
check(hasattr(rmod._plain_fp8_sparse_mla, "_vpd_orig"), "A: rocm._plain_fp8_sparse_mla is the p_smla_rope wrapper")
check(bool(getattr(rmod, "_ON_GFX950", False)), "A: gfx950")
check(psr.kernel() is not None, f"A: aiter#7997 sparse_mla_fwd loads ({psr._st['src']})")
check(pwf.kernel() is not None, f"A: vendored q8rope GEMM loads ({pwf._st['src']})")
if fails:
    print("RESULT FAIL (patch / kernels not available)")
    sys.exit(1)
for m_ in sorted(set(NS_ + TIME_NS + NS_ATT + [pwf._MIN])):
    print(f"     tuned tile M {m_}: {pwf.tile(m_, N_OUT, KQ)}", flush=True)
check(pwf.tile(32768, N_OUT, KQ) is not None, "A: M 32768 has a plain mxpsh tuned row")
new_wqb = cls._wq_b_proj
orig_wqb = cls._wq_b_proj._vpd_orig
new_insert = cls._fused_qnorm_rope_kv_insert
k02_insert = new_insert._vpd_orig
orig_insert = k02_insert._vpd_orig
orig_plain = rmod._plain_fp8_sparse_mla._vpd_orig
k02_plain = rmod._plain_fp8_sparse_mla

# ---- weights
g0 = torch.Generator(device=dev).manual_seed(SEED)
if WEIGHTS == "real":
    import json

    from safetensors import safe_open

    wmap = json.load(open(os.path.join(CKPT, "model.safetensors.index.json")))["weight_map"]

    def _get(name):
        with safe_open(os.path.join(CKPT, wmap[name]), "pt", device="cpu") as f:
            return f.get_tensor(name)

    W8 = _get(f"layers.{LAYER}.attn.wq_b.weight").to(dev)
    WS = _get(f"layers.{LAYER}.attn.wq_b.scale").view(torch.uint8).to(dev).contiguous()
    QNW = _get(f"layers.{LAYER}.attn.q_norm.weight").to(dev).float()
else:
    W8 = (torch.randn(N_OUT, KQ, generator=g0, device=dev) * 2).clamp(-448, 448).to(fp8)
    WS = (torch.randint(-3, 2, (N_OUT // 32, KQ // 32), generator=g0, device=dev) + 120).to(torch.uint8)
    QNW = torch.ones(KQ, device=dev)
assert W8.dtype == fp8 and tuple(W8.shape) == (N_OUT, KQ) and tuple(WS.shape) == (N_OUT // 32, KQ // 32)
WPRE = rocm_aiter_ops.shuffle_weight(W8, (16, 16)).contiguous()
print(f"     weights {WEIGHTS} (layer {LAYER}): wq_b {tuple(W8.shape)}, scale e8m0 range "
      f"[{int(WS.min())}, {int(WS.max())}]", flush=True)


class FakeWqB:
    """The engine's wq_b after process_weights_after_loading (weight replaced by the preshuffled one)."""

    def __init__(self):
        self.weight = WPRE
        self.weight_preshuffled = WPRE
        self.weight_scale = WS
        self.bias = None

    def __call__(self, x):
        return rocm_mxfp8_block32_gemm_quant(x, self.weight, self.weight_scale, x.dtype, self.weight_preshuffled)


WQB = FakeWqB()
inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float64) / 64))
_ang = torch.arange(MAXPOS, dtype=torch.float64)[:, None] * inv_freq[None, :]
COS_SIN = torch.cat([_ang.cos(), _ang.sin()], 1).float().contiguous().to(dev)
del _ang


def make_layer(cache, sink=None):
    one = torch.ones(1, dtype=torch.float32, device=dev)
    return NS(_plain_fp8_kv=True, _use_aiter_sparse_mla=True, use_pcp=False, accepts_unnormed_unroped_query=False,
              swa_cache_layer=NS(kv_cache=cache, prefix="swa", block_size=BLOCK), rotary_emb=NS(cos_sin_cache=COS_SIN),
              _flashinfer_fp8_q_scale=one, _flashinfer_fp8_q_scale_inv=one.clone(), _flashinfer_fp8_kv_scale=one.clone(),
              eps=1e-6, n_local_heads=H, padded_heads=H, head_dim=D, scale=D**-0.5,
              attn_sink=sink if sink is not None else torch.zeros(H, device=dev), kv_mxfp8=False,
              _pads_q_by_copy=False, wq_b=WQB)


def make_qr(n, seed, mag=QMAG):
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn(n, KQ, generator=g, device=dev)
    x = x * torch.rsqrt(x.pow(2).mean(1, keepdim=True) + 1e-6) * QNW[None, :] * mag
    return x.to(torch.bfloat16).contiguous()


def make_pos(n, seed):
    g = torch.Generator(device=dev).manual_seed(seed)
    p = torch.randint(0, MAXPOS, (n,), generator=g, device=dev)
    p[0], p[-1] = 0, MAXPOS - 1
    return p.contiguous()


def stock_q8(layer, qr, pos, cache):
    qb = WQB(qr).view(-1, H, D)
    return qb, psr._q_fp8(layer, qb, pos, cache)


def fused(qr, pos, epi, pack):
    x_q, x_scale = mxfp8_e4m3_quantize(qr)
    cs = COS_SIN.index_select(0, pos).contiguous()
    one = torch.ones(1, dtype=torch.float32, device=dev)
    return pwf.gemm_q8(x_q, x_scale, WPRE, WS, cs, one, pwf.tile(qr.shape[0], N_OUT, KQ), epi=epi, pack=pack)


def code_diff(a, b):
    """|code a - code b| for e4m3 codes as a monotone integer line (sign-magnitude -> two's-complement order)."""
    assert a.dtype == fp8 and b.dtype == fp8 and a.shape == b.shape, (a.dtype, b.dtype, a.shape, b.shape)

    def lin(x):
        u = x.view(torch.uint8).to(torch.int32)
        return torch.where(u >= 128, -(u - 128), u)
    return (lin(a) - lin(b)).abs()


# ---- B
empty_cache = torch.zeros(1, BLOCK, D, dtype=fp8, device=dev)
for n in NS_:
    if pwf.tile(n, N_OUT, KQ) is None:
        # aiter's tuned row for this M is not a plain mxpsh kernel (e.g. the 8-wave one): the hook keeps the stock
        # GEMM there (C checks the dispatch); nothing to compare.
        print(f"     B: M {n}: tuned row is not a plain mxpsh kernel -> stock path by design, skipped", flush=True)
        continue
    for mag in ((QMAG, 300.0) if n == NS_[0] else (QMAG,)):
        qr, pos = make_qr(n, SEED + n, mag), make_pos(n, SEED + n + 1)
        layer = make_layer(empty_cache)
        qb, q8_ref = stock_q8(layer, qr, pos, empty_cache)
        cast_ref = qb.float().clamp(-448, 448).to(fp8).view(n, N_OUT)
        q8_ref = q8_ref.view(n, H, D)
        for pack in PACKS:
            tag = f"B: M {n} qmag {mag:g} pack {pack}"
            try:
                o1 = fused(qr, pos, "q8", pack)
                o2 = fused(qr, pos, "q8rope", pack).view(n, H, D)
                torch.cuda.synchronize()
            except Exception as e:  # noqa: BLE001
                check(False, f"{tag}: fused GEMM ran ({e!r})")
                continue
            d1 = code_diff(o1, cast_ref)
            check(int(d1.max()) == 0, f"{tag}: epi q8 = stock bf16 q cast to e4m3, every code "
                  f"(differing {int((d1 > 0).sum())} of {d1.numel()})")
            dn = code_diff(o2[:, :, :448], q8_ref[:, :, :448])
            dr = code_diff(o2[:, :, 448:], q8_ref[:, :, 448:])
            fr = (dr > 0).float().mean().item()
            print(f"     {tag}: q8rope nope codes differing {int((dn > 0).sum())}, RoPE codes differing "
                  f"{int((dr > 0).sum())} ({100 * fr:.5f}%), max step {int(dr.max())}; saturated "
                  f"{(q8_ref.view(torch.uint8) & 0x7F == 0x7E).float().mean().item() * 100:.3f}%", flush=True)
            check(int(dn.max()) == 0 and int(dr.max()) <= 1 and fr <= 1e-4 and not torch.isnan(o2.float()).any(),
                  f"{tag}: q8rope = stock fp8 q (nope exact, RoPE <= 1e-4 one step away, no NaN)")
            del o1, o2
        del qr, pos, qb, q8_ref, cast_ref
        torch.cuda.empty_cache()


# ---- C
def md_of(slot):
    return {"swa": NS(slot_mapping=slot, block_size=BLOCK)}


def call_hook(layer, qr, pos, md):
    pwf._md = lambda: md
    pwf._tl.layer, pwf._tl.pos = layer, pos
    try:
        return new_wqb(layer, qr)
    finally:
        pwf._tl.layer, pwf._tl.pos = None, None


n = next((m_ for m_ in (4096, 8192, 16384, 32768) if pwf.tile(m_, N_OUT, KQ) is not None), 32768)
print(f"     C: dispatch tests at M {n}", flush=True)
qr, pos = make_qr(n, SEED + 11), make_pos(n, SEED + 12)
nblk = n // BLOCK + 2
cache = torch.randn(nblk, BLOCK, D, device=dev).to(fp8)
slot = torch.randperm(nblk * BLOCK, device=dev)[:n].contiguous()
kv = torch.randn(n, D, device=dev).to(torch.bfloat16)
layer = make_layer(cache)
c0 = pwf._st["n_fused"]
qh = call_hook(layer, qr, pos, md_of(slot))
qb, q8_ref = stock_q8(layer, qr, pos, empty_cache)
check(qh.dtype == fp8 and pwf._st["n_fused"] == c0 + 1, f"C: >= MIN step -> fused fp8 q (got {qh.dtype})")
if qh.dtype == fp8:
    check(int(code_diff(qh.view(n, H, D)[:, :, :448], q8_ref[:, :, :448]).max()) == 0, "C: hook q = stock (nope codes)")
else:
    print("RESULT FAIL (fused path did not run in C; see the [p_wqb_fuse] log line above)")
    sys.exit(1)
nt = next((m_ for m_ in (2048, 3072, 4096) if pwf.tile(m_, N_OUT, KQ) is None and m_ >= pwf._MIN), None)
if nt is not None:
    qt = call_hook(layer, make_qr(nt, SEED + 13), make_pos(nt, SEED + 14), md_of(slot[:nt]))
    check(qt.dtype == torch.bfloat16 and not pwf._st["broken"],
          f"C: M {nt} (tuned row not plain mxpsh) -> stock bf16 q, hook stays on")
    del qt
c1 = pwf._st["n_small"]
qs = call_hook(layer, qr[: pwf._MIN - 1].contiguous(), pos[: pwf._MIN - 1].contiguous(), md_of(slot))
check(qs.dtype == torch.bfloat16 and pwf._st["n_small"] == c1 + 1, f"C: {pwf._MIN - 1} tokens -> stock bf16 q")
warmed0 = pwf._st["warmed"]
qp = call_hook(layer, qr, pos, None)
check(qp.dtype == torch.bfloat16 and torch.equal(qp, qb.view(n, N_OUT)), "C: profile run (metadata None) -> stock bf16")
check(pwf._st["warmed"] or warmed0, "C: profile run compiled the kernel once (warm)")
ca, cb = cache.clone(), cache.clone()
la, lb = make_layer(ca), make_layer(cb)
_ = orig_insert(la, qb, kv, pos, md_of(slot))
qi = new_insert(lb, qh.view(n, H, D), kv, pos, md_of(slot))
torch.cuda.synchronize()
check(qi.data_ptr() == qh.data_ptr() and qi.dtype == fp8, "C: insert hook returns the fused fp8 q itself")
check(torch.equal(ca.view(torch.uint8), cb.view(torch.uint8)), "C: SWA cache bit-identical to the stock insert's")
qk = new_insert(make_layer(cache.clone()), qb, kv, pos, md_of(slot))
check(qk.dtype == torch.bfloat16 and qk.data_ptr() == qb.data_ptr(), "C: bf16 q -> p_smla_rope's insert (raw q)")
real_gemm = pwf.gemm_q8


def boom(*a, **k):
    raise ValueError("test: fused GEMM refused")


pwf.gemm_q8 = boom
qf = call_hook(layer, qr, pos, md_of(slot))
check(pwf._st["broken"] and qf.dtype == torch.bfloat16 and torch.equal(qf, qb.view(n, N_OUT)),
      "C: a failing fused GEMM -> stock bf16 q (bit-identical) and the hook off")
qf2 = call_hook(layer, qr, pos, md_of(slot))
check(qf2.dtype == torch.bfloat16, "C: after the failure wq_b keeps the bf16 q")
pwf.gemm_q8, pwf._st["broken"] = real_gemm, False
del qr, pos, cache, slot, kv, qh, qb, q8_ref, qs, qp, ca, cb, qi, qk, qf, qf2
torch.cuda.empty_cache()


# ---- D / E helpers (k02 test's step builder)
def make_step(n, seed, swa_only):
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
    qr = make_qr(n, seed + 5)
    kv = torch.randn(n, D, generator=gg, device=dev).to(torch.bfloat16)
    sink = torch.randn(H, generator=gg, device=dev)
    return dict(qr=qr, kv=kv, pos=pos, slot=slot, swa=swa, swa_idx=swa_idx, swa_ptr=swa_ptr, comp=comp,
                topk_idx=topk_idx, topk_ptr=topk_ptr, sink=sink)


def new_out(n):
    return None, (torch.empty(n, H * D, dtype=fp8, device=dev), torch.empty(n, H * D // 32, dtype=torch.uint8,
                                                                             device=dev))


def rows(outq):
    codes, sc = outq
    n = codes.shape[0]
    return (codes.float().view(n, -1, 32) * torch.exp2(sc.float() - 127).view(n, -1, 1)).view(n, -1)


def attn(plain, layer, s, qx, cache, outq):
    plain(layer, qx, None, cache, s["swa_idx"], s["swa_ptr"], s["comp"], s["topk_idx"], s["topk_ptr"],
          positions=s["pos"], output_mxfp8=outq)


def chain(kind, s, layer, cache, outq):
    """One layer from qr: 'stock', 'k39' or 'new'."""
    md = md_of(s["slot"])
    if kind == "new":
        q = call_hook(layer, s["qr"], s["pos"], md).view(-1, H, D)
        q = new_insert(layer, q, s["kv"], s["pos"], md)
        attn(k02_plain, layer, s, q, cache, outq)
    elif kind == "k39":
        q = orig_wqb(layer, s["qr"]).view(-1, H, D)
        q = k02_insert(layer, q, s["kv"], s["pos"], md)
        attn(k02_plain, layer, s, q, cache, outq)
    else:
        q = orig_wqb(layer, s["qr"]).view(-1, H, D)
        q = orig_insert(layer, q, s["kv"], s["pos"], md)
        attn(orig_plain, layer, s, q, cache, outq)
    return q


def compare(a, b):
    d = (a - b).abs()
    ref = b.abs().max().item()
    rel = ((a - b).norm() / b.norm().clamp(min=1e-30)).item()
    cos = torch.nn.functional.cosine_similarity(a, b, dim=1)
    nz = b.abs().amax(1) > 0
    return d.max().item(), ref, rel, (cos[nz].min().item() if nz.any() else 1.0), (d > 0).float().mean().item()


# ---- D
for n in NS_ATT:
    if pwf.tile(n, N_OUT, KQ) is None:
        print(f"D: N {n}: no plain mxpsh row -> stock path, skipped", flush=True)
        continue
    for kind in ("csa", "swa"):
        s = make_step(n, SEED + 50 + n + (kind == "swa"), kind == "swa")
        res = {}
        for c in ("stock", "k39", "new"):
            cache = s["swa"].clone()
            _, outq = new_out(n)
            f0 = pwf._st["n_fused"]
            chain(c, s, make_layer(cache, s["sink"]), cache, outq)
            torch.cuda.synchronize()
            res[c] = (rows(outq), cache)
            if c == "new":
                check(pwf._st["n_fused"] == f0 + 1 and not pwf._st["broken"], f"D: N {n} {kind}: fused path ran")
        tag = f"D: N {n} {kind}"
        check(torch.equal(res["new"][1].view(torch.uint8), res["stock"][1].view(torch.uint8)),
              f"{tag}: SWA cache new = stock")
        for other in ("stock", "k39"):
            mx, refmax, rel, cmin, frac = compare(res["new"][0], res[other][0])
            print(f"     {tag}: new vs {other}: max abs {mx:.3e} (max|ref| {refmax:.3e}), rel L2 {rel:.3e}, min row "
                  f"cos {cmin:.6f}, differing {100 * frac:.4f}%", flush=True)
            if other == "stock":
                check(bool(res["new"][0].isfinite().all()) and mx <= 2 ** -3 * refmax and cmin >= 0.999,
                      f"{tag}: new vs stock within 2^-3 max|ref|, row cos >= 0.999")
        del s, res
        torch.cuda.empty_cache()

# ---- E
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


def peak(fn):
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / 2**30


for n in TIME_NS:
    if pwf.tile(n, N_OUT, KQ) is None:
        print(f"E: N {n}: no plain mxpsh row -> stock path, skipped", flush=True)
        continue
    for kind in ("csa", "swa"):
        s = make_step(n, SEED + 100 + n, kind == "swa")
        cache = s["swa"].clone()
        layer = make_layer(cache, s["sink"])
        md = md_of(s["slot"])
        _, outq = new_out(n)
        x_q, x_scale = mxfp8_e4m3_quantize(s["qr"])
        cs = COS_SIN.index_select(0, s["pos"]).contiguous()
        p = pwf.tile(n, N_OUT, KQ)
        one = layer._flashinfer_fp8_q_scale_inv
        t_g_stock = bench(lambda: WQB(s["qr"]))
        t_quant = bench(lambda: mxfp8_e4m3_quantize(s["qr"]))
        t_cs = bench(lambda: COS_SIN.index_select(0, s["pos"]).contiguous())
        t_g_new = {pk: bench(lambda pk=pk: pwf.gemm_q8(x_q, x_scale, WPRE, WS, cs, one, p, pack=pk)) for pk in PACKS}
        t_g_q8 = {pk: bench(lambda pk=pk: pwf.gemm_q8(x_q, x_scale, WPRE, WS, cs, one, p, epi="q8", pack=pk))
                  for pk in PACKS}
        qb = WQB(s["qr"]).view(n, H, D)
        q8 = pwf.gemm_q8(x_q, x_scale, WPRE, WS, cs, one, p).view(n, H, D)
        t_ins = bench(lambda: k02_insert(layer, qb, s["kv"], s["pos"], md))
        t_a_raw = bench(lambda: attn(k02_plain, layer, s, qb, cache, outq))
        t_a_fp8 = bench(lambda: attn(k02_plain, layer, s, q8, cache, outq))
        print(f"E: N {n:6d} {kind}: GEMM stock bf16 {t_g_stock:7.1f} us (quant {t_quant:5.1f}); fused q8rope "
              + ", ".join(f"pack{pk} {t + t_quant:7.1f}" for pk, t in t_g_new.items())
              + " (q8 no-RoPE " + ", ".join(f"pack{pk} {t + t_quant:7.1f}" for pk, t in t_g_q8.items())
              + f") us incl. quant; cos|sin gather {t_cs:5.1f} us/step; KV insert {t_ins:6.1f}; attention raw bf16 q "
              f"{t_a_raw:7.1f} -> native fp8 q {t_a_fp8:7.1f} us", flush=True)
        for pk in PACKS:
            pwf._PACK = pk
            t_k39 = bench(lambda: chain("k39", s, layer, cache, outq))
            t_new = bench(lambda: chain("new", s, layer, cache, outq))
            m_k39 = peak(lambda: chain("k39", s, layer, cache, outq))
            m_new = peak(lambda: chain("new", s, layer, cache, outq))
            print(f"E: N {n:6d} {kind} pack{pk}: layer k39 {t_k39:8.1f} -> new {t_new:8.1f} us (saves "
                  f"{t_k39 - t_new:7.1f} us/layer, x{LAYERS} = {(t_k39 - t_new) * LAYERS / 1000:.2f} ms/step; chain "
                  f"peak {m_k39:.2f} -> {m_new:.2f} GiB)", flush=True)
        check(not pwf._st["broken"], f"E: N {n} {kind}: fused path stayed on")
        del s, cache, layer, outq, x_q, x_scale, cs, qb, q8
        torch.cuda.empty_cache()

print(f"counters: {dict((k, v) for k, v in pwf._st.items() if k.startswith('n_'))}")
print("RESULT " + ("PASS" if not fails else f"FAIL ({len(fails)}: {fails[:3]})"))
sys.exit(1 if fails else 0)
