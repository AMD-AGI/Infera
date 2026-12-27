#!/usr/bin/env python3
"""mHC kernel test + microbench for DSV4.1 on MI355X (analysis/mhc-speedup.zh-CN.md). One GPU, engine image:
  GPU=<i> bash scripts/mhc_test.sh <name> [VAR=value ...]

  A. instr/mhc_l0_mega.py (VPD_MHC_L0=1): the layer-0 entry seam through Mega-MHC no-post (identity pre, unfolded
     hc_attn_fn packed, fused attn RMSNorm, bf16 and MXFP8 out) vs the stock path (expand copy + TileLang
     mhc_pre_delayed_tilelang with the folded fn on the 2-D embedding + RMSNorm) vs an fp64 reference.
     Gate (RESULT PASS/FAIL): hook installed; post/comb/next_pre within GATE_TOL of fp64; bf16 layer input within
     1 bf16 ulp of the fp64 RMSNorm; MXFP8 scales bit-exact and codes == RNE(norm / scale) on >= 1-1e-4 of elements;
     returned residual is the input; graph replay == eager. Timing (CUDA graph) per T in L0_TS.
  B. the hc expand copy: x.unsqueeze(1).expand().contiguous() vs torch.cat([x]*4, -1) (bit-identical), per T.
  C. post seams (38 per P step at 32k, 77 per D step): stock Mega-MHC (variant chosen by aiter) vs the generic HIP
     kernel at explicit split_k (GEN_SPLITS) vs FlyDSL Mega-MHC (aiter.ops.flydsl, auto policy + FLY_CFGS), bf16 and
     mxfp8, T in SWEEP_TS; outputs compared with the stock kernel; timing in CUDA graphs over rotating buffer sets
     (> MALL). Informational ("RESULT seam ..."), the P / D step deltas are printed at the end.
Real layer-0 / layer-2 hc weights, attn/ffn norms and embedding rows are read from MODEL_DIR when it is mounted.
Env: L0_TS, SWEEP_TS, GEN_SPLITS (2,4,5,8), FLY (1), FLY_CFGS (JSON list of config dicts), DTYPES (bf16,mxfp8),
     REPS (20), ROUNDS (5), MIN_BYTES (6e8), GATE_TOL (5e-5), SECTIONS (ABC), MODEL_DIR.
"""
import json
import os
import sys
import types

os.environ.setdefault("VLLM_ROCM_USE_AITER", "1")
os.environ["VPD_MHC_L0"] = "1"
sys.path.insert(0, "/shared_nfs/liyingli/vllm-pd-dpsk/w-up/instr")
import mhc_l0_mega  # noqa: E402  (import hook before vLLM's DSV4.1 model module loads)

import torch  # noqa: E402

H, HC = 5120, 4
RMS_EPS, HC_EPS, POST_MULT, SINK = 1e-20, 1e-6, 2.0, 20
NORM_EPS = 1e-20
L0_TS = [int(s) for s in os.environ.get("L0_TS", "963,1152,4096,32768").split(",")]
SWEEP_TS = [int(s) for s in os.environ.get("SWEEP_TS", "963,1024,1056,1152,1280,1536,2048,4096,16384,32768").split(",")]
GEN_SPLITS = [int(s) for s in os.environ.get("GEN_SPLITS", "2,4,5,8").split(",") if s]
DTYPES = os.environ.get("DTYPES", "bf16,mxfp8").split(",")
FLY = os.environ.get("FLY", "1") == "1"
REPS = int(os.environ.get("REPS", "20"))
ROUNDS = int(os.environ.get("ROUNDS", "5"))
MIN_BYTES = float(os.environ.get("MIN_BYTES", "6e8"))
GATE_TOL = float(os.environ.get("GATE_TOL", "5e-5"))
SECTIONS = os.environ.get("SECTIONS", "ABC")
MODEL_DIR = os.environ.get("MODEL_DIR", "/shared_nfs/huggingface_models/deepseek-ai/DeepSeek-V4.1-Flash")
DEFAULT_FLY_CFGS = [
    # large T: column kernel with the x1 LDS stage (the auto policy picks the 64-token kernel at >= 16k)
    {"BLOCK_M": 16, "WARP_SPLIT": "cols", "WARPS_PER_WG": 8, "NUM_KSPLIT": 1, "TILE_K": 64, "X1_LDS_SLOTS": 12,
     "SEG128": True, "NT_ST": True, "NT_LD": True},
    {"BLOCK_M": 32, "WARP_SPLIT": "tokens", "WARPS_PER_WG": 2, "NUM_KSPLIT": 1, "TILE_K": 64, "SEG128": True,
     "NT_ST": True, "NT_LD": True},
    # 1025..2048 rows (HIP mid2048 uses only 2 splits -> <= 160 WGs): 4 / 5 column splits
    {"BLOCK_M": 16, "WARP_SPLIT": "cols", "WARPS_PER_WG": 8, "NUM_KSPLIT": 4, "TILE_K": 32},
    {"BLOCK_M": 16, "WARP_SPLIT": "cols", "WARPS_PER_WG": 4, "NUM_KSPLIT": 4, "TILE_K": 64},
    {"BLOCK_M": 16, "WARP_SPLIT": "cols", "WARPS_PER_WG": 8, "NUM_KSPLIT": 5, "TILE_K": 32},
]
FLY_CFGS = json.loads(os.environ["FLY_CFGS"]) if os.environ.get("FLY_CFGS") else DEFAULT_FLY_CFGS
dev = torch.device("cuda")
fails = []
results = []


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        fails.append(msg)


def res(line):
    results.append(line)
    print("RESULT " + line, flush=True)


# ---------------------------------------------------------------- weights
def load_weights():
    w = {}
    try:
        from safetensors import safe_open

        with open(os.path.join(MODEL_DIR, "model.safetensors.index.json")) as f:
            wmap = json.load(f)["weight_map"]
        names = ["layers.0.hc_attn_fn", "layers.0.hc_attn_scale", "layers.0.hc_attn_base", "layers.0.attn_norm.weight",
                 "layers.2.hc_ffn_fn", "layers.2.hc_ffn_scale", "layers.2.hc_ffn_base", "layers.2.ffn_norm.weight"]
        for n in names:
            with safe_open(os.path.join(MODEL_DIR, wmap[n]), "pt", device="cpu") as f:
                w[n] = f.get_tensor(n)
        with safe_open(os.path.join(MODEL_DIR, wmap["embed.weight"]), "pt", device="cpu") as f:
            sl = f.get_slice("embed.weight")
            rows = []
            g = torch.Generator().manual_seed(1)
            for a in torch.randint(0, sl.get_shape()[0] - 512, (8,), generator=g).tolist():
                rows.append(sl[a:a + 512])
            w["embed_rows"] = torch.cat(rows)
        print(f"weights from {MODEL_DIR}: " + ", ".join(f"{k} {tuple(v.shape)} {v.dtype}" for k, v in w.items()))
    except Exception as e:  # noqa: BLE001
        print(f"no checkpoint weights ({e!r}); random weights")
        g = torch.Generator().manual_seed(0)
        for p in ("layers.0.hc_attn", "layers.2.hc_ffn"):
            w[p + "_fn"] = torch.randn(24, HC * H, generator=g) * 2e-3
            w[p + "_scale"] = torch.tensor([0.5, 0.5, 0.5])
            w[p + "_base"] = torch.randn(24, generator=g) * 0.1
        w["layers.0.attn_norm.weight"] = torch.ones(H, dtype=torch.bfloat16)
        w["layers.2.ffn_norm.weight"] = torch.ones(H, dtype=torch.bfloat16)
        w["embed_rows"] = (torch.randn(4096, H, generator=g) * 0.02).to(torch.bfloat16)
    return {k: v.to(dev) for k, v in w.items()}


W = load_weights()


def seam_params(prefix, norm):
    return (W[prefix + "_fn"].float().contiguous(), W[prefix + "_scale"].float().contiguous(),
            W[prefix + "_base"].float().contiguous(), W[norm].to(torch.bfloat16).contiguous())


# ---------------------------------------------------------------- timing
def time_graph(calls):
    """calls: one closure per rotating buffer set. Eager warm-up on the capture stream CAP (Mega-MHC scratch and
    explicit workspaces are per stream), one CUDA graph of all calls, best of ROUNDS x REPS replays -> us per call."""
    for c in calls:  # everything already runs on CAP, the capture stream
        c()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=CAP):
        for c in calls:
            c()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(ROUNDS):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(REPS):
            g.replay()
        b.record()
        torch.cuda.synchronize()
        best = min(best, a.elapsed_time(b) * 1e3 / (REPS * len(calls)))
    del g
    return best


def nsets(bytes_per_set):
    return max(1, min(8, int(-(-MIN_BYTES // bytes_per_set))))


def ulp_bf16(ref):
    e = torch.floor(torch.log2(ref.abs().clamp_min(1e-30)))
    return torch.pow(2.0, e - 7)


def mx_ref(norm):
    """ue8m0 group-32 quant of the bf16 norm: scale = ceil_pow2(max(amax, 1e-10) / 448), codes = RNE(x / scale)."""
    x = norm.float().view(norm.shape[0], -1, 32)
    amax = x.abs().amax(-1).clamp_min(1e-10)
    bits = (amax * (1.0 / 448.0)).view(torch.int32)  # the kernels multiply by the fp32 reciprocal
    expo = ((bits + 0x7FFFFF) >> 23).clamp(1, 254)
    scale = (expo << 23).view(torch.float32)
    q = (x / scale.unsqueeze(-1)).to(torch.float8_e4m3fn).view(norm.shape)
    return q, expo.to(torch.uint8)


# One side stream for everything: Mega-MHC keeps its scratch per (device, stream) and an explicit workspace must be
# used on the stream it was prepared on, so eager checks, warm-ups and graph captures all run on CAP.
CAP = torch.cuda.Stream()
torch.cuda.set_stream(CAP)

from vllm._aiter_ops import rocm_aiter_ops  # noqa: E402
from aiter.ops.mega_mhc import mega_mhc, prepare_mega_mhc  # noqa: E402

print(f"device {torch.cuda.get_device_name()} CUs {torch.cuda.get_device_properties(0).multi_processor_count} "
      f"torch {torch.__version__}", flush=True)

# ================================================================ A. layer-0 seam
if "A" in SECTIONS:
    print("\n== A. layer-0 entry seam: stock (TileLang, folded fn) vs Mega-MHC no-post (mhc_l0_mega)", flush=True)
    import importlib

    mm = importlib.import_module("vllm.models.deepseek_v41.amd.model")
    check(getattr(mm.DeepseekV4DecoderLayer.forward, "_vpd_mhc_l0", False), "A: DeepseekV4DecoderLayer.forward wrapped")
    lay = types.SimpleNamespace(use_mega_mhc=True, fuse_seam_norm=True, hc_attn_fn_packed=object(), mono=None)
    x2 = torch.zeros(3, H, dtype=torch.bfloat16, device=dev)
    check(mhc_l0_mega.eligible(lay, x2, None, None), "A: eligible at model entry")
    check(not mhc_l0_mega.eligible(lay, x2.view(3, 1, H).expand(3, 4, H), None, None), "A: not for 3-D x")
    check(not mhc_l0_mega.eligible(types.SimpleNamespace(**{**vars(lay), "mono": object()}), x2, None, None),
          "A: not with mono decode")
    check(not mhc_l0_mega.eligible(types.SimpleNamespace(**{**vars(lay), "use_mega_mhc": False}), x2, None, None),
          "A: not without Mega-MHC")
    fn, scale, base, nw = seam_params("layers.0.hc_attn", "layers.0.attn_norm.weight")
    fn_b = fn.view(24, HC, H).sum(1).contiguous()  # finalize_mhc_broadcast_weights
    fn_packed = rocm_aiter_ops.mega_mhc_pack_fn(fn)
    try:
        import vllm.model_executor.kernels.mhc.tilelang  # noqa: F401  (registers torch.ops.vllm.mhc_pre_delayed_tilelang)

        stock_ok = hasattr(torch.ops.vllm, "mhc_pre_delayed_tilelang")
    except Exception as e:  # noqa: BLE001
        print(f"stock TileLang path unavailable: {e!r}")
        stock_ok = False

    def stock_l0(x):
        r = x.unsqueeze(1).expand(-1, HC, -1).contiguous()
        post, comb, li, npre = torch.ops.vllm.mhc_pre_delayed_tilelang(
            r, fn_b, scale, base, RMS_EPS, HC_EPS, HC_EPS, POST_MULT, SINK, None, x, None, NORM_EPS)
        out = torch.empty_like(li)
        torch.ops._C.rms_norm(out, li, nw, NORM_EPS)
        return r, post, comb, out, npre

    def mega_l0(x, mx, mode="expand"):
        r = mhc_l0_mega.expand(x, HC, mode)
        f = (rocm_aiter_ops.mhc_mega_post_pre_delayed_rms_norm_mxfp8 if mx
             else rocm_aiter_ops.mhc_mega_post_pre_delayed_rms_norm)
        out = f(r, fn_packed, scale, base, RMS_EPS, HC_EPS, HC_EPS, POST_MULT, SINK, None, None, None, None, nw,
                NORM_EPS, None)
        return (r, *out)

    for T in L0_TS:
        rows = W["embed_rows"]
        x = rows[torch.randint(0, rows.shape[0], (T,), device=dev)].contiguous()
        # fp64 reference (mhc_pre_delayed_torch in double, then the attention RMSNorm)
        xd = x.double()
        mixes = (xd @ fn_b.double().t()) * torch.rsqrt(xd.square().mean(-1, keepdim=True) + RMS_EPS)
        sd, bd = scale.double(), base.double()
        pre_r = torch.sigmoid(mixes[:, :4] * sd[0] + bd[:4]) + HC_EPS
        post_r = torch.sigmoid(mixes[:, 4:8] * sd[1] + bd[4:8]) * POST_MULT
        cm = (mixes[:, 8:].view(-1, 4, 4) * sd[2] + bd[8:].view(1, 4, 4))
        cm = torch.softmax(cm, -1) + HC_EPS
        cm = cm / (cm.sum(-2, keepdim=True) + HC_EPS)
        for _ in range(SINK - 1):
            cm = cm / (cm.sum(-1, keepdim=True) + HC_EPS)
            cm = cm / (cm.sum(-2, keepdim=True) + HC_EPS)
        norm_r = xd * torch.rsqrt(xd.square().mean(-1, keepdim=True) + NORM_EPS) * nw.double()

        def gate_err(post, comb, npre):
            return max((post.view(T, 4).double() - post_r).abs().max().item(),
                       (comb.view(T, 4, 4).double() - cm).abs().max().item(),
                       (npre.view(T, 4).double() - pre_r).abs().max().item())

        stock_err = None
        if stock_ok:
            try:
                _, sp, sc, sli, snp = stock_l0(x)
                stock_err = gate_err(sp, sc, snp)
                sul = ((sli.double() - norm_r).abs() / ulp_bf16(norm_r)).max().item()
                print(f"T={T} stock: gates max|err| {stock_err:.2e}, layer input max {sul:.2f} bf16 ulp")
            except Exception as e:  # noqa: BLE001
                print(f"T={T} stock path failed: {e!r}")
                stock_ok = False
        for mx in (False, True):
            tag = "mxfp8" if mx else "bf16"
            out = mega_l0(x, mx)
            r, post, comb, li, npre = out[:5]
            e = gate_err(post, comb, npre)
            check(e <= GATE_TOL, f"A T={T} {tag}: gates max|err| vs fp64 {e:.2e} <= {GATE_TOL:g}"
                  + (f" (stock {stock_err:.2e})" if stock_err is not None else ""))
            ul = ((li.double() - norm_r).abs() / ulp_bf16(norm_r)).max().item()
            # <= 0.5 ulp of the kernel's own value + fp32 error; measured in ulp(ref), so 1 ulp at a binade edge
            check(ul <= 1.01, f"A T={T} {tag}: layer input within {ul:.2f} bf16 ulp(ref) of fp64 RMSNorm (<= 1.01)")
            check(torch.equal(r, x.unsqueeze(1).expand(-1, HC, -1)), f"A T={T} {tag}: residual = 4 copies of x")
            if mx:
                q, sc8 = out[5], out[6]
                qr, er = mx_ref(li)
                check(torch.equal(sc8.view(torch.uint8).view(T, -1), er.view(T, -1)), f"A T={T}: MXFP8 scales exact")
                mis = (q.view(torch.uint8) != qr.view(torch.uint8)).float().mean().item()
                check(mis <= 1e-4, f"A T={T}: MXFP8 codes == RNE(norm/scale) on {1 - mis:.6f} of elements")
            for mode in ("cat",):
                r2 = mhc_l0_mega.expand(x, HC, mode)
                check(torch.equal(r2, r), f"A T={T}: expand mode {mode} bit-identical")
        # graph replay == eager (mxfp8 path, the one P / D take where the first GEMM reads MXFP8)
        eager = mega_l0(x, True)
        holder = {}
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=CAP):
            holder["o"] = mega_l0(x, True)
        g.replay()
        torch.cuda.synchronize()
        check(all(torch.equal(a, b) for a, b in zip(eager, holder["o"])), f"A T={T}: graph replay == eager")
        del g, holder
        # timing
        n = nsets(T * H * 2 * 6)
        xs = [rows[torch.randint(0, rows.shape[0], (T,), device=dev)].contiguous() for _ in range(n)]
        t_mega = time_graph([lambda xx=xx: mega_l0(xx, True) for xx in xs])
        t_mega_cat = time_graph([lambda xx=xx: mega_l0(xx, True, "cat") for xx in xs])
        t_stock = float("nan")
        if stock_ok:
            try:
                t_stock = time_graph([lambda xx=xx: stock_l0(xx) for xx in xs])
            except Exception as e:  # noqa: BLE001
                print(f"T={T} stock timing failed: {e!r}")
        res(f"l0 T={T} stock(expand+tilelang+rms_norm, no quant)={t_stock:.1f}us mega_mx(expand)={t_mega:.1f}us "
            f"mega_mx(cat)={t_mega_cat:.1f}us saved={t_stock - t_mega:.1f}us")
        torch.cuda.empty_cache()

# ================================================================ B. expand copy
if "B" in SECTIONS:
    print("\n== B. hc expand copy: expand().contiguous() vs torch.cat", flush=True)
    for T in sorted(set(L0_TS + [1056])):
        n = nsets(T * H * 10)
        xs = [torch.randn(T, H, device=dev).to(torch.bfloat16) for _ in range(n)]
        te = time_graph([lambda xx=xx: xx.unsqueeze(1).expand(-1, HC, -1).contiguous() for xx in xs])
        tc = time_graph([lambda xx=xx: torch.cat([xx] * HC, -1).view(T, HC, H) for xx in xs])
        gb = T * H * 10 / 1e9
        res(f"expand T={T} expand={te:.1f}us ({gb / te * 1e3:.2f} TB/s) cat={tc:.1f}us ({gb / tc * 1e3:.2f} TB/s)")
        torch.cuda.empty_cache()

# ================================================================ C. post seams
if "C" in SECTIONS:
    print("\n== C. post seams: stock Mega-MHC vs generic split_k vs FlyDSL", flush=True)
    fn, scale, base, nw = seam_params("layers.2.hc_ffn", "layers.2.ffn_norm.weight")
    fn_packed = rocm_aiter_ops.mega_mhc_pack_fn(fn)
    fly = None
    if FLY:
        try:
            from aiter.ops.flydsl.mega_mhc_kernels import flydsl_mega_mhc as fly
            from aiter.ops.flydsl.mega_mhc_kernels import get_mega_mhc_config
        except Exception as e:  # noqa: BLE001
            print(f"FlyDSL Mega-MHC unavailable: {e!r}")
            fly = None
    best = {}

    def make_set(T, seed):
        g = torch.Generator(device=dev).manual_seed(seed)
        r = torch.randn(T, HC, H, device=dev, generator=g).to(torch.bfloat16)
        y = (torch.randn(T, H, device=dev, generator=g) * 0.5).to(torch.bfloat16)
        post = torch.rand(T, HC, device=dev, generator=g) * 2
        c = torch.softmax(torch.randn(T, HC, HC, device=dev, generator=g), -1)
        for _ in range(5):
            c = c / c.sum(-2, keepdim=True)
            c = c / c.sum(-1, keepdim=True)
        pre = torch.sigmoid(torch.randn(T, HC, device=dev, generator=g)) + HC_EPS
        return dict(r=r, y=y, post=post.contiguous(), comb=c.contiguous(), pre=pre.contiguous(),
                    out=torch.empty_like(r))

    def run_stock(b, mx):
        f = (rocm_aiter_ops.mhc_mega_post_pre_delayed_rms_norm_mxfp8 if mx
             else rocm_aiter_ops.mhc_mega_post_pre_delayed_rms_norm)
        o = f(b["r"], fn_packed, scale, base, RMS_EPS, HC_EPS, HC_EPS, POST_MULT, SINK, b["pre"], b["y"],
              b["post"], b["comb"], nw, NORM_EPS, b["out"])
        return dict(res=b["out"], post=o[0], comb=o[1], li=o[2], npre=o[3], q=o[4] if mx else None,
                    e=o[5] if mx else None)

    def run_mega(b, mx, ws):
        o = mega_mhc(b["r"], fn_packed, scale, base, RMS_EPS, HC_EPS, HC_EPS, POST_MULT, SINK, b["pre"], b["y"],
                     b["post"], b["comb"], nw, NORM_EPS, residual_out=b["out"], workspace=ws, w_preshuffle_bf16=True,
                     out_dtype="mxfp8" if mx else "bf16", scale_row_major=True)
        li = o[3]
        return dict(res=o[0], post=o[1], comb=o[2], li=li[0] if mx else li, npre=o[4], q=li[1] if mx else None,
                    e=li[2] if mx else None)

    def run_fly(b, mx, cfg):
        o = fly(b["r"], fn, scale, base, RMS_EPS, HC_EPS, HC_EPS, POST_MULT, SINK, b["pre"], b["y"], b["post"],
                b["comb"], nw, NORM_EPS, residual_out=b["out"], out_dtype="mxfp8" if mx else "bf16", config=cfg)
        li = o[3]
        return dict(res=o[0], post=o[1], comb=o[2], li=li[0] if mx else li, npre=o[4], q=li[1] if mx else None,
                    e=li[2] if mx else None)

    def compare(a, b):
        d = {}
        d["res_mis"] = (a["res"] != b["res"]).float().mean().item()
        d["gate"] = max((a[k].reshape(-1) - b[k].reshape(-1)).abs().max().item() for k in ("post", "comb", "npre"))
        d["li_mis"] = (a["li"] != b["li"]).float().mean().item()
        d["li_ulp"] = ((a["li"].double() - b["li"].double()).abs() / ulp_bf16(b["li"].double())).max().item()
        if a["q"] is not None:
            d["q_mis"] = (a["q"].view(torch.uint8) != b["q"].view(torch.uint8)).float().mean().item()
            d["e_mis"] = (a["e"].reshape(-1) != b["e"].reshape(-1)).float().mean().item()
        return " ".join(f"{k}={v:.2e}" for k, v in d.items())

    for T in SWEEP_TS:
        per_set = T * H * (2 * HC + 2 + 2 * HC + 2 + 1.03)
        n = nsets(per_set)
        sets = [make_set(T, 100 + i) for i in range(n)]
        for dt in DTYPES:
            mx = dt == "mxfp8"
            ref = run_stock(sets[0], mx)
            ref = {k: (v.clone() if v is not None else None) for k, v in ref.items()}
            t_stock = time_graph([lambda b=b: run_stock(b, mx) for b in sets])
            cands = []
            for k in GEN_SPLITS:
                if H % (32 * k):
                    continue
                try:
                    ws = prepare_mega_mhc(dev, T, H, split_k=k)
                    o = run_mega(sets[0], mx, ws)
                    cmp = compare(o, ref)
                    t = time_graph([lambda b=b: run_mega(b, mx, ws) for b in sets])
                    cands.append((t, f"generic_k{k}", cmp))
                except Exception as e:  # noqa: BLE001
                    print(f"  T={T} {dt} generic k={k}: {e!r}")
            if fly is not None:
                auto = None
                try:
                    auto = get_mega_mhc_config(T, H, "gfx950", torch.cuda.get_device_properties(0).multi_processor_count,
                                               dt)
                except Exception as e:  # noqa: BLE001
                    print(f"  T={T} {dt} fly auto config: {e!r}")
                for i, cfg in enumerate([None] + FLY_CFGS):
                    name = "fly_auto" if cfg is None else f"fly_cfg{i - 1}"
                    try:
                        o = run_fly(sets[0], mx, cfg)
                        cmp = compare(o, ref)
                        t = time_graph([lambda b=b, cfg=cfg: run_fly(b, mx, cfg) for b in sets])
                        cands.append((t, name, cmp))
                    except Exception as e:  # noqa: BLE001
                        print(f"  T={T} {dt} {name}: {str(e)[:200]}")
                if auto is not None:
                    print(f"  T={T} {dt} fly_auto = {auto}")
            gb = per_set / 1e9 if mx else T * H * (2 * HC + 2 + 2 * HC + 2) / 1e9
            print(f"T={T} {dt}: stock {t_stock:.1f}us ({gb / t_stock * 1e3:.2f} TB/s, {n} buffer sets)")
            for t, name, cmp in sorted(cands):
                print(f"    {name:12s} {t:8.1f}us ({gb / t * 1e3:.2f} TB/s, x{t_stock / t:.3f})  vs stock: {cmp}")
            b = min(cands) if cands else (t_stock, "stock", "")
            best[(T, dt)] = (t_stock, b[0], b[1])
            res(f"seam T={T} {dt} stock={t_stock:.1f}us best={b[1]} {b[0]:.1f}us (x{t_stock / b[0]:.3f})")
        del sets
        torch.cuda.empty_cache()

    def step(T, n_bf16, n_mx):
        s = 0.0
        for dt, n_ in (("bf16", n_bf16), ("mxfp8", n_mx)):
            if (T, dt) in best:
                t0, t1, _ = best[(T, dt)]
                s += n_ * max(0.0, t0 - t1)
        return s / 1e3

    for T in SWEEP_TS:
        if T >= 16384:
            res(f"step P T={T}: 20 bf16 + 18 mxfp8 post seams, best-of saves {step(T, 20, 18):.2f} ms/step")
        elif T <= 2048:
            res(f"step D T={T}: 40 bf16 + 37 mxfp8 post seams, best-of saves {step(T, 40, 37):.2f} ms/step")

print()
for r in results:
    print("RESULT " + r)
if "A" in SECTIONS:
    print("RESULT PASS" if not fails else f"RESULT FAIL ({len(fails)}): " + "; ".join(fails[:6]), flush=True)
else:
    print("RESULT PASS (no gate: section A not run)" if not fails else "RESULT FAIL " + "; ".join(fails[:6]))
