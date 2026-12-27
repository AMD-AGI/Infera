#!/usr/bin/env python3
"""Unit test + bench of instr/mhc_upstream.py (upstream aiter Mega-MHC ca48ac13 as a JIT module) on one MI355X GPU in the
engine image (analysis/mhc-upstream-backport.zh-CN.md):
  GPU=<i> bash scripts/mhc_upstream_test.sh <name> [VAR=value ...]

  0. Build / load: aiter JIT build of instr/vendor/mega-mhc-upstream into module_vpd_mega_mhc_up_h5120 (or the matching
     prebuilt .so), pybind11 ABI vs module_aiter_core, offload archs.
  R. Routing: with VPD_MHC_UPSTREAM=1 the vLLM entry points (rocm_aiter_ops.mhc_mega_post_pre_delayed_rms_norm[_mxfp8],
     mega_mhc_prepare_stream) reach the upstream kernel; explicit workspace -> stock; per-process counters.
  C. Correctness, T in TS + EXTRA_TS (new upstream ranges: small_m 9..128, post192 129..256, mid768 513..768, ragged
     tail), modes post / no_post (carried pre) / no_post_identity, bf16 + mxfp8 out, real layer-2 hc_ffn weights:
     upstream and stock vs an fp64 reference (gates; layer input in bf16 ulps, computed from each kernel's own R'),
     upstream vs stock (bitwise R', ulps of the layer input, gate diffs), MXFP8 scales exact / codes RNE of the own norm,
     CUDA-graph replay of a mixed-T call sequence == eager.
  H. aiter#8694 hazard: each kernel N times next to a concurrent MFMA kernel on another stream (HOG=mfma: a persistent
     no-LDS MFMA loop built with hipcc, 1..2 WGs per CU so Mega-MHC WGs co-reside; HOG=gemm: hipBLASLt bf16 GEMMs,
     what the engine's aux stream runs) vs its own quiet output: launches with any bit difference / with a gross
     layer-input error (> 4 ulp). Stock failures are expected evidence; the upstream gate is 0.
  T. Timing (CUDA graphs over rotating buffer sets > MALL), stock vs upstream per seam: post bf16, post mxfp8, no-post
     mxfp8; step estimates P (T=32768: 20 bf16 + 18 mxfp8 post + 2 no-post mxfp8) and D (963 / 1152 rows: 40 + 37 + 2).
Gate (RESULT PASS / FAIL): 0, R, C (R' vs fp64 relative to stock) + the upstream half of H when run. On PASS (SAVE_PREBUILT=1) the .so + stamp are copied to
instr/vendor/mega-mhc-upstream/prebuilt/ with PASS.json (arms/k49 requires it).
Env: TS, EXTRA_TS, MODES, DTYPES, HAZ_TS, HAZ_REPS (40), HOG (mfma,gemm), HOG_WG_PER_CU (2), REPS (20), ROUNDS (5),
     MIN_BYTES (6e8), GATE_TOL (5e-5), SECTIONS (RCHT; or --sections RC), R_TOL (1.01), R_MIS_TOL (1e-6), H_PREV, REBUILD (0), SAVE_PREBUILT (1), MODEL_DIR.
"""
import json
import math
import os
import shutil
import socket
import sys
import time

os.environ.setdefault("VLLM_ROCM_USE_AITER", "1")
os.environ["VPD_MHC_UPSTREAM"] = "1"
W_DIR = "/shared_nfs/liyingli/vllm-pd-dpsk/w-up"
os.environ.setdefault("VPD_MHC_UPSTREAM_DIR", f"{W_DIR}/instr/vendor/mega-mhc-upstream")
os.environ.setdefault("VPD_MHC_UPSTREAM_PREFER", "jit")  # test the module built in this container
sys.path.insert(0, f"{W_DIR}/instr")
import mhc_upstream as mu  # noqa: E402  (installs the aiter.ops.mega_mhc import hook)

import torch  # noqa: E402

H, HC = 5120, 4
RMS_EPS, HC_EPS, POST_MULT, SINK, NORM_EPS = 1e-20, 1e-6, 2.0, 20, 1e-20


def ints(name, default):
    return [int(s) for s in os.environ.get(name, default).split(",") if s]


TS = ints("TS", "963,1152,2048,16384,32768")
EXTRA_TS = ints("EXTRA_TS", "9,100,128,200,256,640,4097,8320")
MODES = os.environ.get("MODES", "post,no_post,no_post_identity").split(",")
DTYPES = os.environ.get("DTYPES", "bf16,mxfp8").split(",")
HAZ_TS = ints("HAZ_TS", ",".join(map(str, TS)))
HAZ_REPS = int(os.environ.get("HAZ_REPS", "40"))
HOGS = [h for h in os.environ.get("HOG", "mfma,gemm").split(",") if h]
HOG_WG_PER_CU = int(os.environ.get("HOG_WG_PER_CU", "2"))
REPS = int(os.environ.get("REPS", "20"))
ROUNDS = int(os.environ.get("ROUNDS", "5"))
MIN_BYTES = float(os.environ.get("MIN_BYTES", "6e8"))
GATE_TOL = float(os.environ.get("GATE_TOL", "5e-5"))
SECTIONS = os.environ.get("SECTIONS", "RCHT")
if "--sections" in sys.argv[1:]:  # --sections RC: e.g. rerun build + R + C after H / T already passed
    SECTIONS = sys.argv[sys.argv.index("--sections") + 1]
SECTIONS = SECTIONS.upper()
R_TOL = float(os.environ.get("R_TOL", "1.01"))  # R' vs fp64 floor (ulp); the gate is max(stock error, R_TOL)
R_MIS_TOL = float(os.environ.get("R_MIS_TOL", "1e-6"))  # R' bitwise mismatch fraction vs stock (rounding noise)
REBUILD = os.environ.get("REBUILD", "0") == "1"
SAVE = os.environ.get("SAVE_PREBUILT", "1") == "1"
MODEL_DIR = os.environ.get("MODEL_DIR", "/shared_nfs/huggingface_models/deepseek-ai/DeepSeek-V4.1-Flash")
VDIR = os.environ["VPD_MHC_UPSTREAM_DIR"]
dev = torch.device("cuda")
fails, results = [], []


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        fails.append(msg)
    return cond


def res(line):
    results.append(line)
    print("RESULT " + line, flush=True)


# ================================================================ 0. build / load
print(f"== 0. build / load {mu.MD_NAME} from {VDIR} ({mu.UPSTREAM})", flush=True)
t0 = time.time()
try:
    so_built, sec = mu.build(force=REBUILD)
    print(f"JIT build: {so_built} ({'cached, stamp matches' if sec < 1 else f'{sec:.0f}s'})", flush=True)
except Exception as e:  # noqa: BLE001
    so_built = None
    print(f"JIT build failed: {e!r}", flush=True)
ok_load = mu._ensure()
check(ok_load, f"0: upstream module loaded ({mu._st['how'] or mu._st['why']})")
if not ok_load:
    print("RESULT FAIL (0): upstream Mega-MHC module not available: " + mu._st["why"], flush=True)
    sys.exit(1)
from aiter.jit import core  # noqa: E402

so = mu._st["so"]
with open(so + ".vpd.json") as f:
    stamp = json.load(f)
print(f"loaded {so} [{mu._st['how']}]; offload archs {sorted(core._so_offload_archs(so))}; pybind11 "
      f"{core._so_pybind11_abi_key(so)} vs core {core._so_pybind11_abi_key(core.get_module('module_aiter_core').__file__)}")
print("stamp " + json.dumps(stamp), flush=True)
check("gfx950" in core._so_offload_archs(so), "0: .so carries gfx950 code")
res(f"build {mu._st['how']} in {time.time() - t0:.0f}s, extra flags '{stamp.get('build_extra', '')}'")

import aiter.ops.mega_mhc as amm  # noqa: E402
from vllm._aiter_ops import rocm_aiter_ops  # noqa: E402

check(getattr(amm.mega_mhc, "_vpd_mhc_up", False), "0: aiter.ops.mega_mhc.mega_mhc is the mhc_upstream wrapper")
stock = mu.stock_mega_mhc()
CAP = torch.cuda.Stream()  # Mega-MHC scratch is per (device, stream): eager checks, warm-ups and captures all on CAP
torch.cuda.set_stream(CAP)
props = torch.cuda.get_device_properties(0)
print(f"device {torch.cuda.get_device_name()} CUs {props.multi_processor_count} torch {torch.__version__}", flush=True)


# ---------------------------------------------------------------- weights / inputs
def load_weights():
    names = ["layers.2.hc_ffn_fn", "layers.2.hc_ffn_scale", "layers.2.hc_ffn_base", "layers.2.ffn_norm.weight"]
    try:
        from safetensors import safe_open

        with open(os.path.join(MODEL_DIR, "model.safetensors.index.json")) as f:
            wmap = json.load(f)["weight_map"]
        w = {}
        for n in names:
            with safe_open(os.path.join(MODEL_DIR, wmap[n]), "pt", device="cpu") as f:
                w[n] = f.get_tensor(n)
        print(f"weights from {MODEL_DIR}: " + ", ".join(f"{k} {tuple(v.shape)}" for k, v in w.items()))
    except Exception as e:  # noqa: BLE001
        print(f"no checkpoint weights ({e!r}); random weights")
        g = torch.Generator().manual_seed(0)
        w = {names[0]: torch.randn(24, HC * H, generator=g) * 2e-3, names[1]: torch.tensor([0.5, 0.5, 0.5]),
             names[2]: torch.randn(24, generator=g) * 0.1, names[3]: torch.ones(H, dtype=torch.bfloat16)}
    return (w[names[0]].float().contiguous().to(dev), w[names[1]].float().contiguous().to(dev),
            w[names[2]].float().contiguous().to(dev), w[names[3]].to(torch.bfloat16).contiguous().to(dev))


FN, SCALE, BASE, NW = load_weights()
FN_PACKED = rocm_aiter_ops.mega_mhc_pack_fn(FN)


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
    return dict(T=T, r=r, y=y, post=post.contiguous(), comb=c.contiguous(), pre=pre.contiguous(),
                out=torch.empty_like(r))


def call(impl, b, mode, dt, out=None):
    """One seam through `impl` (stock / upstream / the patched entry); returns a flat dict of outputs."""
    post = mode == "post"
    pre = None if mode == "no_post_identity" else b["pre"]
    kw = dict(residual_out=(out if out is not None else b["out"]) if post else None, out_dtype=dt,
              scale_row_major=dt == "mxfp8")
    if impl is not mu.mega_mhc_up:
        kw["w_preshuffle_bf16"] = True
    o = impl(b["r"], FN_PACKED, SCALE, BASE, RMS_EPS, HC_EPS, HC_EPS, POST_MULT, SINK, pre,
             b["y"] if post else None, b["post"] if post else None, b["comb"] if post else None, NW, NORM_EPS, **kw)
    li = o[3]
    mx = dt == "mxfp8"
    return dict(res=o[0], post=o[1], comb=o[2], li=li[0] if mx else li, npre=o[4], q=li[1] if mx else None,
                e=li[2] if mx else None)


def ulp_bf16(ref):
    e = torch.floor(torch.log2(ref.abs().clamp_min(1e-30)))
    return torch.pow(2.0, e - 7)


def mx_ref(norm):
    x = norm.float().view(norm.shape[0], -1, 32)
    amax = x.abs().amax(-1).clamp_min(1e-10)
    bits = (amax * (1.0 / 448.0)).view(torch.int32)
    expo = ((bits + 0x7FFFFF) >> 23).clamp(1, 254)
    scale = (expo << 23).view(torch.float32)
    q = (x / scale.unsqueeze(-1)).to(torch.float8_e4m3fn).view(norm.shape)
    return q, expo.to(torch.uint8)


def ref_errors(b, mode, o, chunk=2048):
    """fp64 reference from the kernel's own bf16 R' (its residual_out): gates max|err|, layer input max ulp(ref),
    and R' vs fp64 post-mix in ulps (post mode). The kernel semantics round R' and x1 to bf16 (aiter reference)."""
    T = b["T"]
    fn, sd, bd, w = FN.double(), SCALE.double(), BASE.double(), NW.double()
    pre_in = None if mode == "no_post_identity" else b["pre"].double()
    g_err = l_ulp = r_ulp = 0.0
    for a in range(0, T, chunk):
        s = slice(a, min(T, a + chunk))
        r = o["res"][s].double()
        if mode == "post":
            rr = torch.einsum("tij,tih->tjh", b["comb"][s].double(), b["r"][s].double()) \
                + b["post"][s].double().unsqueeze(-1) * b["y"][s].double().unsqueeze(1)
            r_ulp = max(r_ulp, ((r - rr).abs() / ulp_bf16(rr)).max().item())
        x = r.flatten(1)
        mixes = (x @ fn.t()) * torch.rsqrt(x.square().mean(-1, keepdim=True) + RMS_EPS)
        pre_r = torch.sigmoid(mixes[:, :4] * sd[0] + bd[:4]) + HC_EPS
        post_r = torch.sigmoid(mixes[:, 4:8] * sd[1] + bd[4:8]) * POST_MULT
        cm = mixes[:, 8:].view(-1, 4, 4) * sd[2] + bd[8:].view(1, 4, 4)
        cm = torch.softmax(cm, -1) + HC_EPS
        cm = cm / (cm.sum(-2, keepdim=True) + HC_EPS)
        for _ in range(SINK - 1):
            cm = cm / (cm.sum(-1, keepdim=True) + HC_EPS)
            cm = cm / (cm.sum(-2, keepdim=True) + HC_EPS)
        g_err = max(g_err, (o["post"][s].reshape(-1, 4).double() - post_r).abs().max().item(),
                    (o["comb"][s].reshape(-1, 4, 4).double() - cm).abs().max().item(),
                    (o["npre"][s].reshape(-1, 4).double() - pre_r).abs().max().item())
        if pre_in is None:
            x1 = r[:, 0]
        else:
            x1 = (pre_in[s].unsqueeze(-1) * r).sum(1)
        x1 = x1.to(torch.bfloat16).double()
        nr = x1 * torch.rsqrt(x1.square().mean(-1, keepdim=True) + NORM_EPS) * w
        l_ulp = max(l_ulp, ((o["li"][s].double() - nr).abs() / ulp_bf16(nr)).max().item())
    return g_err, l_ulp, r_ulp


def diff_vs(a, b):
    d = dict(res_mis=(a["res"] != b["res"]).float().mean().item(),
             gate=max((a[k].reshape(-1) - b[k].reshape(-1)).abs().max().item() for k in ("post", "comb", "npre")),
             li_mis=(a["li"] != b["li"]).float().mean().item(),
             li_ulp=((a["li"].double() - b["li"].double()).abs() / ulp_bf16(b["li"].double())).max().item())
    if a["q"] is not None:
        d["q_mis"] = (a["q"].view(torch.uint8) != b["q"].view(torch.uint8)).float().mean().item()
        d["e_mis"] = (a["e"].reshape(-1) != b["e"].reshape(-1)).float().mean().item()
    return d


def clone(o):
    return {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in o.items()}


# ================================================================ R. routing
if "R" in SECTIONS:
    print("\n== R. routing through vLLM's entry points", flush=True)
    st = mu._st
    b = make_set(1152, 7)
    n0, s0 = st["up"], st["stock"]
    o = rocm_aiter_ops.mhc_mega_post_pre_delayed_rms_norm_mxfp8(
        b["r"], FN_PACKED, SCALE, BASE, RMS_EPS, HC_EPS, HC_EPS, POST_MULT, SINK, b["pre"], b["y"], b["post"],
        b["comb"], NW, NORM_EPS, b["out"])
    o2 = rocm_aiter_ops.mhc_mega_post_pre_delayed_rms_norm(
        b["r"], FN_PACKED, SCALE, BASE, RMS_EPS, HC_EPS, HC_EPS, POST_MULT, SINK, b["pre"], None, None, None, NW,
        NORM_EPS, None)
    rocm_aiter_ops.mega_mhc_prepare_stream(128, H, dev)
    torch.cuda.synchronize()
    check(st["up"] - n0 == 3 and st["stock"] == s0, f"R: 3 vLLM-path calls -> upstream ({st['up'] - n0}, stock "
          f"{st['stock'] - s0})")
    up = call(mu.mega_mhc_up, b, "post", "mxfp8", out=torch.empty_like(b["r"]))
    check(torch.equal(o[2], up["li"]) and torch.equal(o[4], up["q"]) and torch.equal(o[5].view(-1), up["e"].view(-1)),
          "R: vLLM mxfp8 seam output == direct upstream call")
    check(torch.equal(o2[2], call(mu.mega_mhc_up, b, "no_post", "bf16")["li"]), "R: vLLM bf16 no-post == direct")
    ws = amm.prepare_mega_mhc(dev, 1152, H)
    amm.mega_mhc(b["r"], FN_PACKED, SCALE, BASE, RMS_EPS, HC_EPS, HC_EPS, POST_MULT, SINK, b["pre"], b["y"],
                 b["post"], b["comb"], NW, NORM_EPS, residual_out=torch.empty_like(b["r"]), workspace=ws,
                 w_preshuffle_bf16=True)
    check(st["stock"] - s0 == 1 and st["stock_why"].get("workspace") == 1 and st["state"] == "ready",
          f"R: explicit workspace -> stock, upstream stays on ({st['stock_why']})")
    for T in (1, 4, 9, 100, 128, 200, 640, 963, 1152, 2048, 4097, 32768):
        v = mu.launch_variant(T, True, True)
        print(f"   T={T:6d}: upstream variant {v} (post+pre) / {mu.select_variant(T)[0]} (no-post); "
              f"stock {amm._select_stream_variant(T, H)[0]}")
    del b, o, o2, up
    torch.cuda.empty_cache()

# ================================================================ C. correctness
if "C" in SECTIONS:
    print("\n== C. correctness: upstream / stock vs fp64, upstream vs stock", flush=True)
    for T in TS + EXTRA_TS:
        b = make_set(T, 100 + T)
        for mode in MODES:
            for dt in DTYPES:
                if mode != "post" and dt == "bf16" and T not in TS:
                    continue  # no-post bf16 at the extra T only adds time
                tag = f"T={T} {mode} {dt} ({mu.launch_variant(T, mode == 'post', mode != 'no_post_identity')})"
                try:
                    s = call(stock, b, mode, dt, out=torch.empty_like(b["r"]))
                except Exception as e:  # noqa: BLE001
                    s = None
                    print(f"   {tag}: stock failed: {e!r}")
                u = call(mu.mega_mhc_up, b, mode, dt, out=torch.empty_like(b["r"]))
                torch.cuda.synchronize()
                ug, ul, ur = ref_errors(b, mode, u)
                line = f"C {tag}: upstream gates {ug:.2e} li {ul:.2f}ulp R' {ur:.2f}ulp"
                if s is not None:
                    sg, sl, sr = ref_errors(b, mode, s)
                    d = diff_vs(u, s)
                    line += (f" | stock gates {sg:.2e} li {sl:.2f}ulp R' {sr:.2f}ulp | up-vs-stock "
                             + " ".join(f"{k}={v:.1e}" for k, v in d.items()))
                print("   " + line, flush=True)
                check(ug <= GATE_TOL or (s is not None and ug <= 1.5 * sg + 1e-7),
                      f"C {tag}: gates vs fp64 {ug:.2e} <= {GATE_TOL:g}")
                check(ul <= max(1.01, (sl if s is not None else 0) + 1e-3),
                      f"C {tag}: layer input {ul:.2f} ulp(ref) <= max(1.01, stock)")
                if mode == "post":
                    # The ulp metric explodes where the fp32 post-mix cancels to ~0 (ulp(ref) tiny); mhcup1 showed
                    # stock with exactly the same R' error at every T. Gate relative to stock + bitwise vs stock.
                    if s is not None:
                        check(ur <= max(sr, R_TOL) + 1e-3 and d["res_mis"] <= R_MIS_TOL,
                              f"C {tag}: R' {ur:.2f} ulp(fp64) <= max(stock {sr:.2f}, {R_TOL:g}) and R' mismatch vs "
                              f"stock {d['res_mis']:.1e} <= {R_MIS_TOL:g}")
                    else:
                        check(ur <= R_TOL, f"C {tag}: R' within {ur:.2f} bf16 ulp of the fp64 post-mix (no stock)")
                else:
                    check(u["res"] is b["r"], f"C {tag}: no-post returns the input residual")
                if s is not None:
                    check(d["li_ulp"] <= 1.01 and d["gate"] <= 1e-5 and d["res_mis"] <= R_MIS_TOL,
                          f"C {tag}: upstream vs stock li {d['li_ulp']:.2f}ulp gates {d['gate']:.1e} "
                          f"R' mismatch {d['res_mis']:.1e}")
                if dt == "mxfp8":
                    qr, er = mx_ref(u["li"])
                    mis = (u["q"].view(torch.uint8) != qr.view(torch.uint8)).float().mean().item()
                    check(torch.equal(u["e"].reshape(T, -1), er.reshape(T, -1)) and mis <= 1e-4,
                          f"C {tag}: MXFP8 scales exact, codes == RNE(norm/scale) on {1 - mis:.6f}")
                del u, s
        del b
        torch.cuda.empty_cache()

    # graph replay of a mixed-T sequence (shared private scratch, distributed generation tags) == eager
    seq = [(963, "post", "mxfp8"), (200, "post", "bf16"), (100, "post", "mxfp8"), (640, "no_post", "mxfp8"),
           (1152, "post", "bf16"), (4097, "post", "mxfp8"), (1152, "no_post_identity", "mxfp8"), (32768, "post", "mxfp8")]
    sets = {T: make_set(T, 900 + T) for T in {t for t, _, _ in seq}}
    outs = {i: torch.empty_like(sets[T]["r"]) for i, (T, _, _) in enumerate(seq)}
    eager = [clone(call(mu.mega_mhc_up, sets[T], m, dt, out=outs[i])) for i, (T, m, dt) in enumerate(seq)]
    torch.cuda.synchronize()
    holder = {}
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=CAP):
        holder["o"] = [call(mu.mega_mhc_up, sets[T], m, dt, out=outs[i]) for i, (T, m, dt) in enumerate(seq)]
    same = True
    for _ in range(5):
        g.replay()
        torch.cuda.synchronize()
        for e, o in zip(eager, holder["o"]):
            for k in e:
                if isinstance(e[k], torch.Tensor) and not torch.equal(e[k], o[k]):
                    same = False
    check(same, f"C: CUDA-graph replay (x5) of a {len(seq)}-call mixed-T sequence == eager")
    del g, holder, eager, sets, outs
    torch.cuda.empty_cache()

# ================================================================ H. hazard
HOG_SRC = r"""
#include <hip/hip_runtime.h>
typedef _Float16 h4 __attribute__((ext_vector_type(4)));
#if VPD_HOG_16
typedef float acc_t __attribute__((ext_vector_type(4)));
#define MFMA(a, b, c) __builtin_amdgcn_mfma_f32_16x16x16f16(a, b, c, 0, 0, 0)
#else
typedef float acc_t __attribute__((ext_vector_type(16)));
#define MFMA(a, b, c) __builtin_amdgcn_mfma_f32_32x32x8f16(a, b, c, 0, 0, 0)
#endif
// Persistent MFMA load without LDS: runs until *stop != 0 (or max_outer rounds of 256 MFMAs per wave).
extern "C" __global__ void __launch_bounds__(256) vpd_mfma_hog(int* stop, float* sink, int max_outer)
{
    h4 a, b;
    for(int i = 0; i < 4; ++i)
    {
        a[i] = (_Float16)(1e-3f * (threadIdx.x + i));
        b[i] = (_Float16)(1e-3f * (blockIdx.x + i));
    }
    acc_t c0 = {}, c1 = {}, c2 = {}, c3 = {};
    for(int it = 0; it < max_outer; ++it)
    {
        for(int k = 0; k < 64; ++k)
        {
            c0 = MFMA(a, b, c0);
            c1 = MFMA(a, b, c1);
            c2 = MFMA(a, b, c2);
            c3 = MFMA(a, b, c3);
        }
        if(__hip_atomic_load(stop, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT))
            break;
    }
    const float s = c0[0] + c1[1] + c2[2] + c3[3];
    if(s == 1234.5f)
        sink[threadIdx.x] = s;
}
"""


def _hip_lib(ctypes):
    for name in ("libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6", "/opt/rocm/lib/libamdhip64.so"):
        try:
            return ctypes.CDLL(name)
        except OSError:
            pass
    raise OSError("libamdhip64.so not found")


def gpu_sleep(cycles):
    """Spin kernel on the current stream (lets a hog occupy the SIMDs before the seam); no-op if unavailable."""
    if getattr(gpu_sleep, "off", False):
        return
    try:
        torch.cuda._sleep(cycles)
    except Exception as e:  # noqa: BLE001
        gpu_sleep.off = True
        print(f"   torch.cuda._sleep unavailable ({e!r}); no head start for the hog")


class MfmaHog:
    def __init__(self):
        import ctypes
        import subprocess
        import tempfile

        d = tempfile.mkdtemp(prefix="vpd_hog_")
        src, co = os.path.join(d, "hog.hip"), os.path.join(d, "hog.co")
        with open(src, "w") as f:
            f.write(HOG_SRC)
        hipcc = shutil.which("hipcc") or "/opt/rocm/bin/hipcc"
        err = ""
        for variant in ("0", "1"):
            p = subprocess.run([hipcc, "--offload-arch=gfx950", "-O3", "--genco", f"-DVPD_HOG_16={variant}", "-o", co,
                                src], capture_output=True, text=True)
            if p.returncode == 0:
                self.shape = "16x16x16" if variant == "1" else "32x32x8"
                break
            err = p.stderr[-2000:]
        else:
            raise RuntimeError("hipcc failed: " + err)
        self.ct = ctypes
        self.lib = _hip_lib(ctypes)
        self.lib.hipModuleLoad.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
        self.lib.hipModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        self.lib.hipModuleLaunchKernel.argtypes = [ctypes.c_void_p] + [ctypes.c_uint] * 7 + [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        torch.cuda.synchronize()
        m, fnc = ctypes.c_void_p(), ctypes.c_void_p()
        rc = self.lib.hipModuleLoad(ctypes.byref(m), co.encode())
        rc = rc or self.lib.hipModuleGetFunction(ctypes.byref(fnc), m, b"vpd_mfma_hog")
        if rc:
            raise RuntimeError(f"hipModuleLoad/GetFunction rc {rc}")
        self.fn = fnc
        self.stop = torch.zeros(1, dtype=torch.int32, device=dev)
        self.sink = torch.zeros(256, dtype=torch.float32, device=dev)
        self.grid = props.multi_processor_count * HOG_WG_PER_CU

    def start(self, stream):
        ct = self.ct
        with torch.cuda.stream(stream):
            self.stop.zero_()
        a0, a1, a2 = ct.c_void_p(self.stop.data_ptr()), ct.c_void_p(self.sink.data_ptr()), ct.c_int(200000)
        params = (ct.c_void_p * 3)(ct.cast(ct.byref(a0), ct.c_void_p), ct.cast(ct.byref(a1), ct.c_void_p),
                                   ct.cast(ct.byref(a2), ct.c_void_p))
        rc = self.lib.hipModuleLaunchKernel(self.fn, self.grid, 1, 1, 256, 1, 1, 0, ct.c_void_p(stream.cuda_stream),
                                            params, None)
        if rc:
            raise RuntimeError(f"hipModuleLaunchKernel rc {rc}")

    def stop_on(self, stream):
        with torch.cuda.stream(stream):
            self.stop.fill_(1)


class GemmHog:
    shape = "hipBLASLt bf16 GEMM 4096^3"

    def __init__(self):
        self.a = torch.randn(4096, 4096, device=dev).to(torch.bfloat16)
        self.b = torch.randn(4096, 4096, device=dev).to(torch.bfloat16)
        self.c = torch.empty(4096, 4096, device=dev, dtype=torch.bfloat16)
        torch.matmul(self.a, self.b, out=self.c)
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(10):
            torch.matmul(self.a, self.b, out=self.c)
        e1.record()
        torch.cuda.synchronize()
        self.us = e0.elapsed_time(e1) * 100
        self.n = 4

    def start(self, stream):
        with torch.cuda.stream(stream):
            for _ in range(self.n):
                torch.matmul(self.a, self.b, out=self.c)

    def stop_on(self, stream):
        pass


def seam_us(fn_call):
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    fn_call()
    e0.record()
    for _ in range(3):
        fn_call()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1e3 / 3


if "H" in SECTIONS:
    print("\n== H. aiter#8694 hazard: Mega-MHC next to a concurrent MFMA kernel on another stream", flush=True)
    S2 = torch.cuda.Stream()
    hogs = {}
    for name in HOGS:
        try:
            hogs[name] = MfmaHog() if name == "mfma" else GemmHog()
            print(f"   hog {name}: {hogs[name].shape}" + (f", {hogs[name].us:.0f} us/GEMM" if name == "gemm" else
                                                         f", {hogs[name].grid} WGs x 256 threads, no LDS"))
        except Exception as e:  # noqa: BLE001
            print(f"   hog {name} unavailable: {e!r}")
    check(bool(hogs), "H: at least one concurrent MFMA load available")
    haz = {}
    for T in HAZ_TS:
        b = make_set(T, 300 + T)
        for mode, dt in (("post", "bf16"), ("post", "mxfp8"), ("no_post", "mxfp8")):
            for iname, impl in (("stock", stock), ("upstream", mu.mega_mhc_up)):
                out = torch.empty_like(b["r"])
                base = clone(call(impl, b, mode, dt, out=out))
                quiet_bad = 0
                for _ in range(3):
                    o = call(impl, b, mode, dt, out=out)
                    quiet_bad += int(not (torch.equal(o["li"], base["li"]) and torch.equal(o["res"], base["res"])))
                us = seam_us(lambda: call(impl, b, mode, dt, out=out))
                ref_ulp = ulp_bf16(base["li"].float())
                for hname, hog in hogs.items():
                    if hname == "gemm":
                        hog.n = max(2, min(64, math.ceil(3 * us / max(hog.us, 1.0))))
                    bad = torch.zeros(2, dtype=torch.int64, device=dev)
                    for _ in range(HAZ_REPS):
                        hog.start(S2)
                        gpu_sleep(20000)  # a few us: let the hog occupy the SIMDs first
                        o = call(impl, b, mode, dt, out=out)
                        bit = (o["li"] != base["li"]).any() | (o["res"] != base["res"]).any()
                        if o["q"] is not None:
                            bit = bit | (o["q"].view(torch.uint8) != base["q"].view(torch.uint8)).any()
                        gross = ((o["li"].float() - base["li"].float()).abs() > 4 * ref_ulp + 1e-6).any()
                        bad += torch.stack([bit, gross]).to(torch.int64)
                        hog.stop_on(CAP)
                        torch.cuda.synchronize()
                    nb, ng = bad.tolist()
                    haz[(T, mode, dt, iname, hname)] = (nb, ng)
                    print(f"   T={T} {mode} {dt} {iname:8s} hog={hname}: {nb}/{HAZ_REPS} launches differ bitwise, "
                          f"{ng} with a gross layer-input error (quiet repeats differing: {quiet_bad}/3; "
                          f"{us:.0f} us/call)", flush=True)
                    if iname == "upstream":
                        check(ng == 0 and (nb == 0 or quiet_bad > 0),
                              f"H T={T} {mode} {dt} hog={hname}: upstream clean under concurrent MFMA ({nb} bit, {ng} "
                              f"gross / {HAZ_REPS})")
                del base, out
        del b
        torch.cuda.empty_cache()
    for hname in hogs:
        s_bad = sum(v[1] for k, v in haz.items() if k[3] == "stock" and k[4] == hname)
        u_bad = sum(v[1] for k, v in haz.items() if k[3] == "upstream" and k[4] == hname)
        n = sum(1 for k in haz if k[3] == "stock" and k[4] == hname) * HAZ_REPS
        res(f"hazard hog={hname}: gross layer-input errors stock {s_bad}/{n} launches, upstream {u_bad}/{n}")


# ================================================================ T. timing
def time_graph(calls):
    for c in calls:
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


if "T" in SECTIONS:
    print("\n== T. timing (CUDA graph, rotating buffer sets): stock vs upstream per seam", flush=True)
    tm = {}
    for T in TS:
        per_set = T * H * (2 * HC + 2 + 2 * HC + 2 + 1.03)
        n = max(1, min(8, int(-(-MIN_BYTES // per_set))))
        sets = [make_set(T, 500 + i) for i in range(n)]
        for mode, dt in (("post", "bf16"), ("post", "mxfp8"), ("no_post", "mxfp8")):
            ts_ = time_graph([lambda b=b: call(stock, b, mode, dt) for b in sets])
            tu = time_graph([lambda b=b: call(mu.mega_mhc_up, b, mode, dt) for b in sets])
            tm[(T, mode, dt)] = (ts_, tu)
            v_s = amm._select_stream_variant(T, H)[0]
            v_u = mu.launch_variant(T, mode == "post", True)
            res(f"seam T={T} {mode} {dt}: stock({v_s}) {ts_:.1f}us upstream({v_u}) {tu:.1f}us "
                f"({(tu - ts_) / ts_ * 100:+.1f}%)")
        del sets
        torch.cuda.empty_cache()

    def step(T, nb, nm, nn):
        tot = 0.0
        for k, cnt in (((T, "post", "bf16"), nb), ((T, "post", "mxfp8"), nm), ((T, "no_post", "mxfp8"), nn)):
            if k in tm:
                tot += cnt * (tm[k][0] - tm[k][1])
        return tot / 1e3

    for T in TS:
        if T >= 16384:
            res(f"step P T={T}: 20 bf16 + 18 mxfp8 post + 2 no-post mxfp8 seams: upstream saves {step(T, 20, 18, 2):.2f} "
                f"ms/step" + (" (P full 32k step)" if T == 32768 else " (reference)"))
        elif T <= 2048:
            res(f"step D T={T}: 40 bf16 + 37 mxfp8 post + 2 no-post mxfp8 seams: upstream saves "
                f"{step(T, 40, 37, 2):.3f} ms/step")

# ================================================================ verdict / prebuilt
print()
for r in results:
    print("RESULT " + r)
# PASS.json needs build + R + C clean; H (hazard) / T (timing) may come from an earlier run of the same image
# (H_PREV=<log name>, recorded in PASS.json), e.g. mhcup1: hazard clean for stock and upstream, P 32k -2.22 ms/step.
gate_ran = all(s in SECTIONS for s in "RC")
if not fails and gate_ran and SAVE:
    try:
        pdir = os.path.join(VDIR, "prebuilt")
        os.makedirs(pdir, exist_ok=True)
        dst = os.path.join(pdir, f"{mu.MD_NAME}.so")
        if os.path.realpath(so) != os.path.realpath(dst):
            shutil.copyfile(so, dst + ".tmp")
            shutil.copyfile(so + ".vpd.json", dst + ".vpd.json.tmp")
            os.replace(dst + ".tmp", dst)
            os.replace(dst + ".vpd.json.tmp", dst + ".vpd.json")
        with open(os.path.join(pdir, "PASS.json.tmp"), "w") as f:
            json.dump(dict(stamp=stamp, host=socket.gethostname(), gpu=os.environ.get("HIP_VISIBLE_DEVICES"),
                           date=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), sections=SECTIONS,
                           h_from=("this run" if "H" in SECTIONS else os.environ.get("H_PREV", "not run")),
                           results=results), f, indent=1)
        os.replace(os.path.join(pdir, "PASS.json.tmp"), os.path.join(pdir, "PASS.json"))
        print(f"prebuilt: {dst} (+ .vpd.json, PASS.json)")
    except Exception as e:  # noqa: BLE001
        print(f"could not save the prebuilt module: {e!r}")
if not gate_ran:
    print("RESULT PASS (partial: sections R and C not both run; no prebuilt saved)" if not fails
          else f"RESULT FAIL ({len(fails)}): " + "; ".join(fails[:6]), flush=True)
else:
    print("RESULT PASS" if not fails else f"RESULT FAIL ({len(fails)}): " + "; ".join(fails[:6]), flush=True)
