#!/usr/bin/env python3
"""Decode MoE expert-GEMM variant search: aiter FlyDSL a8w4 GEMM1 / GEMM2 variants at DeepSeek-V4.1-Flash DECODE shapes
on one MI355X (single GPU, random weights, no model load, no RCCL).

Shape per rank (decode MoE = TP2 over the 2 DP ranks, every rank holds all experts with half the intermediate):
hidden 5120, inter 1152 (moe_intermediate_size 2304 / 2), 384 experts, top-6 (config.json num_experts_per_tok),
swiglu_limit 10. a8w4: MXFP8 activations (fp8 e4m3fn + per-1x32 e8m0, exactly what d_fp8_dispatch hands the experts,
aiter takes its "MXFP8 dispatch passthrough" branch) x MXFP4 weights shuffled INTERLEAVED (gate/up) like vLLM's oracle.
Called exactly like the engine: vLLM rocm_aiter_fused_experts -> rocm_aiter_ops.fused_moe -> aiter.fused_moe
(gate_mode interleave, quant per_1x32, AITER_BF16_FP8_MOE_BOUND=0), so the default rows/kernels are the production ones:
aiter picks the row by get_padded_M(M) (next power of 2): M 1025..2048 -> 2048 row, 2049..4096 -> 4096 row
(production at ~2,070 gathered tokens: flydsl_moe1_afp8_wfp4_bf16_t64x128x256_w4_gui_fp8 = GPU
mfma_moe1_silu_mul_afp8_wfp4_fp8_t64x128x256..., and flydsl_moe2_layout_afp8_wfp4_bf16_t64x256x128_atomic_nt_sbm64 =
GPU gemm2_a4w4_port_hmax8192_imax1152_bm64_bn256_bk128...).

How variants are forced (no aiter source on the shared disk, everything is introspected at run time):
  * aiter.fused_moe.get_2stage_cfgs (lru-cached; turns the shape key into an MOEMetadata whose .stage1/.stage2 are
    functools.partials with the kernel names) is replaced by a per-variant memo: on a variant's first call the lru cache
    is cleared and the original runs with aiter.fused_moe._make_mxfp4_metadata wrapped so that kernelName1 /
    kernelName2 / block_m of the tuned row are replaced (same hook as instr/p_gemm2_variant.py). If _make_mxfp4_metadata
    is not on this path the stage partials' 'kernelName' keyword is swapped instead (block_m then cannot change).
  * md.stage1 / md.stage2 are wrapped by recorders: the first call of each variant stores its exact inputs (tensors
    copied, weights shared), so each stage can be re-run ALONE with its own (variant-specific) inputs.
Per M and variant: e2e output vs the default row (max|diff|/max|ref|, l2 rel, NaN), GPU kernel names + per-kernel
device time from torch.profiler, then round-robin timing over all variants (CUDA events, median of --reps) of
stage1 alone, stage2 alone (each after an L2/MALL flush + GPU sleep so host launch latency is hidden) and the whole
fused_moe call (eager; includes sort / launch gaps, cross-check only -- the engine replays a graph).
Reported: us/call, effective weight bandwidth (bytes of the ACTIVE experts' MXFP4 weights + e8m0 scales / time;
GEMM1 2.41 GB, GEMM2 1.20 GB at 384 active experts), speedup vs default, and a SUMMARY line per M.

Variant kinds: g1 = GEMM1 name only (block_m and GEMM2 of the default row kept), g2 = GEMM2 name only, row = whole
(block_m, kernelName1, kernelName2) from aiter's tuned CSVs (every token bucket of this shape) or --variants.
GEMM1 names: flydsl_moe1_afp8_wfp4_bf16_t{BM}x{BN}x{BK}[_w{2,3,4}][_bnt0]_gui[_kw2][_fp8] (BM = default block_m);
GEMM2 names: flydsl_moe2_layout_afp8_wfp4_bf16_t{BM}x{BN}x128_{atomic|reduce|scatter}[_persist][_nt]_sbm{block_m}
[_sp{GroupNum*100+M01}] and the non-layout flydsl_moe2_afp8_wfp4_bf16_t{BM}x{BN}x128_atomic[_persist|_bnt2];
plus every afp8_wfp4 name found in aiter's CSVs / python sources. Names aiter cannot build are reported FAILED;
names that silently map to the default GPU kernel are flagged SAMEK.

Usage (inside the engine image, one GPU): python3 -u d_moe_variant_bench.py [--tokens 1024,1536,2048,2560,3072]
  [--skew 0.6] [--kinds g1,g2,row] [--variants g1:<sfx>,g2:<sfx>,row:<bm>|<kn1>|<kn2>] [--skip id,..] [--reps 20]
  [--introspect]   (wrapper: scripts/d_moe_variant_bench.sh)
"""
import argparse
import csv
import functools
import glob
import inspect
import os
import re
import statistics
import sys
import time

H, E, TOPK, INTER = 5120, 384, 6, 1152
G1P = "flydsl_moe1_afp8_wfp4_bf16_"
G2L = "flydsl_moe2_layout_afp8_wfp4_bf16_"
G2N = "flydsl_moe2_afp8_wfp4_bf16_"
G1_BYTES_PER_EXPERT = 2 * INTER * (H // 2 + H // 32)   # w13 fp4 + e8m0 scales
G2_BYTES_PER_EXPERT = H * (INTER // 2 + INTER // 32)   # w2 fp4 + e8m0 scales

ap = argparse.ArgumentParser()
ap.add_argument("--tokens", default="1024,1536,2048,2560,3072", help="gathered rows per MoE call (both DP ranks)")
ap.add_argument("--skew", type=float, default=0.6, help="sigma of a per-expert logit bias (0 = uniform routing)")
ap.add_argument("--kinds", default="g1,g2,row")
ap.add_argument("--variants", default="", help="explicit list instead of the generated grid: g1:<kn1>, g2:<kn2>, "
                "row:<block_m>|<kn1>|<kn2> (names with or without the flydsl_... prefix), comma separated")
ap.add_argument("--skip", default=os.environ.get("DMV_SKIP", ""), help="variant ids to skip (e.g. GPU faults)")
ap.add_argument("--reps", type=int, default=20)
ap.add_argument("--warm", type=int, default=3)
ap.add_argument("--prof-iters", type=int, default=5)
ap.add_argument("--flush-mb", type=int, default=512, help="buffer zeroed before each timed call (0 = off)")
ap.add_argument("--sleep-ms", type=float, default=0.3, help="GPU sleep before each timed call (hides launch latency)")
ap.add_argument("--tol", type=float, default=3e-2, help="max|diff|/max|ref| above this = BAD (not eligible as best)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--no-e2e", action="store_true", help="skip the eager whole-fused_moe timing")
ap.add_argument("--introspect", action="store_true", help="print aiter signatures / CSV rows / name literals and exit")
args = ap.parse_args()

os.environ.setdefault("VLLM_ROCM_USE_AITER", "1")
os.environ.setdefault("VLLM_ROCM_USE_AITER_MOE", "1")
os.environ["AITER_BF16_FP8_MOE_BOUND"] = "0"          # vLLM sets this at weight load: fp8 activations at every M
os.environ.pop("VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4", None)  # a8w4 (decode) path, not the prefill a4w4 one
for k in ("VPD_D_FP8_DISPATCH", "VPD_P_GEMM2_VARIANT", "VPD_D_MOE_VARIANT"):
    os.environ.pop(k, None)
sys.path.insert(0, "/shared_nfs/liyingli/vllm-pd-dpsk/w/instr")

import torch  # noqa: E402

import aiter  # noqa: E402
import aiter.fused_moe as fm  # noqa: E402

AROOT = os.path.dirname(aiter.__file__)
SKIP = {s for s in args.skip.split(",") if s}


def P(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------------------------------------ introspection
def _sig(f):
    try:
        return str(inspect.signature(f))
    except Exception as e:  # noqa: BLE001
        return f"<no signature: {e!r}>"


def csv_rows():
    """Tuned rows for this decode shape (a8w4: q_dtype_a fp8) from every aiter CSV (+ the merged /tmp copy)."""
    paths = sorted(set(glob.glob(os.path.join(AROOT, "**", "*fmoe*.csv"), recursive=True)
                       + glob.glob("/tmp/aiter_configs/*fmoe*.csv")))
    rows, names = [], {"g1": set(), "g2": set()}
    for p in paths:
        try:
            with open(p, errors="replace") as f:
                for r in csv.DictReader(f):
                    k1, k2 = r.get("kernelName1", "") or "", r.get("kernelName2", "") or ""
                    if "afp8_wfp4" in k1:
                        names["g1"].add(k1.strip())
                    if "afp8_wfp4" in k2:
                        names["g2"].add(k2.strip())
                    if (r.get("model_dim"), r.get("inter_dim"), r.get("expert"), r.get("topk")) == \
                            (str(H), str(INTER), str(E), str(TOPK)) and "float8" in (r.get("q_dtype_a") or ""):
                        rows.append((os.path.relpath(p, AROOT) if p.startswith(AROOT) else p, r))
        except Exception as e:  # noqa: BLE001
            P(f"  csv {p}: {e!r}")
    return paths, rows, names


def source_literals():
    """Complete afp8_wfp4 FlyDSL kernel-name literals in aiter's python sources (tuner candidate lists etc.)."""
    pat = re.compile(r"flydsl_moe[12]_(?:layout_)?afp8_wfp4_bf16_t\d+x\d+x\d+[A-Za-z0-9_]*")
    out, parsers = set(), []
    for p in glob.glob(os.path.join(AROOT, "**", "*.py"), recursive=True):
        try:
            src = open(p, errors="replace").read()
        except OSError:
            continue
        for m in pat.finditer(src):
            out.add(m.group(0).rstrip("_"))
        if ("moe1_" in src or "moe2_layout" in src) and "afp8" in src:
            for i, ln in enumerate(src.splitlines()):
                if re.search(r"re\.(compile|match|search|fullmatch)\(|_parse|parse_", ln):
                    parsers.append(f"{os.path.relpath(p, AROOT)}:{i + 1}: {ln.strip()[:160]}")
    return out, parsers


def introspect(full):
    P(f"aiter {getattr(aiter, '__version__', '?')} at {AROOT}; torch {torch.__version__}; "
      f"device {torch.cuda.get_device_name(0)}")
    for nm in ("fused_moe", "fused_moe_2stages", "get_2stage_cfgs", "_make_mxfp4_metadata", "get_padded_M"):
        f = getattr(fm, nm, None)
        P(f"  aiter.fused_moe.{nm}: {'MISSING' if f is None else _sig(getattr(f, '__wrapped__', f))}"
          f"{'' if f is None or not hasattr(f, 'cache_clear') else '  [lru_cache]'}")
    paths, rows, names = csv_rows()
    P(f"  {len(paths)} fmoe csv files; rows for ({H},{INTER},{E},{TOPK}, fp8 act):")
    for p, r in sorted(rows, key=lambda pr: int(pr[1].get("token", 0) or 0)):
        P(f"    {p}: token {r.get('token')} block_m {r.get('block_m')} {r.get('kernelName1')} {r.get('kernelName2')}"
          f" us {r.get('us', r.get('us1', ''))}")
    P(f"  afp8_wfp4 names in all CSVs: {len(names['g1'])} gemm1, {len(names['g2'])} gemm2")
    if full:
        for k in ("g1", "g2"):
            for n in sorted(names[k]):
                P(f"    {k} {n}")
        lits, parsers = source_literals()
        P(f"  afp8_wfp4 name literals in aiter sources: {len(lits)}")
        for n in sorted(lits):
            P(f"    {n}")
        P("  name-parsing lines in modules mentioning moe1_/moe2_layout + afp8:")
        for ln in parsers[:120]:
            P(f"    {ln}")
        for nm in ("_make_mxfp4_metadata", "get_2stage_cfgs"):
            f = getattr(fm, nm, None)
            if f is not None:
                try:
                    P(f"  ---- source of aiter.fused_moe.{nm} ----")
                    P(inspect.getsource(getattr(f, "__wrapped__", f))[:6000])
                except Exception as e:  # noqa: BLE001
                    P(f"  (no source: {e!r})")


if args.introspect:
    introspect(True)
    sys.exit(0)

# ------------------------------------------------------------------------------------------------ hooks
ORIG_G2S = getattr(fm, "get_2stage_cfgs", None)
ORIG_MAKE = getattr(fm, "_make_mxfp4_metadata", None)
if ORIG_G2S is None:
    introspect(True)
    sys.exit("aiter.fused_moe.get_2stage_cfgs missing: cannot force variants in this aiter build (see above)")
MAKE_SIG = inspect.signature(ORIG_MAKE) if ORIG_MAKE is not None else None
MAKE_VARKW = next((p.name for p in MAKE_SIG.parameters.values() if p.kind == p.VAR_KEYWORD), None) if MAKE_SIG else None
ST = {"v": None, "cap": False, "make_hits": []}   # active variant, capture flag, _make calls of the last population
MDS = {}          # (variant id, cfg key) -> wrapped MOEMetadata
INFO = {}         # variant id -> dict(kn1, kn2, block_m, how)
CAP = {}          # (variant id, 'stage1'|'stage2') -> (fn, args, kwargs, zero_list)
WPTRS = set()     # storage pointers of the expert weights (never copied)
G2S_ARGS = {}     # variant id -> repr of the get_2stage_cfgs key (shows the shape key for a D-only override)


def _make(*a, **kw):
    b = MAKE_SIG.bind(*a, **kw)
    arg = b.arguments
    keys = list(arg)
    k1, k2 = keys[0], keys[1]
    v = ST["v"]
    vk = arg.get(MAKE_VARKW) if MAKE_VARKW else None

    def _bm():
        return arg["block_m"] if "block_m" in arg else (vk or {}).get("block_m")

    before = (arg[k1], arg[k2], _bm())
    if v is not None and v["kind"] != "base":
        if v.get("kn1"):
            arg[k1] = v["kn1"]
        if v.get("kn2"):
            arg[k2] = v["kn2"]
        if v.get("block_m"):
            if "block_m" in MAKE_SIG.parameters:
                arg["block_m"] = v["block_m"]
            elif isinstance(vk, dict):
                vk["block_m"] = v["block_m"]
            else:
                raise RuntimeError(f"_make_mxfp4_metadata{MAKE_SIG} has no block_m to override")
    after = (arg[k1], arg[k2], _bm())
    ST["make_hits"].append((before, after))
    return ORIG_MAKE(*b.args, **b.kwargs)


if ORIG_MAKE is not None:
    fm._make_mxfp4_metadata = _make


def _copy(o, zl):
    if isinstance(o, torch.Tensor):
        try:
            if o.untyped_storage().data_ptr() in WPTRS or o.numel() * o.element_size() > (1 << 30):
                return o
        except Exception:  # noqa: BLE001
            return o
        try:
            c = torch.empty_strided(o.size(), o.stride(), dtype=o.dtype, device=o.device)
            if o.element_size() == 1 and o.dtype != torch.uint8:
                c.view(torch.uint8).copy_(o.view(torch.uint8))
            else:
                c.copy_(o)
        except Exception:  # noqa: BLE001  (overlapping / exotic layouts)
            c = o.clone()
        for at in ("is_shuffled",):
            if hasattr(o, at):
                try:
                    setattr(c, at, getattr(o, at))
                except Exception:  # noqa: BLE001
                    pass
        if c.dtype in (torch.bfloat16, torch.float16, torch.float32) and c.numel() and not bool(torch.any(c)):
            zl.append(c)  # zero at capture (atomic-accumulated outputs): re-zeroed before every isolated call
        return c
    if isinstance(o, tuple) and hasattr(o, "_fields"):
        return type(o)(*[_copy(x, zl) for x in o])
    if isinstance(o, (list, tuple)):
        return type(o)(_copy(x, zl) for x in o)
    if isinstance(o, dict):
        return {k: _copy(x, zl) for k, x in o.items()}
    return o


def _recorder(fn, vid, nm):
    def rec(*a, **k):
        if ST["cap"] and (vid, nm) not in CAP:
            zl = []
            CAP[(vid, nm)] = (fn, _copy(a, zl), _copy(k, zl), zl)
        return fn(*a, **k)
    rec.__wrapped__ = fn
    for at in ("func", "args", "keywords"):  # look like the partial for code that inspects it
        if hasattr(fn, at):
            setattr(rec, at, getattr(fn, at))
    return rec


def _kname(st):
    kw = getattr(st, "keywords", None) or {}
    return kw.get("kernelName", kw.get("kernelName1", kw.get("kernelName2")))


def _swap_kname(st, new):
    kw = dict(getattr(st, "keywords", None) or {})
    for key in ("kernelName", "kernelName1", "kernelName2"):
        if key in kw:
            kw[key] = new
            return functools.partial(st.func, *st.args, **kw)
    raise RuntimeError(f"stage partial has no kernelName keyword: {st!r}")


def _replace(md, repl):
    if hasattr(md, "_replace"):
        return md._replace(**repl)
    import dataclasses
    if dataclasses.is_dataclass(md):
        try:
            return dataclasses.replace(md, **repl)
        except Exception:  # noqa: BLE001
            pass
    for k, f in repl.items():
        try:
            setattr(md, k, f)
        except Exception:  # noqa: BLE001
            object.__setattr__(md, k, f)
    return md


def _g2s(*a, **k):
    v = ST["v"]
    try:
        key = (v["id"], a, tuple(sorted(k.items())))
        hash(key)
    except TypeError:
        key = (v["id"], repr(a), repr(sorted(k.items())))
    md = MDS.get(key)
    if md is not None:
        return md
    cc = getattr(ORIG_G2S, "cache_clear", None)
    if cc is not None:
        cc()
    ST["make_hits"] = []
    md = ORIG_G2S(*a, **k)
    how = "make" if ST["make_hits"] else "partial"
    if v["kind"] != "base" and not ST["make_hits"]:
        # _make_mxfp4_metadata not on this path (or the row came from the cache): swap names in the partials
        if v.get("block_m") and v["block_m"] != getattr(md, "block_m", v["block_m"]):
            raise RuntimeError("block_m override needs _make_mxfp4_metadata on the path (not hit)")
        repl = {}
        if v.get("kn1"):
            repl["stage1"] = _swap_kname(md.stage1, v["kn1"])
        if v.get("kn2"):
            repl["stage2"] = _swap_kname(md.stage2, v["kn2"])
        md = _replace(md, repl)
    bm = getattr(md, "block_m", None)
    if bm is None and ST["make_hits"]:
        bm = ST["make_hits"][-1][1][2]
    last = ST["make_hits"][-1][1] if ST["make_hits"] else (None, None, None)
    INFO[v["id"]] = dict(kn1=_kname(md.stage1) or last[0], kn2=_kname(md.stage2) or last[1], block_m=bm, how=how,
                         make=list(ST["make_hits"]))
    G2S_ARGS[v["id"]] = (a, k)
    md = _replace(md, {nm: _recorder(getattr(md, nm), v["id"], nm) for nm in ("stage1", "stage2")})
    MDS[key] = md
    return md


fm.get_2stage_cfgs = _g2s

# ------------------------------------------------------------------------------------------------ engine-identical call
from vllm.config import VllmConfig, set_current_vllm_config  # noqa: E402

set_current_vllm_config(VllmConfig()).__enter__()
from vllm._aiter_ops import rocm_aiter_ops  # noqa: E402
from vllm.model_executor.layers.fused_moe.activation import MoEActivation  # noqa: E402
from vllm.model_executor.layers.fused_moe.experts import rocm_aiter_moe as ram  # noqa: E402

rocm_aiter_ops.register_ops_once()
from aiter.ops.shuffle import shuffle_scale, shuffle_weight  # noqa: E402
import types  # noqa: E402

try:
    import d_fp8_dispatch  # env off: only its mxfp8_quant (= the engine's dispatch quant)

    mxfp8_quant = d_fp8_dispatch.mxfp8_quant
except Exception as e:  # noqa: BLE001
    P(f"(d_fp8_dispatch not importable: {e!r}; using aiter per_1x32_mx_quant_hip directly)")
    from aiter import dtypes as _dt
    from aiter.ops.quant import per_1x32_mx_quant_hip

    def mxfp8_quant(x):
        return per_1x32_mx_quant_hip(x, quant_dtype=_dt.fp8, scale_type=_dt.fp8_e8m0, shuffle=False)

dev = torch.device("cuda", 0)
torch.cuda.set_device(dev)
introspect(False)
free = torch.cuda.mem_get_info()[0] / 2**30
P(f"device free {free:.0f} GiB; get_2stage_cfgs{_sig(getattr(ORIG_G2S, '__wrapped__', ORIG_G2S))}; "
  f"_make_mxfp4_metadata {'present' if ORIG_MAKE else 'MISSING (name swap via partial keywords only)'}")
if free < 64:
    P("WARNING: GPU looks busy")

gen = torch.Generator(device=dev).manual_seed(1234)
FP4, E8M0 = torch.float4_e2m1fn_x2, torch.float8_e8m0fnu
w13 = torch.randint(0, 256, (E, 2 * INTER, H // 2), generator=gen, device=dev, dtype=torch.uint8)
s13 = torch.randint(118, 123, (E, 2 * INTER, H // 32), generator=gen, device=dev, dtype=torch.uint8)
w2 = torch.randint(0, 256, (E, H, INTER // 2), generator=gen, device=dev, dtype=torch.uint8)
s2 = torch.randint(118, 123, (E, H, INTER // 32), generator=gen, device=dev, dtype=torch.uint8)
w13s = shuffle_weight(w13.view(FP4), is_guinterleave=True, gate_up=True).view(FP4)
w2s = shuffle_weight(w2.view(FP4), is_guinterleave=True, gate_up=False).view(FP4)
w13s.is_shuffled = True
w2s.is_shuffled = True
s13s = shuffle_scale(s13.view(E8M0).reshape(-1, H // 32), E, True, True)
s2s = shuffle_scale(s2.view(E8M0).reshape(-1, INTER // 32), E, True, False)
del w13, w2, s13, s2
torch.cuda.empty_cache()
for t in (w13s, w2s, s13s, s2s):
    WPTRS.add(t.untyped_storage().data_ptr())

mc = types.SimpleNamespace(
    hidden_dim_unpadded=H, intermediate_size_per_partition=INTER, intermediate_size_per_partition_unpadded=INTER,
    intermediate_pad=None, tp_size=1, swiglu_limit=10.0, activation_situ_beta=None,
    activation_situ_linear_beta=None, use_mxfp4_w4a4_dsv4=False, activation=MoEActivation.SILU,
    use_mori_epv1_kernels=False)
qc = types.SimpleNamespace(use_mxfp4_w4a4=False, use_mxfp4_w4a16=True, w1_scale=s13s, w2_scale=s2s, a1_scale=None,
                           a2_scale=None, w1_bias=None, w2_bias=None, quant_dtype=None, is_scale_swizzled=False,
                           a1_gscale=None, use_nvfp4_w4a4=False)
extra = ram.mxfp4_w4a16_extra_kwargs(qc, mc)
pol = rocm_aiter_ops.get_moe_dispatch_policy()
P(f"vLLM extra kwargs {sorted(extra)} gate_mode {extra.get('gate_mode_override')}; sort dispatch policy {pol}")


def moe(q, s, tw, tid):
    return ram.rocm_aiter_fused_experts(
        hidden_states=q, w1=w13s, w2=w2s, topk_weights=tw, topk_ids=tid, moe_config=mc,
        quant_type=ram.AiterQuantType.BLOCK_1X32, activation=MoEActivation.SILU, quant_config=qc, a1q_scale=s,
        output_dtype=torch.bfloat16, moe_sorting_dispatch_policy=pol, **extra)


FLUSH = torch.empty(args.flush_mb << 20, dtype=torch.uint8, device=dev) if args.flush_mb > 0 else None
SLEEP_CYC = int(args.sleep_ms * 2.1e6)


def _pre():
    if FLUSH is not None:
        FLUSH.zero_()
    if SLEEP_CYC:
        try:
            torch.cuda._sleep(SLEEP_CYC)
        except Exception:  # noqa: BLE001
            pass


def ev_time(fn, pre=None):
    if pre is not None:
        pre()
    _pre()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    fn()
    b.record()
    b.synchronize()
    return a.elapsed_time(b) * 1e3


def kernel_times(fn, n):
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
    agg = {}
    for e in prof.events():
        if e.device_type is not None and str(e.device_type).endswith("CUDA") and e.device_time_total > 0:
            agg[e.name] = agg.get(e.name, 0.0) + e.device_time_total / n
    return agg


RE_G1 = re.compile(r"moe1|gemm1|stage1", re.I)
RE_G2 = re.compile(r"moe2|gemm2|stage2", re.I)


def classify(kt):
    g1 = {k: t for k, t in kt.items() if RE_G1.search(k) and "sort" not in k.lower()}
    g2 = {k: t for k, t in kt.items() if RE_G2.search(k) and k not in g1 and "sort" not in k.lower()}
    other = {k: t for k, t in kt.items() if k not in g1 and k not in g2}
    return g1, g2, other


# ------------------------------------------------------------------------------------------------ variants
def tile(name):
    m = re.search(r"_t(\d+)x(\d+)x(\d+)", name or "")
    return tuple(int(x) for x in m.groups()) if m else None


def full(prefix, n):
    return n if n.startswith("flydsl_") else prefix + n


def g1_grid(bm):
    out = []
    for bn in (64, 128, 256):
        for w in ("", "_w2", "_w3", "_w4"):
            for bnt in ("", "_bnt0"):
                for kw in (("", "_kw2") if bn == 64 else ("",)):
                    out.append(f"t{bm}x{bn}x256{w}{bnt}_gui{kw}_fp8")
    for bn in (128, 256):          # bf16 intermediate (no fused fp8 output quant), like the 2048 row's GEMM1
        for w in ("_w3", "_w4"):
            for bnt in ("", "_bnt0"):
                out.append(f"t{bm}x{bn}x256{w}{bnt}_gui")
    return [G1P + s for s in out]


def g2_grid(bm, kn2_0):
    out = []
    bms = [b for b in (16, 32, 64, 128) if bm // 2 <= b <= bm]
    for b in bms:
        for bn in (128, 256, 512):
            for epi in ("atomic", "atomic_nt", "atomic_persist", "atomic_persist_nt", "reduce", "reduce_nt"):
                out.append(G2L + f"t{b}x{bn}x128_{epi}_sbm{bm}")
    t0 = tile(kn2_0)
    db, dn = (t0[0], t0[1]) if t0 and t0[0] <= bm else (min(64, bm), 256)
    base_epi = "atomic_nt" if kn2_0 and "_nt" in kn2_0 else "atomic"
    for sp in ("0", "101", "102", "201", "202", "204", "401", "404", "801", "802"):
        out.append(G2L + f"t{db}x{dn}x128_{base_epi}_sbm{bm}_sp{sp}")
    out.append(G2L + f"t{db}x{dn}x128_scatter_sbm{bm}")
    for b in (32, 64):
        if b > bm:
            continue
        for bn in (128, 256):
            for epi in ("atomic", "atomic_persist", "atomic_bnt2"):
                out.append(G2N + f"t{b}x{bn}x128_{epi}")
    return out


def compatible_g1(n, bm):
    t = tile(n)
    return t is not None and t[0] == bm and n.startswith(G1P)


def compatible_g2(n, bm):
    t = tile(n)
    if t is None or t[0] > bm:
        return False
    m = re.search(r"_sbm(\d+)", n)
    return (m is None and n.startswith(G2N)) or (m is not None and int(m.group(1)) == bm)


def build_variants(kn1_0, kn2_0, bm0, extra_names, rows):
    kinds = set(args.kinds.split(","))
    vs = []

    def add(kind, kn1=None, kn2=None, bm=None, src="grid"):
        if kind == "g1":
            if kn1 == kn1_0:
                return
            vid = "g1:" + kn1.replace(G1P, "")
        elif kind == "g2":
            if kn2 == kn2_0:
                return
            vid = "g2:" + kn2.replace(G2L, "L:").replace(G2N, "N:")
        else:
            if (kn1, kn2, bm) == (kn1_0, kn2_0, bm0):
                return
            vid = f"row:{bm}|{kn1.replace(G1P, '')}|{kn2.replace(G2L, 'L:').replace(G2N, 'N:')}"
        if vid in SKIP or any(x["id"] == vid for x in vs):
            return
        vs.append(dict(id=vid, kind=kind, kn1=kn1, kn2=kn2, block_m=bm if kind == "row" else None, src=src))

    if args.variants:
        for spec in args.variants.split(","):
            spec = spec.strip()
            if spec.startswith("g1:"):
                add("g1", kn1=full(G1P, spec[3:]), src="cli")
            elif spec.startswith("g2:"):
                n = spec[3:]
                add("g2", kn2=n if n.startswith("flydsl_") else (G2L + n if "_sbm" in n else G2N + n), src="cli")
            elif spec.startswith("row:"):
                bm, a, b = spec[4:].split("|")
                add("row", kn1=full(G1P, a), kn2=b if b.startswith("flydsl_") else (G2L + b if "_sbm" in b else G2N + b),
                    bm=int(bm), src="cli")
            else:
                raise SystemExit(f"bad --variants entry {spec!r}")
        return vs
    if "g1" in kinds:
        for n in g1_grid(bm0):
            add("g1", kn1=n)
        for n in sorted(extra_names["g1"]):
            if compatible_g1(n, bm0):
                add("g1", kn1=n, src="shipped")
    if "g2" in kinds:
        for n in g2_grid(bm0, kn2_0):
            add("g2", kn2=n)
        for n in sorted(extra_names["g2"]):
            if compatible_g2(n, bm0):
                add("g2", kn2=n, src="shipped")
    if "row" in kinds:
        for _, r in rows:
            try:
                add("row", kn1=r["kernelName1"].strip(), kn2=r["kernelName2"].strip(), bm=int(r["block_m"]),
                    src=f"csv token {r.get('token')}")
            except (KeyError, ValueError):
                pass
    return vs


# ------------------------------------------------------------------------------------------------ main loop
def make_inputs(M):
    g = torch.Generator(device=dev).manual_seed(args.seed * 1000 + M)
    x = torch.randn(M, H, generator=g, device=dev).to(torch.bfloat16)
    q, s = mxfp8_quant(x)
    bias = args.skew * torch.randn(E, generator=g, device=dev)
    logits = torch.randn(M, E, generator=g, device=dev) + bias
    topv, topi = logits.topk(TOPK, dim=-1)
    tw = torch.softmax(topv, dim=-1).float()
    tid = topi.to(torch.int32)
    cnt = torch.bincount(tid.flatten().long(), minlength=E)
    nact = int((cnt > 0).sum())
    P(f"  routing M={M} skew {args.skew}: rows/expert mean {cnt.float().mean():.1f} max {int(cnt.max())} "
      f"min {int(cnt.min())} p90 {cnt.float().quantile(0.9):.0f}; active experts {nact}/{E}")
    return q, s, tw, tid, nact


def rel(a, b):
    d = (a.float() - b.float()).abs()
    return (d.max() / b.float().abs().max().clamp_min(1e-30)).item(), \
        ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30)).item()


def short(n, k=72):
    return (n or "-")[:k]


def run_M(M, csvinfo):
    _, rows, names = csvinfo
    pad = getattr(fm, "get_padded_M", None)
    P(f"== M {M} (aiter bucket {pad(M) if pad else '?'})")
    q, s, tw, tid, nact = make_inputs(M)
    g1_bytes, g2_bytes = nact * G1_BYTES_PER_EXPERT, nact * G2_BYTES_PER_EXPERT

    def call():
        return moe(q, s, tw, tid)

    base = dict(id="default", kind="base", kn1=None, kn2=None, block_m=None, src="aiter")
    ST["v"] = base
    ST["cap"] = True
    t0 = time.time()
    ref = call().clone()
    torch.cuda.synchronize()
    ST["cap"] = False
    ref2 = call().clone()
    torch.cuda.synchronize()
    noise = rel(ref2, ref)
    inf = INFO.get("default", {})
    kn1_0, kn2_0, bm0 = inf.get("kn1"), inf.get("kn2"), inf.get("block_m")
    if bm0 is None and tile(kn1_0):
        bm0 = tile(kn1_0)[0]
    P(f"  default row: block_m {bm0} kn1 {kn1_0} kn2 {kn2_0} (via {inf.get('how')}, first call {time.time() - t0:.1f}s,"
      f" run-to-run maxrel {noise[0]:.1e} l2rel {noise[1]:.1e})")
    a, k = G2S_ARGS.get("default", ((), {}))
    P(f"  get_2stage_cfgs key: args {a!r} kwargs {k!r}")
    for nm in ("stage1", "stage2"):
        c = CAP.get(("default", nm))
        if c:
            P(f"  captured {nm}: fn {short(repr(getattr(c[0], 'func', c[0])), 90)} kw {sorted(c[2])[:24]}; "
              f"zeroed-before-call {[tuple(t.shape) for t in c[3]]}")
        else:
            P(f"  WARNING: {nm} not captured (isolated timing falls back to profiler kernel times)")
    vs = build_variants(kn1_0, kn2_0, bm0, names, rows)
    P(f"  {len(vs)} variants: g1 {sum(v['kind'] == 'g1' for v in vs)}, g2 {sum(v['kind'] == 'g2' for v in vs)}, "
      f"row {sum(v['kind'] == 'row' for v in vs)}")

    res = {}
    for v in [base] + vs:
        ST["v"] = v
        P(f"TRY {M} {v['id']}")
        t0 = time.time()
        try:
            ST["cap"] = True
            out = call().clone()
            torch.cuda.synchronize()
            ST["cap"] = False
            for _ in range(args.warm):
                call()
            torch.cuda.synchronize()
            kt = kernel_times(call, args.prof_iters)
        except Exception as exc:  # noqa: BLE001
            ST["cap"] = False
            torch.cuda.synchronize()
            P(f"  {v['id']:70s} FAILED: {type(exc).__name__}: {str(exc)[:240]}")
            continue
        g1k, g2k, oth = classify(kt)
        mr, l2 = rel(out, ref)
        nan = bool(torch.isnan(out).any())
        iv = INFO.get(v["id"], {})
        r = dict(v=v, out=None, maxrel=mr, l2=l2, nan=nan, g1k=g1k, g2k=g2k, oth=sum(oth.values()),
                 kn1=iv.get("kn1"), kn2=iv.get("kn2"), bm=iv.get("block_m"), t1=[], t2=[], te=[],
                 compile_s=time.time() - t0)
        if v["kind"] != "base":
            wanted = [x for x in (v.get("kn1"), v.get("kn2")) if x]
            got = [x for x in (r["kn1"], r["kn2"]) if x]
            if not got:
                P(f"  {v['id']}: WARNING cannot read kernel names back from the metadata; trusting the override")
            elif not all(w in got for w in wanted):
                P(f"  {v['id']:70s} NOT APPLIED: metadata has {got}")
                continue
        res[v["id"]] = r
        b = res.get("default")
        samek = v["kind"] != "base" and b is not None and \
            ((v["kind"] == "g1" and set(g1k) == set(b["g1k"])) or (v["kind"] == "g2" and set(g2k) == set(b["g2k"])))
        r["samek"] = samek
        P(f"  {v['id']:70s} ok {r['compile_s']:5.1f}s  prof g1 {sum(g1k.values()):6.1f} g2 {sum(g2k.values()):6.1f} "
          f"other {r['oth']:6.1f} us  maxrel {mr:.1e} l2rel {l2:.1e}{' NaN!' if nan else ''}{' SAMEK' if samek else ''}"
          f"  | {short(' + '.join(g1k), 60)} | {short(' + '.join(g2k), 60)}")

    # round-robin timing
    ok = list(res.values())
    order = [r["v"]["id"] for r in ok]
    for rep in range(args.reps + 2):
        for i in range(len(order)):
            r = res[order[(i + rep) % len(order)]]
            vid, kind = r["v"]["id"], r["v"]["kind"]
            for nm, lst, need in (("stage1", r["t1"], kind in ("base", "g1", "row")),
                                  ("stage2", r["t2"], kind in ("base", "g2", "row"))):
                c = CAP.get((vid, nm))
                if not need or c is None:
                    continue
                fn, ca, ck, zl = c
                try:
                    t = ev_time(lambda: fn(*ca, **ck), pre=(lambda: [z.zero_() for z in zl]) if zl else None)
                except Exception as exc:  # noqa: BLE001
                    P(f"  {vid} isolated {nm} FAILED ({type(exc).__name__}: {str(exc)[:160]}); profiler time used")
                    del CAP[(vid, nm)]
                    continue
                if rep >= 2:
                    lst.append(t)
            if not args.no_e2e:
                ST["v"] = r["v"]
                try:
                    t = ev_time(call)
                except Exception as exc:  # noqa: BLE001
                    P(f"  {vid} e2e FAILED in timing ({type(exc).__name__}: {str(exc)[:160]})")
                    continue
                if rep >= 2:
                    r["te"].append(t)

    def med(x):
        return statistics.median(x) if x else None

    for r in ok:
        p1, p2 = sum(r["g1k"].values()), sum(r["g2k"].values())
        r["T1"] = med(r["t1"]) or p1 or None
        r["T2"] = med(r["t2"]) or p2 or None
        r["TE"] = med(r["te"])
    b = res["default"]

    def bw(nbytes, us):
        return f"{nbytes / us / 1e6:5.2f}TB/s" if us else "   -    "

    def x(base_t, t):
        return f"x{base_t / t:.3f}" if base_t and t else "  -   "

    P(f"  -- M {M}: us per call (isolated stage = median of {args.reps} CUDA-event timings after flush; prof = "
      f"torch.profiler kernel time); weights read: GEMM1 {g1_bytes / 1e9:.2f} GB, GEMM2 {g2_bytes / 1e9:.2f} GB")
    hdr = f"  {'variant':70s} {'GEMM1':>7s} {'BW':>9s} {'spd':>7s} {'GEMM2':>7s} {'BW':>9s} {'spd':>7s} " \
          f"{'g1+g2':>7s} {'e2e':>7s} {'maxrel':>8s} {'l2rel':>8s}"
    P(hdr)
    for r in sorted(ok, key=lambda r: (r["v"]["kind"] != "base", r["v"]["kind"],
                                       (r["T1"] if r["v"]["kind"] == "g1" else r["T2"] if r["v"]["kind"] == "g2"
                                        else (r["T1"] or 0) + (r["T2"] or 0)) or 1e9)):
        kind = r["v"]["kind"]
        t1 = r["T1"] if kind in ("base", "g1", "row") else None
        t2 = r["T2"] if kind in ("base", "g2", "row") else None
        tsum = (r["T1"] or 0) + (r["T2"] or 0)
        flag = (" NaN!" if r["nan"] else "") + (" BAD" if r["maxrel"] > args.tol else "") + \
            (" SAMEK" if r.get("samek") else "")
        P(f"  {r['v']['id']:70s} {t1 or 0:7.1f} {bw(g1_bytes, t1)} {x(b['T1'], t1):>7s} {t2 or 0:7.1f} "
          f"{bw(g2_bytes, t2)} {x(b['T2'], t2):>7s} {tsum:7.1f} {r['TE'] or 0:7.1f} {r['maxrel']:8.1e} "
          f"{r['l2']:8.1e}{flag}")

    def best(kind, key):
        c = [r for r in ok if r["v"]["kind"] in (kind, "base") and not r["nan"] and r["maxrel"] <= args.tol
             and key(r)]
        return min(c, key=key) if c else None

    bg1 = best("g1", lambda r: r["T1"])
    bg2 = best("g2", lambda r: r["T2"])
    brow = best("row", lambda r: (r["T1"] or 0) + (r["T2"] or 0) or None)

    def desc(r, t, bt, nbytes):
        if r is None:
            return "none"
        return f"{r['v']['id']} {t:.1f}us {bw(nbytes, t).strip()} {x(bt, t)} maxrel {r['maxrel']:.1e}"

    P(f"SUMMARY M={M} bucket={pad(M) if pad else '?'} default[bm {bm0} | {short(kn1_0, 60)} | {short(kn2_0, 70)}] "
      f"GEMM1 {b['T1'] or 0:.1f}us {bw(g1_bytes, b['T1']).strip()} GEMM2 {b['T2'] or 0:.1f}us "
      f"{bw(g2_bytes, b['T2']).strip()} || best GEMM1: {desc(bg1, bg1['T1'] if bg1 else 0, b['T1'], g1_bytes)} "
      f"|| best GEMM2: {desc(bg2, bg2['T2'] if bg2 else 0, b['T2'], g2_bytes)} "
      f"|| best row: {desc(brow, ((brow['T1'] or 0) + (brow['T2'] or 0)) if brow else 0, (b['T1'] or 0) + (b['T2'] or 0), g1_bytes + g2_bytes)}")
    P(f"  default GPU kernels: GEMM1 {' + '.join(b['g1k']) or '?'} | GEMM2 {' + '.join(b['g2k']) or '?'}")
    # free this M's captured buffers
    CAP.clear()
    MDS.clear()
    INFO.clear()
    torch.cuda.empty_cache()


csvinfo = csv_rows()
lits, _ = source_literals()
for n in lits:
    csvinfo[2]["g1" if "moe1" in n else "g2"].add(n)
P(f"candidate names shipped by aiter (CSV + source literals): {len(csvinfo[2]['g1'])} gemm1, {len(csvinfo[2]['g2'])} gemm2")
for M in [int(t) for t in args.tokens.split(",") if t]:
    run_M(M, csvinfo)
P("DONE")
