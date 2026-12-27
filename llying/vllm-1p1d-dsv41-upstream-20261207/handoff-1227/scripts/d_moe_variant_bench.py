#!/usr/bin/env python3
"""Decode MoE expert-GEMM variant search: aiter FlyDSL a8w4 GEMM1 / GEMM2 variants at DeepSeek-V4.1-Flash DECODE shapes
on one MI355X (single GPU, random weights, no model load, no RCCL). v2 (12-04, after run dmv1).

Shape per rank (decode MoE = TP2 over the 2 DP ranks): hidden 5120, inter 1152, 384 experts, top-6, swiglu_limit 10.
a8w4: MXFP8 activations (fp8 + per-1x32 e8m0 = d_fp8_dispatch, aiter's passthrough branch) x MXFP4 weights shuffled
INTERLEAVED. Called exactly like the engine (vLLM rocm_aiter_fused_experts -> aiter.fused_moe), so the default row is
the production one: get_padded_M(M) buckets; 2049..4096 -> flydsl_moe1_afp8_wfp4_bf16_t64x128x256_w4_gui_fp8 +
flydsl_moe2_layout_afp8_wfp4_bf16_t64x256x128_atomic_nt_sbm64; 1025..2048 -> t64x128x256_w3_bnt0_gui +
flydsl_moe2_afp8_wfp4_bf16_t64x128x128_atomic.

What dmv1 (v1) got wrong and how v2 does it:
 * Override path. On the a8w4 path aiter does NOT call _make_mxfp4_metadata, so v1 swapped the 'kernelName' keyword
   of the stage partials. The rest of the metadata (fp8 vs bf16 intermediate, v2 output layout, reduce epilog,
   block_m) stayed the default row's -> 'tuple has no .view', 'Runtime reduce overrides require ...', no block_m.
   v2 builds every variant through aiter's own row logic: get_2stage_cfgs(..., config_file=<csv>) with a one-row CSV =
   the tuned dsv41_fp8 row of this bucket with kernelName1 / kernelName2 / block_m replaced. A control variant 'ctl'
   (the unchanged row through the same route) must reproduce the default kernel names, else the script falls back to
   the v1 partial swap and says so. The metadata's kernel names are checked against the request (NOT APPLIED).
 * GEMM1 invisible. The fp8-output GEMM1 GPU kernel name does not contain moe1/gemm1 (v1's regex), so 'prof g1 0'
   and every g1 variant was SAMEK by empty-set equality. v2 never classifies by name: each stage call is replayed
   alone and ALL kernels it launches are attributed to it (profiler timeline split at a GPU-sleep marker kernel).
   SAMEK = same launched kernel names as the default for that stage; SAMEK variants are never 'best'.
 * Timing. v1's CUDA-event 'isolated' times included host launch latency (FlyDSL's Python launch path is slower than
   the 0.3 ms GPU sleep; default GEMM1 630 us vs 458 in the trace) and the profiler numbers drifted with run order
   (identical GEMM2 244 us first, 300-315 us later). v2: primary metric = profiler DEVICE time of the stage's
   kernels; every variant call is paired with a default call (ABAB, order alternating per rep, variant order shuffled
   per rep); speedup = 1 / median(variant/default) over pairs; the default's own spread (p10/p90) and the control's
   ratio (same kernels, separate metadata) are printed as the noise floor. Event times and host launch times are
   still printed (eager, cross-check only).
 * Whole rows: after the single-GEMM sweeps, the top GEMM1 x top GEMM2 variants are combined into rows (same block_m)
   and checked (correctness + paired stage1/stage2/e2e device time). Rows of other buckets (CSV) are timed too.

Output per M: tables for GEMM1, GEMM2, rows (device us, effective weight TB/s, paired speedup, event/host us, maxrel,
launched kernels), and one 'SUMMARY M=...' line. Weight bytes = active experts x (MXFP4 + e8m0): GEMM1 2.41 GB,
GEMM2 1.20 GB at 384 active experts.

Usage (engine image, one GPU): python3 -u d_moe_variant_bench.py [--tokens 1024,1536,2048,2560,3072] [--skew 0.6]
  [--kinds g1,g2,row] [--variants g1:<sfx>,g2:<sfx>,row:<bm>|<kn1>|<kn2>] [--skip id,..] [--reps 12] [--top 3]
  [--introspect]   (wrapper: scripts/d_moe_variant_bench.sh)
"""
import argparse
import csv
import functools
import glob
import hashlib
import inspect
import os
import random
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
SHAPE_CSV = "dsv41_fp8_tuned_fmoe.csv"

ap = argparse.ArgumentParser()
ap.add_argument("--tokens", default="1024,1536,2048,2560,3072", help="gathered rows per MoE call (both DP ranks)")
ap.add_argument("--skew", type=float, default=0.6, help="sigma of a per-expert logit bias (0 = uniform routing)")
ap.add_argument("--kinds", default="g1,g2,row,trow",
                help="g1, g2, row (CSV rows via config_file), trow (other buckets' rows via token remap)")
ap.add_argument("--variants", default="", help="explicit list instead of the generated grid: g1:<kn1>, g2:<kn2>, "
                "row:<block_m>|<kn1>|<kn2> (names with or without the flydsl_... prefix), comma separated")
ap.add_argument("--skip", default=os.environ.get("DMV_SKIP", ""), help="variant ids to skip (e.g. GPU faults)")
ap.add_argument("--reps", type=int, default=12, help="ABAB pairs per variant and stage")
ap.add_argument("--warm", type=int, default=2)
ap.add_argument("--top", type=int, default=3, help="best GEMM1 x best GEMM2 variants combined into rows")
ap.add_argument("--flush-mb", type=int, default=512, help="buffer zeroed before each timed call (0 = off)")
ap.add_argument("--sleep-ms", type=float, default=2.0, help="GPU sleep (marker + launch hiding) before each call")
ap.add_argument("--tol", type=float, default=3e-2, help="max|diff|/max|ref| above this = BAD (not eligible as best)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--no-e2e", action="store_true", help="skip the whole-fused_moe paired timing")
ap.add_argument("--partial", action="store_true", help="force the v1 partial-keyword override (debug only)")
ap.add_argument("--introspect", action="store_true", help="print aiter signatures / CSV rows / name literals and exit")
args = ap.parse_args()

os.environ.setdefault("VLLM_ROCM_USE_AITER", "1")
os.environ.setdefault("VLLM_ROCM_USE_AITER_MOE", "1")
os.environ["AITER_BF16_FP8_MOE_BOUND"] = "0"          # vLLM sets this at weight load: fp8 activations at every M
os.environ.pop("VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4", None)  # a8w4 (decode) path, not the prefill a4w4 one
for k in ("VPD_D_FP8_DISPATCH", "VPD_P_GEMM2_VARIANT", "VPD_D_MOE_VARIANT"):
    os.environ.pop(k, None)
sys.path.insert(0, "/shared_nfs/liyingli/vllm-pd-dpsk/w-up/instr")

import torch  # noqa: E402

import aiter  # noqa: E402
import d_moe_variant as DMV  # noqa: E402  (env popped above: helpers only, no patch)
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
    """Tuned rows for this decode shape (a8w4: q_dtype_a fp8) from every aiter CSV, plus all afp8_wfp4 names.
    Returns (paths, [(relpath, row, fieldnames)], {'g1': names, 'g2': names})."""
    paths = sorted(glob.glob(os.path.join(AROOT, "**", "*fmoe*.csv"), recursive=True))
    rows, names = [], {"g1": set(), "g2": set()}
    for p in paths:
        try:
            with open(p, errors="replace") as f:
                rd = csv.DictReader(f)
                for r in rd:
                    k1, k2 = (r.get("kernelName1") or "").strip(), (r.get("kernelName2") or "").strip()
                    if "afp8_wfp4" in k1:
                        names["g1"].add(k1)
                    if "afp8_wfp4" in k2:
                        names["g2"].add(k2)
                    if (r.get("model_dim"), r.get("inter_dim"), r.get("expert"), r.get("topk")) == \
                            (str(H), str(INTER), str(E), str(TOPK)) and "float8" in (r.get("q_dtype_a") or "") \
                            and k1 and k2:
                        rows.append((os.path.relpath(p, AROOT), r, list(rd.fieldnames)))
        except Exception as e:  # noqa: BLE001
            P(f"  csv {p}: {e!r}")
    return paths, rows, names


def source_literals():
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
                if re.search(r"re\.(compile|match|search|fullmatch)\(|_parse|parse_|config_file", ln):
                    parsers.append(f"{os.path.relpath(p, AROOT)}:{i + 1}: {ln.strip()[:160]}")
    return out, parsers


def introspect(full):
    P(f"aiter {getattr(aiter, '__version__', '?')} at {AROOT}; torch {torch.__version__}; "
      f"device {torch.cuda.get_device_name(0)}")
    for nm in ("fused_moe", "fused_moe_2stages", "get_2stage_cfgs", "_make_mxfp4_metadata", "get_padded_M"):
        f = getattr(fm, nm, None)
        P(f"  aiter.fused_moe.{nm}: {'MISSING' if f is None else _sig(getattr(f, '__wrapped__', f))}")
    paths, rows, names = csv_rows()
    P(f"  {len(paths)} fmoe csv files; tuned rows for ({H},{INTER},{E},{TOPK}, fp8 act):")
    for p, r, _ in sorted(rows, key=lambda pr: int(pr[1].get("token", 0) or 0)):
        P(f"    {p}: token {r.get('token')} block_m {r.get('block_m')} {r.get('kernelName1')} {r.get('kernelName2')}"
          f" us {r.get('us', '')}")
    P(f"  afp8_wfp4 names in all CSVs: {len(names['g1'])} gemm1, {len(names['g2'])} gemm2")
    if full:
        for k in ("g1", "g2"):
            for n in sorted(names[k]):
                P(f"    {k} {n}")
        lits, parsers = source_literals()
        P(f"  afp8_wfp4 name literals in aiter sources: {len(lits)}")
        for n in sorted(lits):
            P(f"    {n}")
        P("  name-parsing / config_file lines in modules mentioning moe1_/moe2_layout + afp8:")
        for ln in parsers[:160]:
            P(f"    {ln}")
        for nm in ("get_2stage_cfgs", "_make_mxfp4_metadata"):
            f = getattr(fm, nm, None)
            if f is not None:
                try:
                    P(f"  ---- source of aiter.fused_moe.{nm} ----")
                    P(inspect.getsource(getattr(f, "__wrapped__", f))[:8000])
                except Exception as e:  # noqa: BLE001
                    P(f"  (no source: {e!r})")


if args.introspect:
    introspect(True)
    sys.exit(0)

# ------------------------------------------------------------------------------------------------ hooks
ORIG_G2S = getattr(fm, "get_2stage_cfgs", None)
if ORIG_G2S is None:
    introspect(True)
    sys.exit("aiter.fused_moe.get_2stage_cfgs missing: cannot force variants in this aiter build (see above)")
G2S_SIG = inspect.signature(getattr(ORIG_G2S, "__wrapped__", ORIG_G2S))
HAS_CFG = "config_file" in G2S_SIG.parameters
ST = {"v": None, "cap": False, "route": "partial" if (args.partial or not HAS_CFG) else "cfg"}
MDS = {}          # (variant id, cfg key) -> wrapped MOEMetadata
INFO = {}         # variant id -> dict(kn1, kn2, block_m, route)
CAP = {}          # (variant id, 'stage1'|'stage2') -> (fn, args, kwargs, zero_list)
WPTRS = set()     # storage pointers of the expert weights (never copied)
G2S_ARGS = {}
SHAPE_ROWS = {}   # token bucket -> (fieldnames, row) of the tuned dsv41_fp8 csv
DEF = {}          # default row of the current M: kn1, kn2, block_m
CFG_DIR = "/tmp/dmv_cfg"
os.makedirs(CFG_DIR, exist_ok=True)


class NotApplied(RuntimeError):
    pass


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
        if hasattr(o, "is_shuffled"):
            try:
                c.is_shuffled = o.is_shuffled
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
    for at in ("func", "args", "keywords"):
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
    import copy
    import dataclasses
    if dataclasses.is_dataclass(md):
        try:
            return dataclasses.replace(md, **repl)
        except Exception:  # noqa: BLE001
            pass
    md = copy.copy(md)  # never mutate an object that aiter's lru cache may hold
    for k, f in repl.items():
        try:
            setattr(md, k, f)
        except Exception:  # noqa: BLE001
            object.__setattr__(md, k, f)
    return md


def want(v):
    """Requested (kn1, kn2, block_m) of a variant, resolved against the current default row."""
    return (v.get("kn1") or DEF["kn1"], v.get("kn2") or DEF["kn2"], v.get("block_m") or DEF["block_m"])


def _cfg_file(token, kn1, kn2, bm):
    if token not in SHAPE_ROWS:
        raise NotApplied(f"no tuned {SHAPE_CSV} row for token bucket {token} to derive a config file from")
    fields, row = SHAPE_ROWS[token]
    r = dict(row)
    r["kernelName1"], r["kernelName2"], r["block_m"] = kn1, kn2, str(bm)
    h = hashlib.sha1(f"{token}|{kn1}|{kn2}|{bm}".encode()).hexdigest()[:16]
    path = os.path.join(CFG_DIR, f"{h}.csv")
    if not os.path.exists(path):
        with open(path + ".tmp", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerow(r)
        os.replace(path + ".tmp", path)
    return path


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
    route = "aiter"
    if v["kind"] == "base":
        md = ORIG_G2S(*a, **k)
    elif v["kind"] == "trow":
        # aiter's own lookup with the token key of another bucket: that bucket's full tuned row (block_m, kernels,
        # intermediate format, epilog) = what a tuned CSV with this bucket's entry replaced would give the engine
        b = G2S_SIG.bind(*a, **k)
        b.arguments["token"] = v["tok"]
        md = ORIG_G2S(*b.args, **b.kwargs)
        route = f"tok{v['tok']}"
    else:
        kn1, kn2, bm = want(v)
        if ST["route"] == "cfg":
            b = G2S_SIG.bind(*a, **k)
            # same row-file builder as the engine override (instr/d_moe_variant.py): copy of the merged tuned-CSV
            # row(s) of this call with the kernels / block_m replaced (dmv2: the per-model csv lacks index columns)
            b.arguments["config_file"] = DMV.make_cfg_file(b.arguments, DEF["kn1"], DEF["kn2"], DEF["block_m"],
                                                           kn1, kn2, bm)
            md = ORIG_G2S(*b.args, **b.kwargs)
            route = "cfg"
        else:
            if bm != DEF["block_m"]:
                raise NotApplied("block_m change impossible with the partial-keyword route")
            md = ORIG_G2S(*a, **k)
            repl = {}
            if kn1 != _kname(md.stage1):
                repl["stage1"] = _swap_kname(md.stage1, kn1)
            if kn2 != _kname(md.stage2):
                repl["stage2"] = _swap_kname(md.stage2, kn2)
            if repl:
                md = _replace(md, repl)
            route = "partial"
        got = (_kname(md.stage1), _kname(md.stage2), getattr(md, "block_m", bm))
        if got[0] != kn1 or got[1] != kn2 or (got[2] is not None and int(got[2]) != int(bm)):
            raise NotApplied(f"metadata has {got}, wanted {(kn1, kn2, bm)} (route {route})")
    INFO[v["id"]] = dict(kn1=_kname(md.stage1), kn2=_kname(md.stage2), block_m=getattr(md, "block_m", None),
                         route=route, type=type(md).__name__)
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
P(f"device free {free:.0f} GiB; get_2stage_cfgs has config_file: {HAS_CFG}; override route: {ST['route']}")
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


# ------------------------------------------------------------------------------------------------ timing primitives
from torch.profiler import ProfilerActivity, profile  # noqa: E402

FLUSH = torch.empty(args.flush_mb << 20, dtype=torch.uint8, device=dev) if args.flush_mb > 0 else None
SLEEP_CYC = max(1000, int(args.sleep_ms * 2.1e6))
SKIP_RE = re.compile(r"FillFunctor|fill_kernel|[Mm]emset|[Mm]emcpy|CatArrayBatched", re.I)
MARK_T = torch.zeros(1, dtype=torch.int64, device=dev)


def _dev_events(prof):
    out = []
    for e in prof.events():
        if e.device_type is None or not str(e.device_type).endswith("CUDA"):
            continue
        tr = getattr(e, "time_range", None)
        if tr is None:
            continue
        out.append((tr.start, tr.end, e.name))
    out.sort(key=lambda x: x[0])
    return out


def _marker_fn():
    try:
        torch.cuda._sleep(1000)
        torch.cuda.synchronize()
        return lambda: torch.cuda._sleep(SLEEP_CYC), True
    except Exception as e:  # noqa: BLE001
        P(f"(torch.cuda._sleep unavailable: {e!r}; marker = int64 add, no launch hiding)")
        return lambda: MARK_T.add_(1), False


MARKER, HAVE_SLEEP = _marker_fn()
with profile(activities=[ProfilerActivity.CUDA]) as _p:
    for _ in range(3):
        MARKER()
    torch.cuda.synchronize()
_mk = [n for _, _, n in _dev_events(_p)]
MARKER_NAME = max(set(_mk), key=_mk.count) if _mk else None
P(f"marker kernel: {MARKER_NAME!r} (seen {len(_mk)}/3); sleep {args.sleep_ms} ms; flush {args.flush_mb} MB")


def run_seq(seq):
    """seq: list of (fn, zero_list). Each call: zero its atomic outputs, flush L2/MALL, marker (GPU sleep), events
    around the call. Returns ([(event_us, host_us, device_us|None, [kernel names])], ok) -- device time = sum of the
    durations of all kernels between this call's marker and the next one, minus fills / memsets."""
    evs = []
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for fn, zl in seq:
            for z in zl:
                z.zero_()
            if FLUSH is not None:
                FLUSH.zero_()
            MARKER()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            h0 = time.perf_counter()
            fn()
            h1 = time.perf_counter()
            b.record()
            evs.append((a, b, (h1 - h0) * 1e6))
        torch.cuda.synchronize()
    segs, cur = [], None
    for st, en, nm in _dev_events(prof):
        if nm == MARKER_NAME:
            cur = []
            segs.append(cur)
            continue
        if cur is None or SKIP_RE.search(nm):
            continue
        cur.append((nm, en - st))
    ok = MARKER_NAME is not None and len(segs) == len(seq)
    out = []
    for i, (a, b, h) in enumerate(evs):
        if ok:
            out.append((a.elapsed_time(b) * 1e3, h, sum(d for _, d in segs[i]), [n for n, _ in segs[i]]))
        else:
            out.append((a.elapsed_time(b) * 1e3, h, None, []))
    return out, ok


# ------------------------------------------------------------------------------------------------ variants
def tile(name):
    m = re.search(r"_t(\d+)x(\d+)x(\d+)", name or "")
    return tuple(int(x) for x in m.groups()) if m else None


def full(prefix, n):
    return n if n.startswith("flydsl_") else prefix + n


def full2(n):
    return n if n.startswith("flydsl_") else (G2L + n if "_sbm" in n else G2N + n)


def g1_grid(bm):
    out = []
    for bn in ((64, 128, 256) if bm <= 32 else (128, 256)):   # BN64 is only valid with BM32 (dmv1)
        for w in ("", "_w2", "_w3", "_w4"):
            for bnt in ("", "_bnt0"):
                for kw in (("", "_kw2") if bn == 64 else ("",)):
                    out.append(f"t{bm}x{bn}x256{w}{bnt}_gui{kw}_fp8")
                    out.append(f"t{bm}x{bn}x256{w}{bnt}_gui{kw}")          # bf16 intermediate (2048-row style)
    return [G1P + s for s in out]


def g2_grid(bm, kn2_0):
    out = []
    for b in sorted({max(16, bm // 2), bm}):
        for bn in (128, 256, 512):
            for epi in ("atomic", "atomic_nt", "reduce", "reduce_nt"):   # persist: aiter asserts for a8w4
                out.append(G2L + f"t{b}x{bn}x128_{epi}_sbm{bm}")
    t0 = tile(kn2_0)
    db, dn = (t0[0], t0[1]) if t0 and t0[0] <= bm else (min(64, bm), 256)
    base_epi = "atomic_nt" if kn2_0 and "_nt" in kn2_0 else "atomic"
    for sp in ("0", "101", "102", "201", "202", "204", "401", "404", "801", "802"):
        out.append(G2L + f"t{db}x{dn}x128_{base_epi}_sbm{bm}_sp{sp}")
    out.append(G2L + f"t{db}x{dn}x128_scatter_sbm{bm}")
    for bn in (128, 256):                 # non-layout family: BM must equal the sorting block_m (dmv1)
        for epi in ("atomic", "atomic_bnt2", "atomic_nt"):
            out.append(G2N + f"t{bm}x{bn}x128_{epi}")
    return out


def compatible_g1(n, bm):
    t = tile(n)
    return t is not None and t[0] == bm and n.startswith(G1P)


def compatible_g2(n, bm):
    t = tile(n)
    if t is None or t[0] > bm or "persist" in n:
        return False
    m = re.search(r"_sbm(\d+)", n)
    return (m is None and n.startswith(G2N) and t[0] == bm) or (m is not None and int(m.group(1)) == bm)


def vid_of(kind, kn1=None, kn2=None, bm=None):
    s1 = (kn1 or "").replace(G1P, "")
    s2 = (kn2 or "").replace(G2L, "L:").replace(G2N, "N:")
    return {"g1": f"g1:{s1}", "g2": f"g2:{s2}"}.get(kind, f"{kind}:{bm}|{s1}|{s2}")


def build_variants(extra_names, rows):
    kn1_0, kn2_0, bm0 = DEF["kn1"], DEF["kn2"], DEF["block_m"]
    kinds = set(args.kinds.split(","))
    vs = [dict(id="ctl", kind="ctl", kn1=None, kn2=None, block_m=None, src="control: default row via the same route")]

    def add(kind, kn1=None, kn2=None, bm=None, src="grid"):
        if kind == "g1" and kn1 == kn1_0 or kind == "g2" and kn2 == kn2_0:
            return
        if kind == "row" and (kn1, kn2, int(bm)) == (kn1_0, kn2_0, int(bm0)):
            return
        vid = vid_of(kind, kn1, kn2, bm)
        if vid in SKIP or any(x["id"] == vid for x in vs):
            return
        vs.append(dict(id=vid, kind=kind, kn1=kn1 if kind != "g2" else None, kn2=kn2 if kind != "g1" else None,
                       block_m=int(bm) if kind == "row" else None, src=src))

    if args.variants:
        for spec in args.variants.split(","):
            spec = spec.strip()
            if spec.startswith("g1:"):
                add("g1", kn1=full(G1P, spec[3:]), src="cli")
            elif spec.startswith("g2:"):
                add("g2", kn2=full2(spec[3:]), src="cli")
            elif spec.startswith("row:"):
                bm, a, b = spec[4:].split("|")
                add("row", kn1=full(G1P, a), kn2=full2(b), bm=int(bm), src="cli")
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
    if "trow" in kinds:
        seen = {(kn1_0, kn2_0, int(bm0))}
        for _, r, _ in sorted(rows, key=lambda x: -int(x[1].get("token", 0) or 0)):
            try:
                trip = (r["kernelName1"].strip(), r["kernelName2"].strip(), int(r["block_m"]))
                tok = int(r["token"])
            except (KeyError, ValueError):
                continue
            if trip in seen or f"trow:{tok}" in SKIP:
                continue
            seen.add(trip)
            vs.append(dict(id=f"trow:{tok}", kind="trow", tok=tok, kn1=None, kn2=None, block_m=None,
                           src=f"bucket {tok} row: bm {trip[2]} {trip[0]} {trip[1]}"))
    if "row" in kinds:
        for _, r, _ in rows:
            try:
                add("row", kn1=r["kernelName1"].strip(), kn2=r["kernelName2"].strip(), bm=int(r["block_m"]),
                    src=f"csv token {r.get('token')}")
            except (KeyError, ValueError):
                pass
    return vs


def alt_kn2(bm):
    """GEMM2 partners to retry a GEMM1 variant with when it fails next to the default GEMM2 (intermediate format)."""
    return [G2L + f"t{min(64, bm)}x256x128_atomic_nt_sbm{bm}", G2N + f"t{bm}x128x128_atomic"]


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


def kshort(names, k=110):
    """compact launched-kernel list: unique names in order, each cut at the first '(' / 70 chars."""
    seen = []
    for n in names:
        n = n.split("(")[0][:70]
        if n not in seen:
            seen.append(n)
    return short(" + ".join(seen), k)


def med(x):
    return statistics.median(x) if x else None


def pct(x, p):
    if not x:
        return None
    s = sorted(x)
    return s[min(len(s) - 1, max(0, int(round(p * (len(s) - 1)))))]


def run_M(M, csvinfo):
    _, rows, names = csvinfo
    pad = getattr(fm, "get_padded_M", None)
    bucket = pad(M) if pad else None
    P(f"== M {M} (aiter bucket {bucket})")
    q, s, tw, tid, nact = make_inputs(M)
    g1_bytes, g2_bytes = nact * G1_BYTES_PER_EXPERT, nact * G2_BYTES_PER_EXPERT

    def call():
        return moe(q, s, tw, tid)

    VS = {}

    def setv(vid):
        ST["v"] = VS[vid]

    base = dict(id="default", kind="base", kn1=None, kn2=None, block_m=None, src="aiter")
    VS["default"] = base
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
    DEF.update(kn1=inf.get("kn1"), kn2=inf.get("kn2"), block_m=inf.get("block_m"))
    if DEF["block_m"] is None and tile(DEF["kn1"]):
        DEF["block_m"] = tile(DEF["kn1"])[0]
    P(f"  default row: block_m {DEF['block_m']} kn1 {DEF['kn1']} kn2 {DEF['kn2']} (metadata {inf.get('type')}, "
      f"first call {time.time() - t0:.1f}s, run-to-run maxrel {noise[0]:.1e} l2rel {noise[1]:.1e}); "
      f"tuned {SHAPE_CSV} row for bucket: {'yes' if bucket in SHAPE_ROWS else 'NO'}")
    a, k = G2S_ARGS.get("default", ((), {}))
    P(f"  get_2stage_cfgs key: args {a!r} kwargs {k!r}")
    for nm in ("stage1", "stage2"):
        c = CAP.get(("default", nm))
        P(f"  captured {nm}: " + (f"fn {short(repr(getattr(c[0], 'func', c[0])), 90)} kw {sorted(c[2])[:24]}; "
                                  f"zeroed-before-call {[tuple(t.shape) for t in c[3]]}" if c else "MISSING"))
    if not (CAP.get(("default", "stage1")) and CAP.get(("default", "stage2"))):
        P("  ERROR: stage calls not captured; cannot time GEMMs alone at this M")
        return

    def stage_fn(vid, nm):
        if nm == "e2e":
            return (lambda: (setv(vid), call())), []
        fn, ca, ck, zl = CAP[(vid, nm)]
        return (lambda: fn(*ca, **ck)), zl

    # ---- per-variant: build (compile), capture, correctness, launched kernels per stage ----
    res = {}

    def check(v, quiet=False):
        VS[v["id"]] = v
        ST["v"] = v
        P(f"TRY {M} {v['id']}")
        t0 = time.time()
        try:
            ST["cap"] = True
            out = call().clone()
            torch.cuda.synchronize()
            ST["cap"] = False
            tc = time.time() - t0
            for _ in range(args.warm):
                call()
            torch.cuda.synchronize()
            seq = [stage_fn(v["id"], "stage1"), stage_fn(v["id"], "stage2"), stage_fn(v["id"], "e2e")]
            rr, ok = run_seq(seq)
        except Exception as exc:  # noqa: BLE001
            ST["cap"] = False
            torch.cuda.synchronize()
            for nm in ("stage1", "stage2"):
                CAP.pop((v["id"], nm), None)
            return f"{'NOT APPLIED' if isinstance(exc, NotApplied) else 'FAILED'}: {type(exc).__name__}: " \
                   f"{str(exc)[:220]}"
        mr, l2 = rel(out, ref)
        r = dict(v=v, maxrel=mr, l2=l2, nan=bool(torch.isnan(out).any()), compile_s=tc,
                 k1=rr[0][3], k2=rr[1][3], ke=rr[2][3], d1=rr[0][2], d2=rr[1][2], de=rr[2][2],
                 info=INFO.get(v["id"], {}), t={})
        res[v["id"]] = r
        return r

    r0 = check(base)
    if isinstance(r0, str):
        P(f"  default FAILED in the check phase: {r0}")
        return
    P(f"  default launched kernels: stage1 [{kshort(r0['k1'], 400)}] {r0['d1']} us | stage2 [{kshort(r0['k2'], 400)}]"
      f" {r0['d2']} us | whole call {r0['de']} us: {kshort(r0['ke'], 600)}")

    def show(r):
        v = r["v"]
        b = res["default"]
        samek = {"g1": r["k1"] == b["k1"], "g2": r["k2"] == b["k2"],
                 "row": r["k1"] == b["k1"] and r["k2"] == b["k2"],
                 "trow": r["k1"] == b["k1"] and r["k2"] == b["k2"]}.get(v["kind"], False)
        same_bad = v["kind"] == "ctl" and (r["k1"] != b["k1"] or r["k2"] != b["k2"])
        r["samek"] = samek
        flag = (" NaN!" if r["nan"] else "") + (" BAD" if r["maxrel"] > args.tol else "") + (" SAMEK" if samek else "") \
            + (" CTL-KERNELS-DIFFER!" if same_bad else "")
        if v["kind"] == "trow":
            ks = f"bm {r['info'].get('block_m')} {short(r['info'].get('kn1'), 70)} | {short(r['info'].get('kn2'), 70)} || "
        else:
            ks = ""
        ks += kshort(r["k1"], 60) + " | " + kshort(r["k2"], 60) if v["kind"] in ("row", "ctl", "trow") else \
            kshort(r["k1"] if v["kind"] == "g1" else r["k2"], 110)
        P(f"  {v['id']:70s} ok first call {r['compile_s']:5.1f}s  dev s1 {r['d1'] or 0:6.1f} s2 {r['d2'] or 0:6.1f} "
          f"call {r['de'] or 0:6.1f} us  maxrel {r['maxrel']:.1e} l2rel {r['l2']:.1e}{flag}  [{r['info'].get('route')}]"
          f" {ks}")
        return same_bad

    vs = build_variants(names, rows)
    P(f"  {len(vs)} variants: g1 {sum(v['kind'] == 'g1' for v in vs)}, g2 {sum(v['kind'] == 'g2' for v in vs)}, "
      f"row {sum(v['kind'] == 'row' for v in vs)} (+ ctl)")
    for v in vs:
        r = check(v)
        if isinstance(r, str) and v["kind"] == "g1":   # retry with a GEMM2 that takes the other intermediate format
            for k2 in alt_kn2(DEF["block_m"]):
                if k2 == DEF["kn2"]:
                    continue
                v2 = dict(v, id=v["id"] + "+" + k2.replace(G2L, "L:").replace(G2N, "N:"), kn2=k2,
                          src=v["src"] + f" (default GEMM2 failed: {r[:80]})")
                r2 = check(v2)
                if not isinstance(r2, str):
                    r = r2
                    break
        if isinstance(r, str):
            P(f"  {v['id']:70s} {r}")
            if v["kind"] == "ctl" and ST["route"] == "cfg":
                P("  WARNING: control failed through config_file -> switching to the partial-keyword route "
                  "(block_m changes and format-changing variants will be NOT APPLIED / FAILED)")
                ST["route"] = "partial"
                MDS.clear()
                r = check(v)
                if isinstance(r, str):
                    P(f"  ctl {r}")
                    continue
            else:
                continue
        if show(r) and ST["route"] == "cfg":
            P("  WARNING: the control (default row via config_file) launches different kernels than aiter's default")

    # ---- paired timing (ABAB), device time per stage ----
    rng = random.Random(args.seed + M)

    def paired(stage, vids, reps):
        vids = [x for x in vids if x != "default" and (stage == "e2e" or (x, stage) in CAP)]
        if not vids:
            return
        dd = []
        for rep in range(reps):
            order = vids[:]
            rng.shuffle(order)
            seq, tags = [], []
            for x in order:
                pair = ("default", x) if (rep + len(tags) // 2) % 2 == 0 else (x, "default")
                for y in pair:
                    seq.append(stage_fn(y, stage))
                    tags.append(y)
            try:
                out, ok = run_seq(seq)
            except Exception as exc:  # noqa: BLE001
                P(f"  timing {stage} rep {rep} FAILED: {type(exc).__name__}: {str(exc)[:200]}")
                continue
            if not ok:
                P(f"  WARNING timing {stage} rep {rep}: marker segmentation failed; device times unavailable")
            for j in range(0, len(seq), 2):
                (ta, tb), (oa, ob) = (tags[j], tags[j + 1]), (out[j], out[j + 1])
                d, x = (oa, ob) if ta == "default" else (ob, oa)
                vx = tb if ta == "default" else ta
                rec = res[vx]["t"].setdefault(stage, dict(dev=[], ev=[], host=[], rdev=[], rev=[]))
                rec["ev"].append(x[0])
                rec["host"].append(x[1])
                rec["rev"].append(x[0] / d[0])
                if x[2] and d[2]:
                    rec["dev"].append(x[2])
                    rec["rdev"].append(x[2] / d[2])
                rd = res["default"]["t"].setdefault(stage, dict(dev=[], ev=[], host=[], rdev=[], rev=[]))
                rd["ev"].append(d[0])
                rd["host"].append(d[1])
                if d[2]:
                    rd["dev"].append(d[2])

    def S(r, stage):
        """(primary us, speedup vs paired default, metric) for one stage."""
        t = r["t"].get(stage)
        if not t:
            return None, None, "-"
        if t["dev"]:
            return med(t["dev"]), 1.0 / med(t["rdev"]) if t["rdev"] else 1.0, "dev"
        return med(t["ev"]), 1.0 / med(t["rev"]) if t["rev"] else 1.0, "ev"

    def time_set(vids):
        g1v = [x for x in vids if res[x]["v"]["kind"] in ("g1", "row", "ctl", "combo", "trow")]
        g2v = [x for x in vids if res[x]["v"]["kind"] in ("g2", "row", "ctl", "combo", "trow")]
        paired("stage1", g1v, args.reps)
        paired("stage2", g2v, args.reps)
        if not args.no_e2e:
            paired("e2e", vids, max(4, args.reps // 2))

    def eligible(r):
        return not (r["nan"] or r["maxrel"] > args.tol or r.get("samek") or r["v"]["kind"] in ("ctl", "base"))

    ids = [x for x in res if x != "default"]
    t_start = time.time()
    P(f"TRY {M} __timing__")  # a crash from here on is not attributable to one variant
    time_set(ids)
    P(f"  paired timing done in {time.time() - t_start:.0f}s")

    # ---- combos: best GEMM1 x best GEMM2 as whole rows ----
    def floor(stage):
        c = res.get("ctl")
        sp = S(c, stage)[1] if c else None
        return abs(sp - 1.0) if sp else 0.0

    def ranked(kind, stage):
        c = [r for r in res.values() if r["v"]["kind"] == kind and eligible(r) and S(r, stage)[1]]
        return sorted(c, key=lambda r: -S(r, stage)[1])

    top1 = [r for r in ranked("g1", "stage1") if S(r, "stage1")[1] > 1.0][:args.top]
    top2 = [r for r in ranked("g2", "stage2") if S(r, "stage2")[1] > 1.0][:args.top]
    combos = []
    for r1 in top1:
        for r2 in top2:
            kn1 = r1["info"]["kn1"]
            kn2 = r2["info"]["kn2"]
            vid = vid_of("combo", kn1, kn2, DEF["block_m"])
            if vid in res or vid in SKIP:
                continue
            combos.append(dict(id=vid, kind="combo", kn1=kn1, kn2=kn2, block_m=DEF["block_m"],
                               src=f"{r1['v']['id']} x {r2['v']['id']}"))
    if combos:
        P(f"  {len(combos)} combos of the top {len(top1)} GEMM1 x top {len(top2)} GEMM2 variants")
        cids = []
        for v in combos:
            r = check(v)
            if isinstance(r, str):
                P(f"  {v['id']:70s} {r}")
                continue
            show(r)
            cids.append(v["id"])
        if cids:
            time_set(cids + ["ctl"] if "ctl" in res else cids)

    # ---- report ----
    b = res["default"]

    def bw(nbytes, us):
        return f"{nbytes / us / 1e6:5.2f}" if us else "  -  "

    for stage in ("stage1", "stage2", "e2e"):
        t = b["t"].get(stage)
        if t:
            src = t["dev"] or t["ev"]
            P(f"  default {stage}: {'device' if t['dev'] else 'event'} median {med(src):.1f} us, p10 {pct(src, .1):.1f}"
              f" p90 {pct(src, .9):.1f} (n {len(src)}); event median {med(t['ev']):.1f} us; host launch median "
              f"{med(t['host']):.0f} us{' (> GPU sleep: event times include launch gaps)' if HAVE_SLEEP and med(t['host']) > args.sleep_ms * 1e3 * 0.8 else ''};"
              f" control speedup {S(res['ctl'], stage)[1] if 'ctl' in res and S(res['ctl'], stage)[1] else float('nan'):.3f}")
    hdr = (f"  {'variant':74s} {'us':>7s} {'TB/s':>5s} {'spd':>6s} {'ev_us':>7s} {'host':>6s} {'call_us':>7s} "
           f"{'cspd':>6s} {'maxrel':>8s}  flags / launched kernels")
    for kind, stage, nbytes, title in (("g1", "stage1", g1_bytes, "GEMM1 alone"), ("g2", "stage2", g2_bytes, "GEMM2 alone"),
                                       ("row", None, g1_bytes + g2_bytes, "whole rows (GEMM1+GEMM2)"),
                                       ("combo", None, g1_bytes + g2_bytes, "combos (GEMM1+GEMM2)"),
                                       ("trow", None, g1_bytes + g2_bytes,
                                        "other buckets' tuned rows via token remap (GEMM1+GEMM2)")):
        rs = [r for r in res.values() if r["v"]["kind"] in (kind, "base", "ctl") and r.get("t")]
        if not any(r["v"]["kind"] == kind for r in rs):
            continue
        P(f"  -- M {M} {title}: device us = profiler kernel time of the stage call (paired median), spd = 1/median("
          f"variant/default) over ABAB pairs, ev/host = eager event / host launch us, call = whole fused_moe device us")
        P(hdr)
        lines = []
        for r in rs:
            if stage:
                us, sp, m = S(r, stage)
                t = r["t"].get(stage, {})
                evm, hm = med(t.get("ev", [])), med(t.get("host", []))
            else:
                u1, s1, _ = S(r, "stage1")
                u2, s2, _ = S(r, "stage2")
                us = (u1 or 0) + (u2 or 0) or None
                bu1, _, _ = S(b, "stage1")
                bu2, _, _ = S(b, "stage2")
                sp = ((bu1 or 0) + (bu2 or 0)) / ((bu1 or 0) / s1 + (bu2 or 0) / s2) if s1 and s2 and r is not b \
                    else (1.0 if r is b else None)
                evm = hm = None
                m = "dev"
            ue, se, _ = S(r, "e2e")
            if r is b:
                sp, se = 1.0, 1.0
            flags = ("NaN! " if r["nan"] else "") + ("BAD " if r["maxrel"] > args.tol else "") + \
                ("SAMEK " if r.get("samek") else "") + ("" if m == "dev" else "(event time) ")
            ks = kshort((r["k1"] if stage == "stage1" else r["k2"]) if stage else r["k1"] + r["k2"], 120)
            lines.append((-(sp or 0), f"  {r['v']['id']:74s} {us or 0:7.1f} {bw(nbytes, us)} {sp or 0:6.3f} "
                                      f"{evm or 0:7.1f} {hm or 0:6.0f} {ue or 0:7.1f} {se or 0:6.3f} {r['maxrel']:8.1e}  "
                                      f"{flags}{ks}"))
        for _, ln in sorted(lines):
            P(ln)

    def best(kinds, stage):
        c = [r for r in res.values() if r["v"]["kind"] in kinds and eligible(r)]
        if stage:
            c = [(S(r, stage)[1], r) for r in c if S(r, stage)[1]]
        else:
            out = []
            for r in c:
                u1, s1, _ = S(r, "stage1")
                u2, s2, _ = S(r, "stage2")
                bu1, bu2 = S(b, "stage1")[0] or 0, S(b, "stage2")[0] or 0
                if s1 and s2:
                    out.append(((bu1 + bu2) / (bu1 / s1 + bu2 / s2), r))
            c = out
        return max(c, key=lambda x: x[0]) if c else (None, None)

    def desc(sp, r, stage, nbytes):
        if r is None:
            return "none"
        fl = floor(stage) if stage else max(floor("stage1"), floor("stage2"))
        sig = "" if sp > 1 + max(0.01, 2 * fl) else " (within noise)"
        if stage:
            us = S(r, stage)[0]
        else:
            us = (S(r, "stage1")[0] or 0) + (S(r, "stage2")[0] or 0)
        e = S(r, "e2e")[1]
        return f"{r['v']['id']} {us:.1f}us {bw(nbytes, us).strip()}TB/s x{sp:.3f}{sig} call x{e or 0:.3f} " \
               f"maxrel {r['maxrel']:.1e}"

    s1b, r1b = best(("g1",), "stage1")
    s2b, r2b = best(("g2",), "stage2")
    srb, rrb = best(("row", "combo"), None)
    stb, rtb = best(("trow",), None)
    u1, u2 = S(b, "stage1")[0] or 0, S(b, "stage2")[0] or 0
    P(f"SUMMARY M={M} bucket={bucket} route={ST['route']} default[bm {DEF['block_m']} | {short(DEF['kn1'], 60)} | "
      f"{short(DEF['kn2'], 70)}] GEMM1 {u1:.1f}us {bw(g1_bytes, u1).strip()}TB/s GEMM2 {u2:.1f}us "
      f"{bw(g2_bytes, u2).strip()}TB/s noise(ctl) s1 {floor('stage1'):.3f} s2 {floor('stage2'):.3f} call "
      f"{floor('e2e'):.3f} || best GEMM1: {desc(s1b, r1b, 'stage1', g1_bytes)} || best GEMM2: "
      f"{desc(s2b, r2b, 'stage2', g2_bytes)} || best row/combo: {desc(srb, rrb, None, g1_bytes + g2_bytes)} "
      f"|| best other-bucket row: {desc(stb, rtb, None, g1_bytes + g2_bytes)}"
      + (f" [{rtb['v']['src']}]" if rtb else ""))
    CAP.clear()
    MDS.clear()
    INFO.clear()
    torch.cuda.empty_cache()


csvinfo = csv_rows()
for p, r, fields in csvinfo[1]:
    if os.path.basename(p) == SHAPE_CSV:
        try:
            SHAPE_ROWS.setdefault(int(r["token"]), (fields, r))
        except (KeyError, ValueError):
            pass
P(f"{SHAPE_CSV} rows usable as config_file templates: {sorted(SHAPE_ROWS)}")
lits, _ = source_literals()
for n in lits:
    csvinfo[2]["g1" if "moe1" in n else "g2"].add(n)
P(f"candidate names shipped by aiter (CSV + source literals): {len(csvinfo[2]['g1'])} gemm1, {len(csvinfo[2]['g2'])} gemm2")
for M in [int(t) for t in args.tokens.split(",") if t]:
    run_M(M, csvinfo)
P("DONE")
