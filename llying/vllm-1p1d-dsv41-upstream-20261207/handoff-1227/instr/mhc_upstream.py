"""Upstream aiter HIP Mega-MHC (gfx950, H=5120) as a runtime JIT module next to the image's (12-06, crusoe;
analysis/mhc-upstream-backport.zh-CN.md, option #3 of analysis/mhc-speedup.zh-CN.md).

What. The engine image ships aiter 0.1.29, whose `module_mega_mhc_stream_h5120` predates (merge commits on ROCm/aiter main):
  #7818 d83d0110  large-M: ping-pong LDS post tiles, collapse columns kept in registers, split tail for any ragged T
                  (16k post 361.6 -> 335.5 us, -7.2%); scalar no-post split-tail collapse
  #8402 427ae504  builtin vector element types (compile-only; reverted to the image's form, see the vendor patch)
  #8694 930e954b  fixes the gfx950 packed-FP32 op_sel hazard: a `v_pk_fma_f32 ... op_sel:[0,1,0]` reads 0 for src1 in
                  lanes 48..63 while another wave on the same SIMD runs MFMA -> the collapse x1 = sum_j pre_j R'_j of
                  large_tiles / distributed_tiles drops a stream term on rows 12..15 of a 16-row group (wrong layer
                  input, silently). Every collapse now uses scalar FMAs. Also post192 (T 129..256), mid768 (T 513..768),
                  shorter split-K finish (non-finishers compute rstd themselves, bitwise-identical).
  #8663 ed2e3632  mid256 finisher publishes from wave 4 while waves 4-7 normalize.
  #8840 ca48ac13  small_m launch for post + pre calls of 9..128 rows (one WG per token row), bit-exact vs small.
P and D both run aux-stream GEMMs (MFMA) concurrently with Mega-MHC, so the hazard applies to us.

How. instr/vendor/mega-mhc-upstream/ holds upstream csrc/kernels/mega_mhc.cu at ca48ac13 with two local edits
(vpd-local.patch: the gfx1250 host dispatch compiled out exactly like the image build; #8402's __bf16 vector cast made a
switch, VPD_MHC_PK_BF16X2, default the image's unsigned-short form) and the (unchanged) pybind file. It is built with the
image's own aiter JIT (aiter.jit.core.build_module, the optCompilerConfig recipe of module_mega_mhc_stream_h5120:
-DMHC_HIDDEN=5120, OPUS_FP32_to_BF16_DEFAULT, -gline-tables-only, AITER_MHC_GFX1250=0) into a NEW module name
`module_vpd_mega_mhc_up_h5120` (never clashes with the prebuilt one), or loaded from <vendor>/prebuilt/ (written by
scripts/mhc_upstream_test.sh after it PASSes on this image; stamp = sources + flags + image headers + aiter / torch / HIP).
`aiter.ops.mega_mhc.mega_mhc` is replaced (import hook) by a wrapper; vLLM calls it through
rocm_aiter_ops._mega_mhc_seam (mhc_mega_post_pre_delayed_rms_norm[_mxfp8]: every post seam, Engram / layer-0 no-post,
bf16 and MXFP8 out, P and D, the aux-stream overlap gates) and mega_mhc_prepare_stream (scratch warm-up), all with
`from aiter.ops.mega_mhc import mega_mhc` at call time. The wrapper runs the upstream kernel when: residual (T, 4, 5120)
bf16 on gfx950 with >= 256 CUs and no CU mask, Sinkhorn 20, w_preshuffle_bf16, no explicit workspace, no res_preshuffle,
not inside torch.compile tracing. Variant choice = upstream gfx950 rules (post192, mid768, small_m, tail for any ragged
T > 4096, else as the image: mid1024 / mid2048 / large ...). Anything else -> the stock function.
Scratch: a private aiter _Scratch (per device / stream, same growth / capture rules), sized to max(upstream need, stock
need), and the stock scratch is grown alongside outside capture, so a fallback to stock never needs an allocation that
the stock path alone would not have made during warm-up.
Fallback: build / load error -> stock for the whole process (one log line); an exception from an upstream call (argument
check, AITER_CHECK, launch error) -> that call and the rest of the process use the stock function. Per-rank decision, no
collectives. A GPU fault inside the kernel cannot be caught (the unit test covers every shape class first).

Numerics: upstream PRs state outputs unchanged except the hazard fix (which restores the correct value) -- expected
bit-identical to stock on a quiet GPU; scripts/mhc_upstream_test.sh measures it against fp64 and stock. GATE=1 anyway.

Env: VPD_MHC_UPSTREAM=1 (on), VPD_MHC_UPSTREAM_DIR (vendor dir; else /opt/vpd/mega-mhc-upstream, else the w/ path),
VPD_MHC_UPSTREAM_JIT (1: build in the container when no matching prebuilt .so; 0: stock instead), VPD_MHC_UPSTREAM_LOG
(first-use lines per variant, default 24). Loaded through mhc_upstream.pth.
"""

import hashlib
import json
import os
import sys
import threading
import time

_ON = os.environ.get("VPD_MHC_UPSTREAM") == "1"
_JIT = os.environ.get("VPD_MHC_UPSTREAM_JIT", "1") == "1"
_LOG_MAX = int(os.environ.get("VPD_MHC_UPSTREAM_LOG", "24"))
_TARGET = "aiter.ops.mega_mhc"
_W_VENDOR = "/shared_nfs/liyingli/vllm-pd-dpsk/w-up/instr/vendor/mega-mhc-upstream"
_VENDORS = [p for p in (os.environ.get("VPD_MHC_UPSTREAM_DIR"), "/opt/vpd/mega-mhc-upstream", _W_VENDOR) if p]
UPSTREAM = "ROCm/aiter ca48ac131a (#7818 #8402 #8694 #8663 #8840)"
HIDDEN = 5120
MD_NAME = f"module_vpd_mega_mhc_up_h{HIDDEN}"
SRCS = ("csrc/pybind/mega_mhc_pybind.cu", "csrc/kernels/mega_mhc.cu")
_HEADERS = ("mega_mhc.h", "aiter_opus_plus.h", "aiter_hip_common.h", "aiter_stream.h", "rocm_ops.hpp", "opus/opus.hpp")

# Variant IDs of the vendored kernel (upstream _STREAM_VARIANTS indices; 0..13 equal the image's).
VARIANT_IDS = {
    "decode4": 0, "decode_small": 1, "decode8": 2, "small16": 3, "small128": 4, "small": 5, "mid256": 6, "mid384": 7,
    "mid512": 8, "mid1024": 9, "mid2048": 10, "large": 11, "tail": 12, "generic": 13, "mid768": 24, "post192": 25,
    "small_m": 26,
}
DISTRIBUTED = frozenset(("decode_small", "decode4", "decode8", "small", "small16", "small128", "mid256", "mid384",
                         "mid512", "mid1024", "mid2048", "mid768", "post192"))
SMALL_M_FROM = frozenset(("small16", "small128", "small"))

_lock = threading.RLock()
_st = {
    "state": "init",  # init -> ready | off
    "why": "",
    "mod": None,
    "op": None,
    "so": None,
    "how": None,
    "up": 0,
    "stock": 0,
    "stock_why": {},
    "seen": set(),
    "logged": 0,
    "dev_ok": {},
    "mirror": {},
}
_scratch = None


def _log(msg):
    sys.stderr.write(f"[mhc_upstream] {msg}\n")
    sys.stderr.flush()


def vendor_dir():
    for p in _VENDORS:
        if all(os.path.isfile(os.path.join(p, s)) for s in SRCS):
            return p
    raise FileNotFoundError(f"no vendored Mega-MHC sources in {_VENDORS}")


def select_variant(tokens):
    """Upstream (ca48ac13) gfx950 selection for H=5120 -> (variant, split)."""
    if tokens == 0:
        return "generic", 1
    if 128 < tokens <= 256:
        return "post192", 16
    if 512 < tokens <= 768:
        return "mid768", 5
    if tokens == 4:
        return "decode4", 32
    if tokens < 4:
        return "decode_small", 32
    if tokens <= 8:
        return "decode8", 32
    if tokens == 16:
        return "small16", 32
    if tokens == 128:
        return "small128", 32
    if tokens <= 128:
        return "small", 32
    for limit, split in ((256, 16), (384, 10), (512, 8), (1024, 4), (2048, 2)):
        if tokens <= limit:
            return f"mid{limit}", split
    if tokens > 4096 and 1 <= (tokens + 15) // 16 % 256 <= 8:
        return "tail", 1
    return "large", 1


def launch_variant(tokens, has_post, has_pre):
    """Variant name the kernel actually runs (small_m is chosen per call)."""
    v, _ = select_variant(tokens)
    if v in SMALL_M_FROM and has_post and has_pre:
        return "small_m"
    return v


# ---------------------------------------------------------------- build / load
def _flags(extra=()):
    return [
        f"-DMHC_HIDDEN={HIDDEN}",
        f"-DOPUS_FP32_to_BF16_DEFAULT={int(os.environ.get('OPUS_FP32_to_BF16_DEFAULT', 5))}",
        "-gline-tables-only",
        "-DAITER_MHC_GFX1250=0",
        *extra,
    ]


def _sha(paths):
    h = hashlib.sha256()
    for p in paths:
        h.update(os.path.basename(p).encode())
        try:
            with open(p, "rb") as f:
                h.update(f.read())
        except OSError:
            h.update(b"<missing>")
    return h.hexdigest()


def env_stamp(vdir=None):
    """What a built .so depends on: vendored sources, flags (minus the bf16x2 retry), image headers, versions, arch."""
    import torch
    from aiter.jit import core
    from aiter.jit.utils.chip_info import get_gfx_runtime

    vdir = vdir or vendor_dir()
    try:
        from importlib.metadata import version

        aiter_ver = version("amd-aiter")
    except Exception:  # noqa: BLE001
        import aiter

        aiter_ver = getattr(aiter, "__version__", "?")
    try:
        hip = str(core.get_hip_version())
    except Exception:  # noqa: BLE001
        hip = "?"
    return {
        "md_name": MD_NAME,
        "upstream": UPSTREAM,
        "src": _sha([os.path.join(vdir, s) for s in SRCS]),
        "flags": " ".join(_flags()),
        "headers": _sha([os.path.join(core.AITER_CSRC_DIR, "include", x) for x in _HEADERS]),
        "aiter": aiter_ver,
        "torch": torch.__version__,
        "hip": hip,
        "arch": get_gfx_runtime(),
    }


def _stamp_ok(so, want):
    try:
        with open(so + ".vpd.json") as f:
            have = json.load(f)
    except (OSError, ValueError):
        return False, "no stamp"
    keys = [k for k in want if have.get(k) != want[k]]
    return (not keys), ("differs in " + ",".join(keys) if keys else "ok")


def build(force=False):
    """JIT-build the vendored module with the image's aiter into aiter's user JIT dir; returns (so path, seconds).
    Serialized across processes by a file lock (P / D DP ranks start together); a rank that finds a matching .so after
    waiting uses it. Retries once with -DVPD_MHC_PK_BF16X2=1 (aiter#8402 form) if the image-form build fails."""
    import fcntl

    from aiter.jit import core

    vdir = vendor_dir()
    srcs = [os.path.join(vdir, s) for s in SRCS]
    jit = core.get_user_jit_dir()
    so = os.path.join(jit, f"{MD_NAME}.so")
    stamp = env_stamp(vdir)
    os.makedirs(os.path.join(jit, "build"), exist_ok=True)
    t0 = time.time()
    with open(os.path.join(jit, "build", f"lock_vpd_{MD_NAME}"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            if not force and os.path.isfile(so) and _stamp_ok(so, stamp)[0]:
                return so, time.time() - t0
            err = None
            for extra in ((), ("-DVPD_MHC_PK_BF16X2=1",)):
                try:
                    core.build_module(
                        MD_NAME, srcs, flags_extra_cc=[], flags_extra_hip=_flags(extra), blob_gen_cmd="",
                        extra_include=[], extra_ldflags=None, verbose=False, is_python_module=True,
                        is_standalone=False, torch_exclude=True, third_party=[], hipify=False)
                    if not os.path.isfile(so):
                        raise FileNotFoundError(so)
                    stamp["build_extra"] = " ".join(extra)
                    stamp["built_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                    tmp = f"{so}.vpd.json.{os.getpid()}"
                    with open(tmp, "w") as f:
                        json.dump(stamp, f, indent=1)
                    os.replace(tmp, so + ".vpd.json")
                    return so, time.time() - t0
                except Exception as e:  # noqa: BLE001
                    err = e
                    _log(f"pid {os.getpid()}: build of {MD_NAME} with {list(extra) or 'default flags'} failed: {e!r}")
            raise RuntimeError(f"build of {MD_NAME} failed") from err
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


def _import_so(so):
    import importlib.util

    from aiter.jit import core

    core_mod = core.get_module("module_aiter_core")  # registers aiter_tensor_t with pybind11
    keys = core._pybind11_abi_keys(MD_NAME, so, getattr(core_mod, "__file__", "") or "")
    if keys is not None:
        raise RuntimeError(f"pybind11 ABI of {so} ({keys[0]}) != module_aiter_core ({keys[1]})")
    if MD_NAME in sys.modules:
        mod = sys.modules[MD_NAME]
    else:
        spec = importlib.util.spec_from_file_location(MD_NAME, so)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.modules[MD_NAME] = mod
    return mod


def load(allow_build=None):
    """Load the module (prebuilt -> JIT cache -> build). Returns a short description; raises on failure."""
    from aiter.jit import core

    allow_build = _JIT if allow_build is None else allow_build
    vdir = vendor_dir()
    want = env_stamp(vdir)
    tried = []
    cands = [(os.path.join(vdir, "prebuilt", f"{MD_NAME}.so"), "prebuilt"),
             (os.path.join(core.get_user_jit_dir(), f"{MD_NAME}.so"), "jit cache")]
    if os.environ.get("VPD_MHC_UPSTREAM_PREFER") == "jit":  # the unit test checks its fresh build
        cands.reverse()
    for so, how in cands:
        if os.path.isfile(so):
            ok, why = _stamp_ok(so, want)
            if ok:
                mod = _import_so(so)
                return mod, so, how
            tried.append(f"{how} {why}")
    if not allow_build:
        raise RuntimeError(f"no matching prebuilt {MD_NAME} ({'; '.join(tried) or 'none found'}) and "
                           f"VPD_MHC_UPSTREAM_JIT=0")
    so, sec = build()
    mod = _import_so(so)
    return mod, so, f"built in {sec:.0f}s" + (f" ({'; '.join(tried)})" if tried else "")


def _ensure():
    if _st["state"] != "init":
        return _st["state"] == "ready"
    with _lock:
        if _st["state"] != "init":
            return _st["state"] == "ready"
        try:
            mod, so, how = load()
            _st["mod"], _st["op"], _st["so"], _st["how"] = mod, mod.mega_mhc_bf16, so, how
            _st["state"] = "ready"
            _log(f"pid {os.getpid()}: upstream Mega-MHC {MD_NAME} ({UPSTREAM}) from {so} [{how}]")
        except Exception as e:  # noqa: BLE001
            _st["state"], _st["why"] = "off", repr(e)
            _log(f"pid {os.getpid()}: upstream Mega-MHC unavailable ({e!r}) -> stock aiter mega_mhc for this process")
    return _st["state"] == "ready"


# ---------------------------------------------------------------- scratch
def _stock_mod():
    return sys.modules[_TARGET]


def _device_ok(device):
    import torch

    idx = device.index if device.index is not None else torch.cuda.current_device()
    ok = _st["dev_ok"].get(idx)
    if ok is None:
        from aiter.jit.utils.chip_info import get_gfx_runtime

        with torch.cuda.device(idx):
            arch = get_gfx_runtime()
        cu = torch.cuda.get_device_properties(idx).multi_processor_count
        masked = any(os.environ.get(n) is not None for n in ("HSA_CU_MASK", "ROC_GLOBAL_CU_MASK"))
        ok = arch == "gfx950" and cu >= 256 and not masked
        _st["dev_ok"][idx] = ok
        if not ok:
            _log(f"pid {os.getpid()}: device {idx} arch {arch} CUs {cu} masked {masked} -> stock Mega-MHC there")
    return ok


def stock_need(tokens):
    """(partials floats, counter words) the image's mega_mhc reserves for this T (gfx950, H=5120, 256 CUs)."""
    v, split = _stock_mod()._select_stream_variant(tokens, HIDDEN)
    blocks = (tokens + 15) // 16
    return split * blocks * 16 * 32, blocks * 32


def _scratch_for(device, tokens):
    """(variant, split, partials, counters) on a private scratch; grows the stock scratch alongside (not in capture)."""
    global _scratch
    import torch

    sm = _stock_mod()
    if _scratch is None:
        _scratch = sm._Scratch()
    variant, split = select_variant(tokens)
    blocks = (tokens + 15) // 16
    distributed = variant in DISTRIBUTED
    if distributed and ((blocks + 7) // 8) * split > 32:
        raise ValueError("distributed split grid exceeds one workgroup per CU")
    words = split * blocks * 16 * 32
    s_words, s_cnt = stock_need(tokens)
    capturing = torch.cuda.is_current_stream_capturing()
    if not capturing:
        key = (device, torch.cuda.current_stream(device).cuda_stream)
        have = _st["mirror"].get(key, (0, 0))
        if s_words > have[0] or s_cnt > have[1]:
            sm._SCRATCH.get(device, s_words, s_cnt)
            _st["mirror"][key] = (max(have[0], s_words), max(have[1], s_cnt))
    storage, generic_counters, distributed_counters = _scratch.get(device, max(words, s_words), max(blocks * 32, s_cnt))
    generic_partials = storage[:words].view(split, blocks, 16, 32)
    if distributed:
        return variant, split, generic_partials.view(-1)[: split * tokens * 32], distributed_counters[: blocks * 32]
    return variant, split, generic_partials, generic_counters[: blocks * 32]


# ---------------------------------------------------------------- the call
def _launch(*args):
    import torch
    from aiter.utility.dtypes import torch_to_aiter_pybind as conv

    raw = getattr(torch._C, "_cuda_getCurrentRawStream", None)
    dev = torch.cuda.current_device()
    stream = raw(dev) if raw is not None else torch.cuda.current_stream(dev).cuda_stream
    _st["mod"]._set_current_hip_stream(stream)
    _st["op"](*[conv(a) if isinstance(a, torch.Tensor) else a for a in args])


def mega_mhc_up(residual, fn, hc_scale, hc_base, rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult_value,
                sinkhorn_repeat, pre_mix, sublayer_out=None, post_layer_mix=None, comb_res_mix=None, norm_weight=None,
                norm_eps=1e-6, *, residual_out=None, out_dtype="bf16", scale_row_major=False):
    """The upstream kernel with the stock wrapper's contract (gfx950, H=5120, Sinkhorn 20); raises instead of falling
    back. Returns (residual_out, post (T,4,1), comb (T,4,4), layer_input | (norm, q, e8m0), next_pre (T,4))."""
    import torch

    if not _ensure():
        raise RuntimeError(f"upstream Mega-MHC unavailable: {_st['why']}")
    sm = _stock_mod()
    req = sm._require_tensor
    if not residual.is_cuda or residual.ndim != 3 or residual.shape[1] != 4 or residual.shape[2] != HIDDEN:
        raise ValueError(f"residual must be a GPU (T, 4, {HIDDEN}) tensor")
    if sinkhorn_repeat != 20 or out_dtype not in ("bf16", "mxfp8"):
        raise ValueError("upstream path: Sinkhorn 20, bf16 / mxfp8 out only")
    t, _, h = residual.shape
    device = residual.device
    req(residual, "residual", (t, 4, h), torch.bfloat16, device)
    req(fn, "fn", (h // 32, 4, 3, 4, 16, 4), torch.int32, device)
    req(hc_scale, "hc_scale", (3,), torch.float32, device)
    req(hc_base, "hc_base", (24,), torch.float32, device)
    req(norm_weight, "norm_weight", (h,), torch.bfloat16, device)
    if pre_mix is not None:
        req(pre_mix, "pre_mix", (t, 4), torch.float32, device)
    has_post = sublayer_out is not None
    if has_post:
        req(sublayer_out, "sublayer_out", (t, h), torch.bfloat16, device)
        if post_layer_mix is None or post_layer_mix.shape not in ((t, 4), (t, 4, 1)):
            raise ValueError("post_layer_mix must be (T, 4) or (T, 4, 1)")
        req(post_layer_mix, "post_layer_mix", post_layer_mix.shape, torch.float32, device)
        req(comb_res_mix, "comb_res_mix", (t, 4, 4), torch.float32, device)
        if residual_out is None:
            residual_out = torch.empty_like(residual)
        req(residual_out, "residual_out", residual.shape, torch.bfloat16, device)
        if t and residual_out.untyped_storage().data_ptr() == residual.untyped_storage().data_ptr():
            raise ValueError("residual_out must not share storage with residual")
    else:
        if residual_out is not None or post_layer_mix is not None or comb_res_mix is not None:
            raise ValueError("no_post requires residual_out/post_layer_mix/comb_res_mix=None")
        residual_out = residual
    with torch.cuda.device(device):
        variant, split, partials, counters = _scratch_for(device, t)
        post_out = torch.empty((t, 4, 1), device=device, dtype=torch.float32)
        comb_out = torch.empty((t, 4, 4), device=device, dtype=torch.float32)
        norm = torch.empty((t, h), device=device, dtype=torch.bfloat16)
        next_pre = torch.empty((t, 4), device=device, dtype=torch.float32)
        dummy = hc_base
        quant_out, quant_scale = dummy, dummy
        layer_input = norm
        if out_dtype == "mxfp8":
            quant_out = torch.empty((t, h), device=device, dtype=torch.float8_e4m3fn)
            quant_scale = torch.empty((t, h // 32), device=device, dtype=torch.uint8)  # gfx950: row-major
            layer_input = (norm, quant_out, quant_scale)
        run = "small_m" if (variant in SMALL_M_FROM and has_post and pre_mix is not None) else variant
        _launch(residual_out, post_out, comb_out, norm, quant_out, quant_scale, next_pre, residual, fn, hc_scale,
                hc_base, pre_mix if pre_mix is not None else dummy, sublayer_out if has_post else residual,
                post_layer_mix if has_post else dummy, comb_res_mix if has_post else dummy, norm_weight, partials,
                counters, float(rms_eps), float(hc_pre_eps), float(hc_sinkhorn_eps), float(hc_post_mult_value),
                float(norm_eps), int(sinkhorn_repeat), int(split), bool(has_post), pre_mix is None,
                VARIANT_IDS[run], out_dtype == "mxfp8", False, bool(scale_row_major))
    sig = (run, has_post, out_dtype, pre_mix is None)
    if sig not in _st["seen"]:
        _st["seen"].add(sig)
        if _st["logged"] < _LOG_MAX:
            _st["logged"] += 1
            _log(f"pid {os.getpid()}: first upstream call variant={run} (id {VARIANT_IDS[run]}, split {split}) T={t} "
                 f"post={int(has_post)} out={out_dtype} pre={'identity' if pre_mix is None else 'carried'} "
                 f"stream={torch.cuda.current_stream(device).cuda_stream:#x}")
    return residual_out, post_out, comb_out, layer_input, next_pre


def _why_stock(residual, sinkhorn_repeat, workspace, w_preshuffle_bf16, out_dtype, res_preshuffle):
    import torch

    if _st["state"] == "off":
        return "off"
    if workspace is not None:
        return "workspace"
    if res_preshuffle or not w_preshuffle_bf16:
        return "layout"
    if sinkhorn_repeat != 20 or out_dtype not in ("bf16", "mxfp8"):
        return "args"
    if not isinstance(residual, torch.Tensor) or not residual.is_cuda or residual.ndim != 3 \
            or residual.shape[1] != 4 or residual.shape[2] != HIDDEN or residual.dtype != torch.bfloat16:
        return "shape"
    if torch.compiler.is_compiling():
        return "compiling"
    if not _device_ok(residual.device):
        return "device"
    return None


def _patch(m):
    import functools

    orig = m.mega_mhc
    if getattr(orig, "_vpd_mhc_up", False):
        return

    @functools.wraps(orig)
    def mega_mhc(residual, fn, hc_scale, hc_base, rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult_value,
                 sinkhorn_repeat, pre_mix, sublayer_out=None, post_layer_mix=None, comb_res_mix=None, norm_weight=None,
                 norm_eps=1e-6, *, residual_out=None, workspace=None, w_preshuffle_bf16=False, out_dtype="bf16",
                 res_preshuffle=False, scale_row_major=False):
        why = _why_stock(residual, sinkhorn_repeat, workspace, w_preshuffle_bf16, out_dtype, res_preshuffle)
        if why is None and _ensure():
            try:
                r = mega_mhc_up(residual, fn, hc_scale, hc_base, rms_eps, hc_pre_eps, hc_sinkhorn_eps,
                                hc_post_mult_value, sinkhorn_repeat, pre_mix, sublayer_out, post_layer_mix,
                                comb_res_mix, norm_weight, norm_eps, residual_out=residual_out, out_dtype=out_dtype,
                                scale_row_major=scale_row_major)
                _st["up"] += 1
                return r
            except Exception as e:  # noqa: BLE001
                with _lock:
                    _st["state"], _st["why"] = "off", repr(e)
                _log(f"pid {os.getpid()}: upstream Mega-MHC call failed on residual {tuple(residual.shape)} "
                     f"out={out_dtype} post={int(sublayer_out is not None)} ({e!r}) -> stock for this call and the "
                     f"rest of the process ({_st['up']} upstream calls before)")
                why = "failed"
        elif why is None:
            why = "off"
        _st["stock"] += 1
        _st["stock_why"][why] = _st["stock_why"].get(why, 0) + 1
        return orig(residual, fn, hc_scale, hc_base, rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult_value,
                    sinkhorn_repeat, pre_mix, sublayer_out, post_layer_mix, comb_res_mix, norm_weight, norm_eps,
                    residual_out=residual_out, workspace=workspace, w_preshuffle_bf16=w_preshuffle_bf16,
                    out_dtype=out_dtype, res_preshuffle=res_preshuffle, scale_row_major=scale_row_major)

    mega_mhc._vpd_mhc_up = True
    mega_mhc._vpd_stock = orig
    mega_mhc._vpd_stats = _st
    m.mega_mhc = mega_mhc
    _log(f"pid {os.getpid()}: patched {_TARGET}.mega_mhc -> {MD_NAME} for H={HIDDEN} on gfx950 (module loads on the "
         f"first call; JIT build allowed: {int(_JIT)})")

    import atexit

    def _summary():
        if _st["up"] or _st["stock"]:
            _log(f"pid {os.getpid()}: {_st['up']} upstream calls, {_st['stock']} stock calls {_st['stock_why']} "
                 f"state={_st['state']}")

    atexit.register(_summary)


def stock_mega_mhc():
    """The image's aiter mega_mhc, whether or not the patch is installed."""
    f = _stock_mod().mega_mhc
    return getattr(f, "_vpd_stock", f)


def stats():
    return {k: (v if not isinstance(v, set) else sorted(v)) for k, v in _st.items() if k not in ("mod", "op")}


def install():
    """Patch now if aiter.ops.mega_mhc is loaded, else on its import."""
    if _TARGET in sys.modules:
        _patch(sys.modules[_TARGET])
        return
    import importlib.abc

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != _TARGET:
                return None
            for finder in sys.meta_path:
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(fullname, path, target)
                if spec is not None:
                    break
            else:
                return None
            loader = spec.loader
            orig_exec_module = loader.exec_module

            def exec_module(module):
                orig_exec_module(module)
                try:
                    _patch(module)
                except Exception as e:  # noqa: BLE001
                    _log(f"patch of {fullname} failed: {e!r}")

            loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())


if _ON:
    install()
