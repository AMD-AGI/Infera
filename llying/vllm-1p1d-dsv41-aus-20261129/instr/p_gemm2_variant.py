"""Force a different FlyDSL a4w4 MoE stage-2 (gemm2) kernel variant for DeepSeek-V4.1 prefill (aiter fused_moe).

aiter picks the prefill MoE kernels from its tuned CSV (configs/model_configs/dsv41_fp4_tuned_fmoe.csv): for the
16384 and 32768 token buckets (any M in 8193..131071 rows) the stage-2 kernel is
flydsl_moe2_layout_afp4_wfp4_bf16_t128x128x128_atomic_sbm128 (GPU kernel
gemm2_a4w4_port_hmax8192_imax1152_bm128_bn128_bk128_atomic_bhoist_apf_spart4x2_bf16lds_v2_biasabi7).
scripts/gemm2_variant_bench.py (11-30, MI355X, hidden 5120 / inter 1152 / 384 experts / top-6) measured
t64x256x128_atomic_sbm128_sp201 (BM64 x BN256 tiles on the same 128-row sort blocks, spatial partition 2x1 instead
of the default 4x2) about 4-6% faster at 32k and 20k tokens, same atomic bf16 epilog.

This wraps aiter.fused_moe._make_mxfp4_metadata (turns the tuned row into the stage1/stage2 partials; called once
per shape bucket, results are lru-cached) and replaces the stage-2 kernel name. gemm1, block_m (sorting) and every
other row are untouched.

VPD_P_GEMM2_VARIANT: unset/0 -> off. 1 -> default mapping below. Otherwise a comma list of FROM=TO kernelName2
suffixes (after 'flydsl_moe2_layout_afp4_wfp4_bf16_'), e.g. t128x128x128_atomic_sbm128=t64x256x128_atomic_sbm128_sp201.
Loaded through p_gemm2_variant.pth.
"""

import os
import sys

_ENV = os.environ.get("VPD_P_GEMM2_VARIANT", "0").strip()
_ON = _ENV not in ("", "0")
_TARGET = "aiter.fused_moe"
_PREFIX = "flydsl_moe2_layout_afp4_wfp4_bf16_"
_DEFAULT = {"t128x128x128_atomic_sbm128": "t64x256x128_atomic_sbm128_sp201"}


def _mapping():
    if _ENV == "1":
        pairs = _DEFAULT
    else:
        pairs = dict(kv.split("=", 1) for kv in _ENV.split(",") if "=" in kv)
    return {_PREFIX + a.strip(): _PREFIX + b.strip() for a, b in pairs.items()}


def _patch(m):
    mapping = _mapping()
    orig = m._make_mxfp4_metadata
    if getattr(orig, "_p_gemm2_variant", False):
        return
    logged = set()

    def _make_mxfp4_metadata(kernel_name1, kernel_name2, *args, **kwargs):
        new = mapping.get(kernel_name2)
        if new is not None:
            if kernel_name2 not in logged:
                logged.add(kernel_name2)
                sys.stderr.write(f"[p_gemm2_variant] pid {os.getpid()}: stage2 {kernel_name2} -> {new} "
                                 f"(stage1 {kernel_name1}, block_m {kwargs.get('block_m')})\n")
            kernel_name2 = new
        return orig(kernel_name1, kernel_name2, *args, **kwargs)

    _make_mxfp4_metadata._p_gemm2_variant = True
    m._make_mxfp4_metadata = _make_mxfp4_metadata
    cache_clear = getattr(getattr(m, "get_2stage_cfgs", None), "cache_clear", None)
    if cache_clear is not None:
        cache_clear()
    sys.stderr.write(f"[p_gemm2_variant] patched {_TARGET}._make_mxfp4_metadata in pid {os.getpid()}: "
                     + ", ".join(f"{a[len(_PREFIX):]} -> {b[len(_PREFIX):]}" for a, b in mapping.items()) + "\n")


if _ON:
    if _TARGET in sys.modules:
        _patch(sys.modules[_TARGET])
    else:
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
                        sys.stderr.write(f"[p_gemm2_variant] patch of {fullname} failed: {e!r}\n")

                loader.exec_module = exec_module
                return spec

        sys.meta_path.insert(0, _Finder())
