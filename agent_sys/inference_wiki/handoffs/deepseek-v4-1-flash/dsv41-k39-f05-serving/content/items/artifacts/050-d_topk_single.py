"""DSV4 routed top-k as vLLM's single-launch Triton `dsv4_topk` on gfx950: vllm#65742 (merged 11-25) for our 9c1d45c2
snapshot (12-01, cluster B; analysis/decode-kernel-backports.zh-CN.md #1).

What. In the snapshot `can_use_dsv4_topk()` requires `current_platform.is_cuda()` and `_dsv4_topk_kernel` is only defined
under `if current_platform.is_cuda():`; and `fused_topk_bias()` only tries `dsv4_topk` in its non-AITER branch. Our
decode runs `VLLM_ROCM_USE_AITER_MOE=1`, so every sqrt-softplus MoE layer falls through to the generic HIP kernel
`vllm::moe::topkGatingSoftplusSqrt<6, 384, ...>` (d04 decode profile, k=4 @ c832: 21.9 us x 40 calls per step = 0.88 ms
per step; a04: 19.8 us). The PR (Python only) allows the Triton kernel on gfx950 and calls it before the AITER/non-AITER
split. Here, as an import hook:
  - vllm.model_executor.layers.fused_moe.router.dsv4_topk: define `_dsv4_topk_kernel` from the module's own source (the
    block under the is_cuda() guard, dedented and exec'd in the module namespace; its PDL intrinsics sit behind the
    `launch_pdl` constexpr, False on ROCm, so they compile out), and replace `can_use_dsv4_topk` with the same checks
    with `is_cuda() or (is_rocm() and on_gfx950())` as the platform gate. Patched before fused_topk_bias_router imports
    the names, so its non-AITER branch sees the patched check too.
  - vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router: wrap `fused_topk_bias` so that with AITER fused
    MoE enabled, sqrtsoftplus, no hash table and `can_use_dsv4_topk(...)`, it returns
    `dsv4_topk(..., is_padding=get_moe_padding_mask(M), input_ids, bias_vl, image_sentinel_lo)` -- the PR's code. Every
    other call (hash layers, the 128-expert top-3 DSpark draft gate, softmax/sigmoid) goes to the original function.
    Modules that `from ... import fused_topk_bias` after this hook ran (FusedTopKBiasRouter is in the same module and
    looks the name up at call time) get the wrapper.

Numerics (PR, 33.6 M rows vs the HIP kernel, 384 experts top-6): same expert ids except where two selection scores are
within 2 fp32 ulp (35 rows of 33.6 M with N(0, 2^2) logits); weights within 1.2e-7 abs (Triton tl.log/tl.exp vs fast-math
intrinsics). Padding rows give -1 / 0 in both (same is_padding mask as the HIP path). GSM8K / GPQA unchanged in the PR.
scripts/d_topk_single_test.py re-checks this on our shapes. Not bit-exact -> run the first arm with GATE=1.

Graph capture: one Triton launch per call, grid = rows, no host sync, no allocation besides the two outputs (from the
graph pool, as for the HIP kernel). The Triton JIT compiles on the first eager call (profile / warm-up run).

Loaded through d_topk_single.pth; does nothing unless VPD_D_TOPK1=1 (and nothing off gfx950).
"""

import os
import sys

_ON = os.environ.get("VPD_D_TOPK1") == "1"
_T_TOPK = "vllm.model_executor.layers.fused_moe.router.dsv4_topk"
_T_ROUTER = "vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router"
_st = {"fast": 0, "orig": 0, "logged": 0}


def _log(msg):
    sys.stderr.write(f"[d_topk_single] {msg}\n")


def _gfx950():
    from vllm.platforms import current_platform

    if current_platform.is_cuda():
        return True
    if current_platform.is_rocm():
        from vllm.platforms.rocm import on_gfx950

        return on_gfx950()
    return False


def _patch_topk(m):
    import textwrap

    if not _gfx950():
        _log(f"not gfx950: {_T_TOPK} left alone in pid {os.getpid()}")
        return
    if getattr(m, "_dsv4_topk_kernel", None) is None:
        with open(m.__file__) as f:
            src = f.read()
        start = src.index("\nif current_platform.is_cuda():\n")
        end = src.index("\ndef dsv4_topk(", start)
        block = textwrap.dedent(src[start:end].split("\n", 2)[2])  # drop the guard line
        # triton.jit reads the function's source through inspect -> linecache; register the dedented block there.
        import linecache

        fname = f"<d_topk_single:{m.__file__}>"
        linecache.cache[fname] = (len(block), None, block.splitlines(True), fname)
        exec(compile(block, fname, "exec"), m.__dict__)
        assert m._dsv4_topk_kernel is not None

    import torch

    topk_n = m._TOPK

    def can_use_dsv4_topk(gating_output, correction_bias, topk, renormalize, indices_dtype):
        # vllm#65742's can_use_dsv4_topk with dsv4_topk_platform_supported() (checked once above: gfx950).
        return (
            gating_output.dtype == torch.float32
            and gating_output.ndim == 2
            and gating_output.shape[1] in (256, 384)
            and gating_output.is_contiguous()
            and correction_bias is not None
            and correction_bias.dtype == torch.float32
            and correction_bias.shape == (gating_output.shape[1],)
            and correction_bias.is_contiguous()
            and topk == topk_n
            and renormalize
            and indices_dtype in (torch.int32, torch.int64)
        )

    m._vpd_orig_can_use_dsv4_topk = m.can_use_dsv4_topk
    m.can_use_dsv4_topk = can_use_dsv4_topk
    _log(f"patched {_T_TOPK}: _dsv4_topk_kernel defined, can_use_dsv4_topk allows gfx950 (pid {os.getpid()})")


def _patch_router(m):
    import functools

    import torch

    if not _gfx950():
        return
    dmod = sys.modules.get(_T_TOPK)
    if dmod is None or getattr(dmod, "_vpd_orig_can_use_dsv4_topk", None) is None:
        _log(f"{_T_TOPK} not patched; {_T_ROUTER} left alone")
        return
    # The router module imported the names before this runs; point them at the patched ones.
    m.can_use_dsv4_topk = dmod.can_use_dsv4_topk
    orig = m.fused_topk_bias
    aiter_ops = m.rocm_aiter_ops
    pad_mask = m.get_moe_padding_mask
    can_use = dmod.can_use_dsv4_topk
    fast = dmod.dsv4_topk

    @functools.wraps(orig)
    def fused_topk_bias(
        hidden_states,
        gating_output,
        scoring_func,
        e_score_correction_bias,
        topk,
        renormalize,
        indices_type=None,
        input_tokens=None,
        hash_indices_table=None,
        routed_scaling_factor=1.0,
        bias_vl=None,
        image_sentinel_lo=0,
    ):
        if scoring_func == "sqrtsoftplus" and hash_indices_table is None and aiter_ops.is_fused_moe_enabled():
            idt = torch.int32 if indices_type is None else indices_type
            if can_use(gating_output, e_score_correction_bias, topk, renormalize, idt):
                if bias_vl is not None:
                    assert input_tokens is not None, "bias_vl routing requires input_tokens"
                if not torch.compiler.is_compiling():  # no host side effects if dynamo ever traces this
                    _st["fast"] += 1
                if _st["logged"] < 2 and not torch.compiler.is_compiling():
                    _st["logged"] += 1
                    _log(f"pid {os.getpid()}: dsv4_topk on {tuple(gating_output.shape)} rows (AITER MoE branch)")
                return fast(
                    gating_output,
                    e_score_correction_bias,
                    idt,
                    routed_scaling_factor,
                    is_padding=pad_mask(gating_output.shape[0]),
                    input_ids=input_tokens,
                    bias_vl=bias_vl,
                    image_sentinel_lo=image_sentinel_lo,
                )
        if not torch.compiler.is_compiling():
            _st["orig"] += 1
        return orig(
            hidden_states,
            gating_output,
            scoring_func,
            e_score_correction_bias,
            topk,
            renormalize,
            indices_type=indices_type,
            input_tokens=input_tokens,
            hash_indices_table=hash_indices_table,
            routed_scaling_factor=routed_scaling_factor,
            bias_vl=bias_vl,
            image_sentinel_lo=image_sentinel_lo,
        )

    fused_topk_bias._vpd_orig = orig
    fused_topk_bias._vpd_stats = _st
    m.fused_topk_bias = fused_topk_bias
    _log(f"patched {_T_ROUTER}.fused_topk_bias: AITER-MoE sqrtsoftplus -> dsv4_topk (pid {os.getpid()})")


_PATCHES = {_T_TOPK: _patch_topk, _T_ROUTER: _patch_router}


if _ON:
    import importlib.abc

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            fn = _PATCHES.get(fullname)
            if fn is None:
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
                    fn(module)
                except Exception as e:  # noqa: BLE001
                    _log(f"patch of {fullname} failed: {e!r}")

            loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())
