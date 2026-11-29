"""aiter's dynamic_mxfp4_quant (aiter/utility/fp4_utils.py) with the row count as a runtime argument.

The aiter kernel _dynamic_mxfp4_quant_kernel_asm_layout declares M and scaleM_pad as tl.constexpr, so Triton compiles
a new binary for every distinct row count. p_fp4_dispatch quantizes each prefill MoE layer's activations with it, and
prefill steps that are not full (16,384 tokens) almost never repeat a token count: in a04's prefill profile 9 of the 19
GPU idle gaps over 5 ms (0.7 s of a 5.3 s window, ~16% of the GPU time) were ~125 ms Triton compiles in front of this
kernel, still happening 55 minutes into the scored hour. Here the same kernel source is re-compiled with M and
scaleM_pad as ordinary arguments (they only feed masks and offsets), so the values are bit-identical and Triton
specializes only on divisibility (a handful of binaries).
"""

import inspect
import textwrap

_state = {}


def _kernel():
    if "k" not in _state:
        import importlib.util
        import os
        import tempfile

        from aiter.utility import fp4_utils

        src = textwrap.dedent(inspect.getsource(fp4_utils._dynamic_mxfp4_quant_kernel_asm_layout.fn))
        n = src.count("    M: tl.constexpr,") + src.count("    scaleM_pad: tl.constexpr,")
        assert n == 2, f"unexpected aiter kernel source ({n} replacements)"
        src = src.replace("    M: tl.constexpr,", "    M,").replace("    scaleM_pad: tl.constexpr,", "    scaleM_pad,")
        src = src.replace("def _dynamic_mxfp4_quant_kernel_asm_layout(", "def _dynamic_mxfp4_quant_kernel_rt(", 1)
        src = "\n".join(l for l in src.splitlines() if not l.startswith("@"))
        # A real file, so Triton can read the kernel's source; the module namespace is fp4_utils' (helpers, constants).
        path = os.path.join(tempfile.gettempdir(), f"vpd_mxfp4_quant_rt_{os.getpid()}.py")
        with open(path, "w") as f:
            f.write("import aiter.utility.fp4_utils as _f\nglobals().update({k: v for k, v in vars(_f).items() "
                    "if not k.startswith('__')})\nimport triton\nimport triton.language as tl\n\n\n@triton.jit\n" + src + "\n")
        spec = importlib.util.spec_from_file_location("vpd_mxfp4_quant_rt", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _state["k"] = mod._dynamic_mxfp4_quant_kernel_rt
    return _state["k"]


def dynamic_mxfp4_quant(x):
    """Same contract as aiter.utility.fp4_utils.dynamic_mxfp4_quant(x) with shuffle=False."""
    import torch
    import triton
    from aiter.utility import dtypes

    M, N = x.shape
    assert (N // 2) % 2 == 0
    B = 32
    x_fp4 = torch.empty((M, N // 2), dtype=torch.uint8, device=x.device)
    scaleM = triton.cdiv(M, 32) * 32
    scaleN_valid = triton.cdiv(N, B)
    scaleN = triton.cdiv(scaleN_valid, 8) * 8
    bs = torch.empty((triton.cdiv(M, 256) * 256, scaleN), dtype=torch.uint8, device=x.device)
    grid = (triton.cdiv(M, 128), scaleN)
    _kernel()[grid](x, x_fp4, bs, *x.stride(), *x_fp4.stride(), *bs.stride(), M=M, N=N, scaleN=scaleN_valid,
                    scaleM_pad=scaleM, scaleN_pad=scaleN, BLOCK_SIZE=128, MXFP4_QUANT_BLOCK_SIZE=B, SCALING_MODE=0,
                    SHUFFLE=False)
    return x_fp4.view(dtypes.fp4x2), bs[:M, :scaleN_valid].contiguous().view(dtypes.fp8_e8m0)
