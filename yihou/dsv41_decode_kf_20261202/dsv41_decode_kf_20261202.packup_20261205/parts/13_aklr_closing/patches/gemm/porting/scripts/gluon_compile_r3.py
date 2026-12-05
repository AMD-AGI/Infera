"""Offline gfx950 compile of every config of the vendored kernel.py, and of the Forge 02f7f9d (round-3) kernels at the same
configs (SPLITS 1), comparing the AMDGCN instruction streams (directives, labels, comments, debug info and the kernel-argument metadata stripped)."""
import importlib.util
import re
import sys
import types

import triton
from triton.backends.compiler import GPUTarget
from triton.experimental.gluon._runtime import GluonASTSource

TARGET = GPUTarget("hip", "gfx950", 64)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


k = load(sys.argv[1], "vend")
# Forge kernel file imports aiter helpers at top; stub them so the gluon part loads
for mod in ("aiter", "aiter.ops", "aiter.ops.triton", "aiter.ops.triton._triton_kernels",
            "aiter.ops.triton._triton_kernels.common", "aiter.ops.triton._triton_kernels.common.pid_preprocessing",
            "aiter.ops.triton.utils", "aiter.ops.triton.utils._triton", "aiter.ops.triton.utils._triton.kernel_repr",
            "aiter.ops.triton.utils.gemm_config_utils"):
    sys.modules.setdefault(mod, types.ModuleType(mod))
sys.modules["aiter.ops.triton._triton_kernels.common.pid_preprocessing"].pid_grid = lambda *a, **k: None
sys.modules["aiter.ops.triton._triton_kernels.common.pid_preprocessing"].remap_xcd = lambda *a, **k: None
sys.modules["aiter.ops.triton.utils._triton.kernel_repr"].make_kernel_repr = lambda *a, **k: (lambda *x, **y: "k")
sys.modules["aiter.ops.triton.utils.gemm_config_utils"].get_gemm_config = lambda *a, **k: None
f = load(sys.argv[2], "forge")


def norm(asm):
    """The instruction stream: no directives, labels, comments or debug info (file names and line numbers)."""
    out = []
    for line in asm.splitlines():
        s = line.split(";")[0].strip()
        if not s or s[0] in "._-" or s.endswith(":") or s.startswith("//") or ": " in s:
            continue
        out.append(re.sub(r"_(ring|ragged_ring|gemm_afp8wfp8_ring|gemm_afp8wfp8_ragged_ring)_kernel", "K", s))
    return out


def compile_one(fn, sig_extra, meta, opts):
    sig = {"a_ptr": "*fp8e4nv", "b_ptr": "*fp8e4nv", "c_ptr": "*bf16", "as_ptr": "*u8", "bs_ptr": "*u8", "M": "i32"}
    sig.update(sig_extra)
    sig.update({c: "constexpr" for c in meta})
    attrs = {(i,): [["tt.divisibility", 16]] for i in range(5)}
    cc = triton.compile(GluonASTSource(fn, sig, constexprs=meta, attrs=attrs), target=TARGET, options=opts)
    return cc.asm["amdgcn"], cc.metadata


done, same, diff, fail = set(), 0, [], []
pts = sorted([(n, kk, m) for (n, kk), r in k._RING.items() for m in r] +
             [(n, kk, m) for (n, kk), r in k._RAGGED.items() for m in r] + [(n, kk, m) for (n, kk), r in k._DRAFT.items() for m in r])
for n, kk, m in pts:
    kern, grid, meta = k._launch_for(m, n, kk)
    meta = dict(meta)
    opts = {"num_warps": meta.pop("num_warps"), "waves_per_eu": meta.pop("waves_per_eu")}
    key = (kern.__name__ if hasattr(kern, "__name__") else str(kern), tuple(sorted(meta.items())), tuple(opts.items()))
    if key in done:
        continue
    done.add(key)
    try:
        a, md = compile_one(kern, {}, meta, opts)
        if "BM_T" in meta:
            fa, _ = compile_one(f._gemm_afp8wfp8_ragged_ring_kernel, {}, meta, opts)
        else:
            fmeta = dict(meta, SPLITS=1, CNT_STRIDE=32, RAG=0)
            fa, _ = compile_one(f._gemm_afp8wfp8_ring_kernel, {"ws_ptr": "*fp32", "cnt_ptr": "*i32"}, fmeta, opts)
        if norm(a) == norm(fa):
            same += 1
        else:
            diff.append((n, kk, m, len(norm(a)), len(norm(fa))))
        print("compiled", n, kk, m, "lds", md.shared, "same_as_forge", norm(a) == norm(fa), flush=True)
    except Exception as e:
        fail.append((n, kk, m, repr(e)[:300]))
        print("FAIL", n, kk, m, repr(e)[:300], flush=True)
print(f"distinct configs {len(done)}, identical AMDGCN to Forge {same}, different {len(diff)}, failed {len(fail)}")
for d in diff:
    print("DIFF", d)
