"""Compile every (kernel, config) of kernel.py for gfx950 offline (no GPU): Gluon -> TTGIR -> LLVM -> AMDGCN."""
import importlib.util
import sys
import time

import triton
from triton.backends.compiler import GPUTarget
from triton.experimental.gluon._runtime import GluonASTSource

spec = importlib.util.spec_from_file_location("k", sys.argv[1])
k = importlib.util.module_from_spec(spec)
spec.loader.exec_module(k)
target = GPUTarget("hip", "gfx950", 64)
seen, ok, bad = {}, 0, []
points = [(n, kk, m) for (n, kk), rows in k._RING.items() for m in rows] + \
         [(n, kk, m) for (n, kk), rows in k._RAGGED.items() for m in rows]
for n, kk, m in sorted(points):
    kern, grid, meta = k._launch_for(m, n, kk)
    meta = dict(meta)
    opts = {"num_warps": meta.pop("num_warps"), "waves_per_eu": meta.pop("waves_per_eu")}
    key = (kern.fn.__name__ if hasattr(kern, "fn") else kern.__name__, tuple(sorted(meta.items())), tuple(opts.items()))
    if key in seen:
        continue
    sig = {"a_ptr": "*fp8e4nv", "b_ptr": "*fp8e4nv", "c_ptr": "*bf16", "as_ptr": "*u8", "bs_ptr": "*u8", "M": "i32"}
    for c in meta:
        sig[c] = "constexpr"
    t0 = time.time()
    try:
        src = GluonASTSource(kern, sig, constexprs={(c,): v for c, v in meta.items()}) if False else None
        src = GluonASTSource(kern, sig, constexprs={c: v for c, v in meta.items()})
        cc = triton.compile(src, target=target, options=opts)
        asm = cc.asm.get("amdgcn", "")
        seen[key] = (n, kk, m, len(asm), round(time.time() - t0, 1))
        ok += 1
    except Exception as e:  # report and continue
        bad.append((n, kk, m, repr(e)[:400]))
        seen[key] = None
for v in seen.values():
    if v:
        print("OK", v)
for b in bad:
    print("FAIL", b)
print(f"configs compiled {ok}, failed {len(bad)}, points {len(points)}")
