import sys, difflib
exec(open("scripts/gluon_compile_r3.py").read().split("done, same, diff, fail")[0])
kern, grid, meta = k._launch_for(36, 32768, 1280); meta = dict(meta)
opts = {"num_warps": meta.pop("num_warps"), "waves_per_eu": meta.pop("waves_per_eu")}
a, _ = compile_one(kern, {}, meta, opts)
fa, _ = compile_one(f._gemm_afp8wfp8_ragged_ring_kernel, {}, meta, opts)
d = [l for l in difflib.unified_diff(norm(fa), norm(a), lineterm="", n=0)]
print(len(d)); print("\n".join(d[:40]))
