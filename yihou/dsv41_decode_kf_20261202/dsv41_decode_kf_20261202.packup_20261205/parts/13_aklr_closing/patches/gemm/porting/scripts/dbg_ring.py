import sys, difflib
exec(open("scripts/gluon_compile_r3.py").read().split("done, same, diff, fail")[0])
for (m, n, kk) in ((6, 1792, 5120), (130, 5120, 2304), (18, 32768, 1280)):
    kern, grid, meta = k._launch_for(m, n, kk); meta = dict(meta)
    opts = {"num_warps": meta.pop("num_warps"), "waves_per_eu": meta.pop("waves_per_eu")}
    a, _ = compile_one(kern, {}, meta, opts)
    fa, _ = compile_one(f._gemm_afp8wfp8_ring_kernel, {"ws_ptr": "*fp32", "cnt_ptr": "*i32"}, dict(meta, SPLITS=1, CNT_STRIDE=32, RAG=0), opts)
    d = [l for l in difflib.unified_diff(norm(fa), norm(a), lineterm="", n=1)]
    print(m, n, kk); print("\n".join(d[2:40]))
