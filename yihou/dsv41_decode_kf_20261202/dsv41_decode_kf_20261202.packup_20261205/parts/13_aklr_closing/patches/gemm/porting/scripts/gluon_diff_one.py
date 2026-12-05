import difflib, sys, re
sys.argv = sys.argv[:3] + sys.argv[3:]
exec(open("scripts/gluon_compile2.py").read().split("done, same, diff, fail")[0])
for (n, kk, m) in [(32768, 1280, 24), (5120, 2304, 6)]:
    kern, grid, meta = k._launch_for(m, n, kk); meta = dict(meta)
    opts = {"num_warps": meta.pop("num_warps"), "waves_per_eu": meta.pop("waves_per_eu")}
    a, _ = compile_one(kern, {}, meta, opts)
    if "BM_T" in meta:
        fa, _ = compile_one(f._gemm_afp8wfp8_ragged_ring_kernel, {}, meta, opts)
    else:
        fa, _ = compile_one(f._gemm_afp8wfp8_ring_kernel, {"ws_ptr": "*fp32", "cnt_ptr": "*i32"}, dict(meta, SPLITS=1, CNT_STRIDE=32), opts)
    ins = lambda s: [l.strip() for l in s.splitlines() if l.strip() and l.strip()[0] not in ".;_" and not l.strip().endswith(":")]
    print(n, kk, m, "instructions equal:", ins(a) == ins(fa), len(ins(a)), len(ins(fa)))
    d = [l for l in difflib.unified_diff(norm(fa), norm(a), lineterm="", n=0) if l[:1] in "+-" and not l.startswith(("+++", "---"))]
    print("\n".join(d[:24]))
