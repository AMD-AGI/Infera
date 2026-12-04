import difflib, sys
exec(open("scripts/gluon_compile2.py").read().split("done, same, diff, fail")[0])
ins = lambda s: [l.split(";")[0].strip() for l in s.splitlines() if l.strip() and l.strip()[0] not in ".;_" and not l.strip().endswith(":")]
tot = 0
seen = set()
pts = sorted([(n, kk, m) for (n, kk), r in k._RING.items() for m in r])
for (n, kk, m) in pts:
    kern, grid, meta = k._launch_for(m, n, kk); meta = dict(meta)
    opts = {"num_warps": meta.pop("num_warps"), "waves_per_eu": meta.pop("waves_per_eu")}
    key = (tuple(sorted(meta.items())), tuple(opts.items()))
    if key in seen: continue
    seen.add(key)
    a, _ = compile_one(kern, {}, meta, opts)
    fa, _ = compile_one(f._gemm_afp8wfp8_ring_kernel, {"ws_ptr": "*fp32", "cnt_ptr": "*i32"}, dict(meta, SPLITS=1, CNT_STRIDE=32), opts)
    d = [l for l in difflib.unified_diff(ins(fa), ins(a), lineterm="", n=0) if l[:1] in "+-" and not l.startswith(("+++", "---"))]
    nonmeta = [l for l in d if not l[1:].lstrip().startswith(("- .", ".", "-"))] ; print(n, kk, m, "diff", len(d), "non-metadata", len(nonmeta), nonmeta[:6])
