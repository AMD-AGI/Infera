import sys
exec(open("scripts/gluon_compile2.py").read().split("done, same, diff, fail")[0])
kern, grid, meta = k._launch_for(6, 1792, 5120); meta = dict(meta)
opts = {"num_warps": meta.pop("num_warps"), "waves_per_eu": meta.pop("waves_per_eu")}
a, md = compile_one(kern, {}, meta, opts); print("vend ok")
try:
    compile_one(f._gemm_afp8wfp8_ring_kernel, {"ws_ptr": "*fp32", "cnt_ptr": "*i32"}, dict(meta, SPLITS=1, CNT_STRIDE=32), opts)
except Exception as e:
    print(str(e)[-1500:])
