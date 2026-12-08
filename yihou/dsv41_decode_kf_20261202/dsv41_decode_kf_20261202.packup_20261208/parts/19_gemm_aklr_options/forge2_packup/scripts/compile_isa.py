"""Offline gfx950 compile of the b_shuffled kernel source at B_SHUF True / False (same config), dump AMDGCN.
usage: python compile_isa.py <kernel.py> <outdir> N K M [M ...]"""
import importlib.util, sys, pathlib
import triton
from triton.backends.compiler import GPUTarget
from triton.experimental.gluon._runtime import GluonASTSource
kp, outd = sys.argv[1], pathlib.Path(sys.argv[2])
n, k = int(sys.argv[3]), int(sys.argv[4])
spec = importlib.util.spec_from_file_location("kb", kp); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
tgt = GPUTarget("hip", "gfx950", 64)
for m in map(int, sys.argv[5:]):
    kern, grid, meta = mod._launch_for(m, n, k)
    for shuf in (False, True):
        meta2 = dict(meta); meta2["B_SHUF"] = shuf
        opts = {"num_warps": meta2.pop("num_warps"), "waves_per_eu": meta2.pop("waves_per_eu")}
        names = kern.arg_names
        sig = {"a_ptr": "*fp8e4nv", "b_ptr": "*fp8e4nv", "c_ptr": "*bf16", "as_ptr": "*u8", "bs_ptr": "*u8", "M": "i32"}
        for a in names:
            if a not in sig:
                sig[a] = "constexpr"
        const = {(names.index(a),): v for a, v in meta2.items()}
        attrs = {(i,): [["tt.divisibility", 16]] for i in range(5)}
        src = GluonASTSource(kern, sig, const, attrs)
        cc = triton.compile(src, target=tgt, options=opts)
        tag = f"n{n}_k{k}_m{m}_{kern.__name__}_shuf{int(shuf)}"
        (outd / f"{tag}.amdgcn").write_text(cc.asm["amdgcn"])
        (outd / f"{tag}.ttgir").write_text(cc.asm["ttgir"])
        print(tag, "ok")
