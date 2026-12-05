"""Apply the indexer checkout's textual topk_v2.cuh / topk_impl.cuh patch tables to a target sglang commit's files
(read via git show) and report every count mismatch. usage: check_cuh_patches.py <root/src/dsv41_indexer_decode> <git> <commit>"""
import ast, subprocess, sys, os
rd, git, c = sys.argv[1:4]
def show(p):
    r = subprocess.run(["git", "-C", git, "show", f"{c}:{p}"], capture_output=True, text=True); return r.stdout if r.returncode == 0 else None
V2 = "python/sglang/kernels/jit/csrc/deepseek_v4/topk_v2.cuh"; IM = "python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/topk_impl.cuh"
v2, impl = show(V2), show(IM)
print("topk_v2.cuh", v2 is not None, "topk_impl.cuh", impl is not None)
def tables(path):
    t = ast.parse(open(path).read()); ns = {}
    for n in t.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and n.targets[0].id.endswith("PATCHES"):
            try: ns[n.targets[0].id] = eval(compile(ast.Expression(n.value), path, "eval"), dict(ns))
            except Exception as e: ns[n.targets[0].id] = e
    return ns
for f, target in (("indexer_decode.py", {"_SHORT_IMPL_PATCHES": "impl", "_SHORT2TAB_IMPL_PATCHES": "impl"}),
                  ("sglang/kernels/ops/attention/dsv4/candidate_blocks_hip.py", {"_TOPK2TAB_PATCHES": "v2", "_WIDE_IMPL_PATCHES": "impl", "_LONG_IMPL_PATCHES": "impl"})):
    ns = tables(os.path.join(rd, f))
    for name, tgt in target.items():
        tab = ns.get(name)
        if not isinstance(tab, tuple): print(f, name, "not evaluable:", tab); continue
        txt = impl if tgt == "impl" else v2
        bad = [(o[:50], k, txt.count(o)) for o, _, k in tab if txt.count(o) != k]
        print(f"{f} {name} ({tgt}): {len(tab)} patches, {len(bad)} mismatched", bad[:4])
inc = "#include <sgl_kernel/deepseek_v4/topk_impl.cuh>\n"
print("include site count in topk_v2.cuh:", v2.count(inc) if v2 else None)
