"""Vendor sglang 5d521f0d2a's (1.0) JIT top-k sources for the 0.5.23 indexer port (forge2 12-05): topk_v2.cuh,
topk_impl.cuh and the transitive closure of the <sgl_kernel/...> headers they include, read with git show, written to
<out>/csrc/deepseek_v4/topk_v2.cuh and <out>/include_orig/sgl_kernel/... UNCHANGED (the checkout's text-patch anchors need the
original text). The renaming to <sgl_kernel_kf10/...> happens on the final generated source (port code), so the vendored
tree is also written a second time under <out>/include/sgl_kernel_kf10/ (the ONLY dir put on the include path) with its own includes renamed.
usage: vendor_topk10.py <sglang git> <commit> <out (new dir)>. Deletes nothing."""
import os, re, subprocess, sys
git, c, out = sys.argv[1:4]
assert not os.path.exists(out), out
J = "python/sglang/kernels/jit"
def show(p):
    r = subprocess.run(["git", "-C", git, "show", f"{c}:{p}"], capture_output=True, text=True)
    if r.returncode: raise SystemExit(f"missing {p}")
    return r.stdout
INC = re.compile(r'#include\s*<(sgl_kernel/[^>]+)>')
todo = ["sgl_kernel/deepseek_v4/topk_impl.cuh"]; seen = {}
v2 = show(f"{J}/csrc/deepseek_v4/topk_v2.cuh")
todo += INC.findall(v2)
QINC = re.compile(r'#include\s*"([^"]+)"')   # quoted includes resolve next to the including header (12-05 gate: source_location.h)
while todo:
    h = todo.pop()
    if h in seen: continue
    seen[h] = show(f"{J}/include/{h}")
    todo += INC.findall(seen[h])
    todo += [os.path.normpath(os.path.join(os.path.dirname(h), q)) for q in QINC.findall(seen[h])]
os.makedirs(f"{out}/csrc/deepseek_v4")
open(f"{out}/csrc/deepseek_v4/topk_v2.cuh", "w").write(v2)
for h, t in seen.items():
    for root, txt in ((f"{out}/include", t), (f"{out}/include", None)):
        pass
    p = f"{out}/include_orig/{h}"; os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "w").write(t)
    q = f"{out}/include/{h.replace('sgl_kernel/', 'sgl_kernel_kf10/', 1)}"; os.makedirs(os.path.dirname(q), exist_ok=True)
    open(q, "w").write(t.replace("<sgl_kernel/", "<sgl_kernel_kf10/"))
print(len(seen), "headers:", sorted(seen))
