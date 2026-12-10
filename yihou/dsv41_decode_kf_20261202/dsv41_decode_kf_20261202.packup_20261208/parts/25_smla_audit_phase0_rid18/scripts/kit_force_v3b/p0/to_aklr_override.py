"""to_aklr_override.py <overlay sparse_mla.py> <AKLR c00 sparse_mla.py (import header donor)> <out file>
Rewrites an overlay (aiter-tree) sparse_mla.py to the AKLR schema form: the 3 aiter import lines -> the donor's inline
remap_xcd / strip_annotate block; make_kernel_repr reprs dropped (kernel bodies untouched). Prints the out sha256."""
import hashlib, re, sys
src, donor, out = (open(p).read() for p in sys.argv[1:3]), None, sys.argv[3]
s, d = (open(sys.argv[1]).read(), open(sys.argv[2]).read())
imp = ("from aiter.ops.triton._triton_kernels.common.pid_preprocessing import remap_xcd\n"
       "from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr\n"
       "from aiter.ops.triton.utils.common_utils import strip_annotate\n")
assert s.count(imp) == 1, "overlay import block not found"
dl = d.splitlines(keepends=True)
i0 = next(i for i, l in enumerate(dl) if l.startswith("import triton\n"))
i1 = next(i for i in range(i0, len(dl)) if dl[i].startswith("    return pid"))
s = s.replace(imp, "".join(dl[i0:i1 + 1]))
s, n1 = re.subn(r'_sparse_mla_repr = make_kernel_repr\(\n    "_sparse_mla",\n    \[[^\]]*\],\n\)\n\n\n', "", s)
s, n2 = re.subn(r'@gluon\.jit\(\n    repr=_sparse_mla_repr,\n    do_not_specialize=\["pm_stride0", "num_splits", "main_num_splits"\],\n\)',
                '@gluon.jit(do_not_specialize=["pm_stride0", "num_splits", "main_num_splits"])', s)
s, n3 = re.subn(r'_sparse_mla_reduce_repr = make_kernel_repr\(\n    "_sparse_mla_reduce",\n    \[[^\]]*\],\n\)\n\n\n@gluon\.jit\(repr=_sparse_mla_reduce_repr\)', "@gluon.jit", s)
assert (n1, n2, n3) == (1, 1, 1), (n1, n2, n3)
open(out, "w").write(s)
print(hashlib.sha256(s.encode()).hexdigest(), out)
