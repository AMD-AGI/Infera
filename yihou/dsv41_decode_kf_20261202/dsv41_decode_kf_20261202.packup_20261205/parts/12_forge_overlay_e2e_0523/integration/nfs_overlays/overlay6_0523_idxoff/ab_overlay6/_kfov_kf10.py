"""Private sglang-1.0 (5d521f0d2a) top-k JIT support for the round-3 indexer checkout on the AKLR v0.5.23 image (forge2
12-05, ab_overlay6 indexer port). Lives in the overlay dir (on sys.path), not in a checkout.

VENDOR = <this dir>/kf10_vendor:
  csrc/deepseek_v4/topk_v2.cuh        1.0's file, verbatim (the checkout's text-patch anchors need it)
  include_orig/sgl_kernel/...         1.0's topk_impl.cuh + headers, verbatim (anchors only; never on an include path)
  include/sgl_kernel_kf10/...         the same 13 headers with every <sgl_kernel/...> include renamed to
                                      <sgl_kernel_kf10/...>; the ONLY vendored dir passed to load_jit
rename(text): applied to every generated source before it is hashed and written, so a vendored TU never includes an
  image (0.5.23) sgl_kernel header; the JIT wrapper of 0.5.23's load_jit adds only tvm-ffi headers (compile/spec.py).
current_arch(): 0.5.23 has no sglang.kernels.arch; on HIP 1.0's current_arch() has .cuda None (so supports_pdl is never
  read) and is_sm() False. Deletes nothing."""
import hashlib
import os
import pathlib
import tempfile
import types

HERE = pathlib.Path(__file__).resolve().parent
VENDOR = pathlib.Path(os.environ.get("KFOV_KF10_VENDOR", HERE / "kf10_vendor"))
INCLUDES = [str(VENDOR / "include")]


def rename(text):
    return text.replace("<sgl_kernel/", "<sgl_kernel_kf10/")


def write_source(text, stem):
    """Write a generated (already renamed) source under a digest name; returns its absolute path."""
    digest = hashlib.sha1(text.encode()).hexdigest()[:16]
    out_dir = pathlib.Path(tempfile.gettempdir()) / "kfov_kf10_jit"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{stem}_{digest}.cuh"
    if not out.exists():
        tmp = out.with_suffix(f".{digest}.tmp")
        tmp.write_text(text)
        tmp.replace(out)
    return str(out), digest


_ARCH = []


def current_arch():
    try:   # the 1.0 image (unused by the port there, kept for symmetry)
        from sglang.kernels.arch import current_arch as ca
        return ca()
    except ImportError:
        pass
    if not _ARCH:
        _ARCH.append(types.SimpleNamespace(cuda=None, hip=types.SimpleNamespace(), supports_pdl=False,
                                           is_sm=lambda *a, **k: False))
    return _ARCH[0]
