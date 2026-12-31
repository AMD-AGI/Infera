"""Call-site arg capture for sparse MLA decode and the mHC chain (dsv41 decode measure, 2026-12-02; pattern from
prep/workset_template/capture/sgl_capture_hooks.py). Active only when MAINTAINER_CAP_DIR is set. Records arg metadata
(shape/dtype/stride, scalars) once per (site, rows) per process; never tensors. Wraps the names where the CALLER resolves them:
  hip_flash_mla.aiter_sparse_decode_fwd        -> pa_decode_sparse (_sparse_mla + decode reduce)
  deepseek_v4_fused_mhc.hc_boundary_fused_deferred -> _hc_boundary_partial chain
  deepseek_v4_gfx95_dense.rmsnorm_with_sinkhorn / rmsnorm_fake_quant_fp8
"""
import os
import sys

_OUT = os.environ.get("MAINTAINER_CAP_DIR")
_SITES = {
    "sglang.srt.layers.attention.hip_flash_mla": ["aiter_sparse_decode_fwd"],
    "sglang.srt.models.deepseek_common.amd.deepseek_v4_fused_mhc": ["hc_boundary_fused_deferred"],
    "sglang.srt.models.deepseek_common.amd.deepseek_v4_gfx95_dense": ["rmsnorm_with_sinkhorn", "rmsnorm_fake_quant_fp8"],
}


def _setup():
    import importlib.abc
    import importlib.machinery
    import json
    import pathlib

    out = pathlib.Path(_OUT)
    out.mkdir(parents=True, exist_ok=True)
    seen = set()

    def meta(v, depth=0):
        try:
            import torch
            if isinstance(v, torch.Tensor):
                return {"shape": list(v.shape), "dtype": str(v.dtype), "stride": list(v.stride())}
        except Exception:
            pass
        if isinstance(v, (int, float, str, bool)) or v is None:
            return v
        if isinstance(v, (list, tuple)) and depth < 2:
            return [meta(x, depth + 1) for x in v[:16]]
        if hasattr(v, "__dict__") and depth < 1:
            return {"type": type(v).__name__, **{k: meta(x, depth + 1) for k, x in list(vars(v).items())[:24]}}
        return type(v).__name__

    def rows(args, kwargs):
        try:
            import torch
            for v in list(args) + list(kwargs.values()):
                if isinstance(v, torch.Tensor) and v.dim() >= 2:
                    return int(v.shape[0])
        except Exception:
            pass
        return -1

    def wrap(mod, name, fn):
        def wrapped(*args, **kwargs):
            try:
                key = (mod, name, rows(args, kwargs))
                if key not in seen:
                    seen.add(key)
                    rec = {"module": mod, "fn": name, "rows": key[2], "pid": os.getpid(),
                           "args": [meta(a) for a in args], "kwargs": {k: meta(v) for k, v in kwargs.items()}}
                    with open(out / f"cap.pid{os.getpid()}.jsonl", "a") as f:
                        f.write(json.dumps(rec) + "\n")
            except Exception as exc:
                sys.stderr.write(f"[maintainer-cap] record failed {exc!r}\n")
            return fn(*args, **kwargs)
        wrapped.__wrapped__ = fn
        return wrapped

    def patch(module):
        for name in _SITES.get(module.__name__, []):
            fn = getattr(module, name, None)
            if fn is not None and not hasattr(fn, "__wrapped__"):
                setattr(module, name, wrap(module.__name__, name, fn))

    class Loader(importlib.abc.Loader):
        def __init__(self, inner):
            self.inner = inner

        def create_module(self, spec):
            return self.inner.create_module(spec)

        def exec_module(self, module):
            self.inner.exec_module(module)
            patch(module)

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name not in _SITES:
                return None
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            if spec is not None and spec.loader is not None:
                spec.loader = Loader(spec.loader)
            return spec

    for m in list(_SITES):
        if m in sys.modules:
            patch(sys.modules[m])
    sys.meta_path.insert(0, Finder())


if _OUT:
    try:
        _setup()
    except Exception as _e:
        sys.stderr.write(f"[maintainer-cap] setup failed {_e!r}\n")

# chain the image's sitecustomize (/usr/lib/python3.12/sitecustomize.py)
try:
    import runpy
    if os.path.isfile("/usr/lib/python3.12/sitecustomize.py"):
        runpy.run_path("/usr/lib/python3.12/sitecustomize.py", run_name="sitecustomize_chained")
except Exception as _e:
    sys.stderr.write(f"[maintainer-cap] chained sitecustomize failed {_e!r}\n")
