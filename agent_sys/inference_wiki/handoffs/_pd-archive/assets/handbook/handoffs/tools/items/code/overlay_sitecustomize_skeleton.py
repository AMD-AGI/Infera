# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
# overlay_sitecustomize_skeleton.py -- a SKELETON written for this handoff (not the code that ran), distilled from
# the decode kernel overlay used on GLM-5.2 (2026-10-23..28). It shows the pattern only; the real overlay patched
# four SGLang call sites (sparse-MLA forward, DSA indexer paged logits, DSA top-k transform, aiter MoE runner).
#
# Delivery: mount the overlay dir read-only into the DECODE container only (e.g. at /overlay), put it FIRST on
# PYTHONPATH, enable kernels with per-kernel env switches. Save this file as <overlay>/sitecustomize.py.
#
# Rules the real overlay followed (each one earned by a failure or a near miss):
#  1. Chain the distribution's sitecustomize (this file shadows it).
#  2. Patch at import time through a post-import hook; never edit the image.
#  3. Gate every call on the shapes AND forward mode the candidate was validated for; otherwise call the original
#     (a non-verify call routed into a verify-only kernel faulted the GPU).
#  4. Self-check once: on the first eligible eager (not graph-capturing) call run both and log an SNR.
#  5. Fail safe: any exception disables that kernel for the process and falls back to the original.
#  6. Log a positive line per rank when a patch is INSTALLED and per decision (-> NEW | orig); a target module path
#     that the image does not have makes the overlay a silent no-op (it happened: 0 decision lines in a run).
import importlib.abc
import importlib.util
import os
import sys

_DIST = "/usr/lib/python3.10/sitecustomize.py"  # adjust to the image's python
if os.path.isfile(_DIST):
    try:
        exec(compile(open(_DIST).read(), _DIST, "exec"), {"__name__": "_dist_sitecustomize"})
    except Exception as e:  # never break the interpreter
        print(f"[overlay] distribution sitecustomize failed: {e}", file=sys.stderr)

# module path -> (attribute, env switch). List EVERY known path of the target (upstream renames modules).
_TARGETS = {
    "pkg.layers.attention.sparse_kernel": ("sparse_fwd", "OVERLAY_SPARSE"),
    "pkg.old_location.sparse_kernel": (
        "sparse_fwd",
        "OVERLAY_SPARSE",
    ),  # alias for an older image layout
}
_disabled = set()
_checked = set()


def log(msg):
    print(f"[overlay] pid={os.getpid()} {msg}", file=sys.stderr, flush=True)


def _eligible(args, kwargs):
    """Return True only for shapes / forward modes the new kernel was validated on (fill in per kernel)."""
    return False


def _new_impl(*args, **kwargs):
    raise NotImplementedError


def _wrap(name, orig):
    if getattr(
        orig, "_overlay_patched", False
    ):  # double-patch guard (two aliases may import the same module)
        return orig

    def f(*args, **kwargs):
        if name in _disabled or not _eligible(args, kwargs):
            return orig(*args, **kwargs)
        try:
            out = _new_impl(*args, **kwargs)
        except Exception as e:
            _disabled.add(name)
            log(f"{name} RAISED {type(e).__name__}: {e} -> disabled, original from now on")
            return orig(*args, **kwargs)
        if name not in _checked and os.environ.get("OVERLAY_CHECK", "1") == "1":
            _checked.add(name)
            ref = orig(*args, **kwargs)
            log(
                f"{name} first eligible call checked against original (log SNR / max abs diff here)"
            )
            del ref
        return out

    f._overlay_patched = True
    return f


class _Hook(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname not in _TARGETS:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return None
        exec_orig = spec.loader.exec_module

        def exec_module(module, _exec=exec_orig, _name=fullname):
            _exec(module)
            attr, switch = _TARGETS[_name]
            if os.environ.get(switch) == "1" and hasattr(module, attr):
                setattr(module, attr, _wrap(attr, getattr(module, attr)))
                log(f"installed {_name}.{attr}")  # the line to grep for in every rank's startup log

        spec.loader.exec_module = exec_module
        return spec


if any(os.environ.get(s) == "1" for _, s in _TARGETS.values()):
    sys.meta_path.insert(0, _Hook())
