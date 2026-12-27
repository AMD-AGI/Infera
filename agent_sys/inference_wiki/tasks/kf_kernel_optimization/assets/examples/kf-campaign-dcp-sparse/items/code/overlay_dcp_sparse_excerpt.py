"""Excerpt: the DCP sparse-MLA hook of the GLM-5.2 kernel overlay (desensitized copy).

What: replaces sglang's triton_sparse_mla_decode_splitk (module sglang.kernels.ops.attention.dsa.triton_sparse_mla_decode,
sglang 93034eba91) with the KF candidate's function of the same name, only on the DCP call shape (return_lse=True and
`lengths` given = DeepseekSparseAttnBackend._forward_triton_dcp), 64 heads, d_v 512, kv_splits not forced, top-k 2048.
Everything else calls the original.
How it is loaded: a sitecustomize.py first on PYTHONPATH installs a meta-path finder that runs _patch_dcp_sparse right after
the target module is imported (see handoff kf-overlay-integration for the full mechanism). Switch INFERA_KERNEL_DCP_SPARSE=1.
In the original overlay the env prefix, the module name and the log prefix carried the owner's name; here they are
INFERA_KERNEL_*, infera_kernels and [infera-kernels] (the names used by the integrated overlay, handoff kf-overlay-integration).

Notes (code read of this hook + the candidate):
  * There is NO forward-mode gate (the DPA sparse hook has one). Draft decode calls with 1..96 rows also reach the KF
    function; inside it, the wide KF path engages only when rows * (64 // 64) >= num_cu // 2 (= 128 rows on a 256-CU
    MI355X), otherwise the candidate runs its unchanged split-K path. The engagement log therefore says "-> KF" for every
    row count, while the new code runs only for rows >= 128 (all-rows sweep: x1.00 at rows <= 96, x1.45-1.91 at >= 144).
  * workspace=None: the KF launcher keeps its own grow-only split-K buffers because its layout may differ from the
    backend's workspace.
  * CHECK compares KF vs original once, on the first eligible call outside graph capture (sglang's pre-capture warm-up,
    i.e. dummy inputs) - weak evidence; the kernel-level checks are the real correctness evidence.
"""
import os

_ON = {k: os.environ.get(f"INFERA_KERNEL_{k}", "0") == "1" for k in ("DCP_SPARSE", "DCP_INDEXER")}
_CHECK = os.environ.get("INFERA_KERNEL_CHECK", "1") == "1"
FORCE_ORIG = False      # kernel-level A/B in one process: route every call to the original
_disabled = set()       # kernels whose KF path raised once: original from then on
_stats = {}


def log(msg):
    import sys
    print(f"[infera-kernels] pid={os.getpid()} {msg}", file=sys.stderr, flush=True)


def _count(key, limit=3):
    n = _stats.get(key, 0) + 1
    _stats[key] = n
    return n <= limit


def _capturing():
    import torch
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _guard(kind, fn, fallback):
    """Run the KF path; on any exception log it once, disable this kernel and run the original."""
    try:
        return fn()
    except Exception as e:
        _disabled.add(kind)
        log(f"KF {kind} RAISED {type(e).__name__}: {e} -> disabled, using the original from now on")
        return fallback()


def _snr(ref, x):
    import math
    ref, x = ref.float(), x.float()
    n = ((x - ref) ** 2).mean().item()
    s = (ref ** 2).mean().item()
    return 100.0 if n == 0 else 10 * math.log10(max(s, 1e-30) / n)


def _load(name):
    """Load the candidate file shipped next to this module (kf_dcp_sparse.py = KF iter5 6af13db6 source)."""
    import importlib.util
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location(f"infera_kernels.{name}", os.path.join(here, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _patch_dcp_sparse(mod):
    orig = mod.triton_sparse_mla_decode_splitk
    cand = _load("kf_dcp_sparse").triton_sparse_mla_decode_splitk
    checked = []

    def triton_sparse_mla_decode_splitk(q_nope, q_rope, kv, indices, sm_scale, d_v=512, kv_splits=None,
                                        workspace=None, return_lse=False, lengths=None):
        rows, heads = q_nope.shape[0], q_nope.shape[1]
        ok = (not FORCE_ORIG and "dcp_sparse" not in _disabled and return_lse and lengths is not None
              and heads == 64 and d_v == 512 and kv_splits is None and indices.shape[-1] == 2048)
        if _count(f"dcp_sparse:{ok}:{rows}", 1):
            log(f"dcp_sparse rows={rows} heads={heads} lse={return_lse} lengths={lengths is not None} -> "
                f"{'KF' if ok else 'orig'}{' (capture)' if _capturing() else ''}")
        args = dict(q_nope=q_nope, q_rope=q_rope, kv=kv, indices=indices, sm_scale=sm_scale, d_v=d_v,
                    kv_splits=kv_splits, workspace=workspace, return_lse=return_lse, lengths=lengths)
        if not ok:
            return orig(**args)
        # the KF launcher keeps its own grow-only split-K buffers (layout may differ from the backend's workspace)
        out = _guard("dcp_sparse", lambda: cand(**dict(args, workspace=None)), lambda: orig(**args))
        if _CHECK and not checked and not _capturing():
            checked.append(1)
            try:
                ro, rl = orig(**args)
                o, l = out
                log(f"CHECK dcp_sparse rows={rows}: snr(KF vs orig)={_snr(ro, o):.2f} dB "
                    f"lse maxabs={(rl - l).abs().max().item():.4g}")
            except Exception as e:  # a failed comparison must never take the server down
                log(f"CHECK failed: {type(e).__name__}: {e}")
        return out

    mod.triton_sparse_mla_decode_splitk = triton_sparse_mla_decode_splitk
    log("patched triton_sparse_mla_decode_splitk")


# import-hook registration (the full overlay maps module name -> list of patch functions)
_TARGETS = {}
if _ON["DCP_SPARSE"]:
    _TARGETS["sglang.kernels.ops.attention.dsa.triton_sparse_mla_decode"] = [_patch_dcp_sparse]
