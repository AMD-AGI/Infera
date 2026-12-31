"""Routing / indexer call capture for the dsv41 decode KF worksets (forge2, 2026-12-03). Active only when
MAINTAINER_KFCAP_DIR is set; put this directory first on PYTHONPATH of the SGLang (tool3 or D engine) process.
Pattern: measure/capture/sitecustomize.py (patch the module attribute where callers resolve it, chain the image's
sitecustomize).

MoE routing: wraps aiter.fused_moe.fused_moe (SGLang moe_runner/aiter.py imports it lazily, so the patched attribute
is what it calls). For the TARGET model only (w1 with 96 local experts; the draft has 32) it keeps, per row count R,
every call (up to MAINTAINER_KFCAP_MOE_MAX, default 30000): rows, topk_ids int16, topk_weight fp16 (host copies; run with CUDA
graphs DISABLED - under graph replay the Python wrapper only sees capture-time dummies), flushed every 200 calls to
route.pid<pid>.<seq>.pt (eager row counts vary step to step: 06:20Z node-A run 1 wrote none with a per-row quota).
Convert with route_convert.py.

Indexer: wraps the decode-path names in sglang/srt/layers/attention/dsv4/low_ratio_backend_hip.py (where the backend
resolves them) and records CHAINS: an aiter_fp4_paged_mqa_logits call plus every hooked consumer that follows it in
the same layer (topk_transform_paged_hip, select_candidate_blocks_hip, topk_within_candidate_blocks_hip); a consumer
argument that IS the logits tensor is stored as the marker "__LOGITS__", so a replay may fuse logits + top-k. The
fused page8 reindex path (topk_within_candidate_blocks_page8) is a one-call chain. Per call: arguments before (host
copies; the index-K pools are per layer, sized by the KV capacity: check disk) and after (mutated outputs) and the
return value. First MAINTAINER_KFCAP_IDX_N (default 2) chains per (kind, rows, power-of-2 bucket of the max compressed
length) -> idx.<kind>.pid<pid>.R<rows>.L<maxlen>.<n>.pt. Decode calls only (is_decode False = prefill: skipped);
MAINTAINER_KFCAP_IDX_ROWS (comma list of row counts T) limits which batch sizes are recorded. Never records weights.
"""
import os
import sys

_OWNER_TAG = os.environ.get("OWNER_TAG", "maintainer")  # log tag only; configurable

_OUT = os.environ.get("MAINTAINER_KFCAP_DIR")
_MOE_MAX = int(os.environ.get("MAINTAINER_KFCAP_MOE_MAX", "30000"))
_IDX_N = int(os.environ.get("MAINTAINER_KFCAP_IDX_N", "2"))
_IDX_ROWS = {int(x) for x in os.environ.get("MAINTAINER_KFCAP_IDX_ROWS", "").split(",") if x.strip()}
_IDX_FNS = ["aiter_fp4_paged_mqa_logits", "topk_transform_paged_hip", "select_candidate_blocks_hip",
            "topk_within_candidate_blocks_hip", "topk_within_candidate_blocks_page8"]
_SITES = {"aiter.fused_moe": ["fused_moe"],
          "sglang.srt.layers.attention.dsv4.low_ratio_backend_hip": [f for f in _IDX_FNS if f]}


class _Skip(Exception):
    pass


def _setup():
    import importlib.abc
    import importlib.machinery
    import pathlib

    out = pathlib.Path(_OUT)
    out.mkdir(parents=True, exist_ok=True)
    route = {}

    def capturing():
        try:
            import torch
            return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        except Exception:
            return False
    idx_seen = {}

    def host(v):
        import torch
        if isinstance(v, torch.dtype):
            return {"__dtype__": str(v)}
        if isinstance(v, torch.Tensor):
            return v.detach().to("cpu", copy=True)
        if hasattr(v, "_asdict"):
            return {"__namedtuple__": type(v).__name__, **{k: host(x) for k, x in v._asdict().items()}}
        if isinstance(v, (list, tuple)):
            return type(v)(host(x) for x in v)
        if isinstance(v, dict):
            return {k: host(x) for k, x in v.items()}
        if hasattr(v, "__dict__") and not callable(v):
            return {"__object__": type(v).__name__, **{k: host(x) for k, x in vars(v).items()}}
        if isinstance(v, torch.dtype):
            return {"__dtype__": str(v)}
        if v is None or isinstance(v, (bool, int, float, str)):
            return v
        return {"__repr__": repr(v)}          # not replayable; keeps the file loadable with weights_only=True

    moe_buf = []
    moe_n = [0, 0]                      # calls recorded, files written

    def wrap_moe(fn):
        """Every TARGET-model call (w1 with 96 local experts) is recorded: rows, topk ids (int16), weights (fp16);
        flushed every 200 calls (eager rows vary step to step, so no per-row-count quota). Cap _MOE_MAX calls."""
        def wrapped(*args, **kwargs):
            try:
                import torch
                w1 = kwargs.get("w1", args[1] if len(args) > 1 else None)
                ids = kwargs.get("topk_ids", args[4] if len(args) > 4 else None)
                wts = kwargs.get("topk_weight", args[3] if len(args) > 3 else None)
                if (w1 is not None and ids is not None and w1.shape[0] == 96 and ids.dim() == 2
                        and moe_n[0] < _MOE_MAX and not capturing()):
                    moe_buf.append((int(ids.shape[0]), ids.detach().to("cpu", torch.int16),
                                    wts.detach().to("cpu", torch.float16)))
                    moe_n[0] += 1
                    if len(moe_buf) >= 200:
                        _flush_moe()
            except Exception as exc:
                sys.stderr.write(f"[{_OWNER_TAG}-kfcap] moe record failed {exc!r}\n")
            return fn(*args, **kwargs)
        wrapped.__wrapped__ = fn
        return wrapped

    def _flush_moe():
        import torch
        if not moe_buf:
            return
        torch.save({"rows": [r for r, _, _ in moe_buf], "topk_ids": [a for _, a, _ in moe_buf],
                    "topk_weight": [b for _, _, b in moe_buf]}, out / f"route.pid{os.getpid()}.{moe_n[1]:05d}.pt")
        moe_n[1] += 1
        moe_buf.clear()

    chain = {}

    def _rows_len(args, kwargs):
        import torch
        rows, lens = -1, None
        for v in list(args) + list(kwargs.values()):
            if isinstance(v, torch.Tensor) and v.dim() >= 2 and rows < 0:
                rows = int(v.shape[0])
        for k in ("c4_seq_lens", "seq_lens"):
            if isinstance(kwargs.get(k), torch.Tensor):
                lens = kwargs[k]
        if lens is None and len(args) > 1 and isinstance(args[1], torch.Tensor) and args[1].dim() == 1:
            lens = args[1]
        lmax = int(lens.max().item()) if lens is not None and lens.numel() else -1
        return rows, lmax

    def _save_chain():
        import torch
        c = chain.get("cur")
        if not c or not c["consumers"] and c["kind"] != "page8":
            return
        names = [x["fn"] for x in c["consumers"]]
        kind = c["kind"] if c["kind"] == "page8" else (
            "source" if "select_candidate_blocks_hip" in names else
            "reindex" if "topk_within_candidate_blocks_hip" in names else "plain")
        key = (kind, c["rows"], max(c["lmax"], 0).bit_length())
        n = idx_seen.get(key, 0)
        if n >= _IDX_N:
            return
        idx_seen[key] = n + 1
        try:                            # one process per key across the DP ranks (the pools are GBs per file)
            os.close(os.open(out / f".claim.{kind}.R{c['rows']}.B{key[2]}.{n}", os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            return
        c["kind"] = kind
        torch.save(c, out / f"idx.{kind}.pid{os.getpid()}.R{c['rows']}.L{c['lmax']}.{n}.pt")

    def _mark(v, ptr):
        import torch
        if isinstance(v, torch.Tensor) and ptr is not None and v.data_ptr() == ptr:
            return "__LOGITS__"
        return host(v)

    def wrap_idx(name, fn):
        """Record around the call; the production call itself runs exactly once, outside any recording try."""
        def wrapped(*args, **kwargs):
            import torch
            if capturing():
                return fn(*args, **kwargs)
            pre = None
            try:
                if name == "aiter_fp4_paged_mqa_logits":
                    _save_chain()
                    chain["cur"] = None
                    rows, lmax = _rows_len(args, kwargs)
                    if kwargs.get("is_decode") is False or (_IDX_ROWS and rows not in _IDX_ROWS):
                        raise _Skip()          # prefill/extend or an unselected row count: no chain
                    pre = {"kind": "logits", "rows": rows, "lmax": lmax,
                           "logits": {"fn": name, "args": host(list(args)), "kwargs": host(dict(kwargs))},
                           "consumers": []}
                elif name == "topk_within_candidate_blocks_page8":
                    _save_chain()
                    chain["cur"] = None
                    rows, lmax = _rows_len(args, kwargs)
                    if kwargs.get("is_decode") is False or (_IDX_ROWS and rows not in _IDX_ROWS):
                        raise _Skip()
                    pre = {"fn": name, "args": host(list(args)), "kwargs": host(dict(kwargs)), "rows": rows,
                           "lmax": lmax}
                elif chain.get("cur") is not None:
                    ptr = chain["cur"].get("logits_ptr")
                    pre = {"fn": name, "args": [_mark(v, ptr) for v in args],
                           "kwargs": {k: _mark(v, ptr) for k, v in kwargs.items()}}
            except _Skip:
                pre = None
            except Exception as exc:
                sys.stderr.write(f"[{_OWNER_TAG}-kfcap] idx record {name} failed {exc!r}\n")
                pre = None
            res = fn(*args, **kwargs)
            if pre is None:
                return res
            try:
                if name == "aiter_fp4_paged_mqa_logits":
                    pre["logits_ptr"] = res.data_ptr() if isinstance(res, torch.Tensor) else None
                    chain["cur"] = pre
                elif name == "topk_within_candidate_blocks_page8":
                    rows, lmax = pre.pop("rows"), pre.pop("lmax")
                    pre.update(after_args=host(list(args)), after_kwargs=host(dict(kwargs)), ret=host(res))
                    chain["cur"] = {"kind": "page8", "rows": rows, "lmax": lmax, "logits": None, "consumers": [pre]}
                    _save_chain()
                    chain["cur"] = None
                else:
                    ptr = chain["cur"].get("logits_ptr")
                    pre.update(after_args=[_mark(v, ptr) for v in args],
                               after_kwargs={k: _mark(v, ptr) for k, v in kwargs.items()}, ret=host(res))
                    chain["cur"]["consumers"].append(pre)
            except Exception as exc:
                sys.stderr.write(f"[{_OWNER_TAG}-kfcap] idx record {name} (after) failed {exc!r}\n")
            return res
        wrapped.__wrapped__ = fn
        return wrapped

    import atexit
    atexit.register(_save_chain)
    atexit.register(_flush_moe)

    def patch(module):
        for name in _SITES.get(module.__name__, []):
            fn = getattr(module, name, None)
            # our own marker, not __wrapped__: aiter's fused_moe is already functools-wrapped (@drop_presort_on_error),
            # so a __wrapped__ test skipped it (06:3xZ node-A: zero routing records)
            if fn is None or getattr(fn, "_kfcap_hooked", False):
                continue
            w = wrap_moe(fn) if name == "fused_moe" else wrap_idx(name, fn)
            w._kfcap_hooked = True
            setattr(module, name, w)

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
        sys.stderr.write(f"[{_OWNER_TAG}-kfcap] setup failed {_e!r}\n")

try:
    import runpy
    if os.path.isfile("/usr/lib/python3.12/sitecustomize.py"):
        runpy.run_path("/usr/lib/python3.12/sitecustomize.py", run_name="sitecustomize_chained")
except Exception as _e:
    sys.stderr.write(f"[{_OWNER_TAG}-kfcap] chained sitecustomize failed {_e!r}\n")
