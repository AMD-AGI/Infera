"""PROTECTED case builder + reference: DSA indexer decode chains of the DSv4.1-Flash D engine (capture replay).

Production path (SGLang 5d521f0d2a srt/layers/attention/dsv4/low_ratio_backend_hip.py, decode): per indexer layer
  plain   (ratio-2 layers 2/8/14; reindex layers while L <= 16,384): aiter_fp4_paged_mqa_logits -> topk_transform_paged_hip
  source  (layer 20, filtered graph): logits -> select_candidate_blocks_hip (+ page8 table) -> topk_transform_paged_hip
  reindex (layers 24-36, filtered, non-page8 pool): logits -> topk_within_candidate_blocks_hip
  page8   (layers 24-36, filtered, page8 pool): topk_within_candidate_blocks_page8 (one call)
Logits: FlyDSL pa_mqa_logits_fp4(_rowgroup) (q 32 heads x 128 fp4 + scales, fp4 index-K pool, head weights);
top-k: JIT HIP topk v2 (k = 512). Only these chains depend on the context length L.

Data: data/idx/idx.<kind>.*.pt chains recorded in the engine by kit/capture/sitecustomize.py (eager run, real
indexer state at the captured B and L): arguments before/after each call and return values; a consumer argument that
was the logits tensor is the marker "__LOGITS__" (the replay feeds whatever the logits step returns, so a candidate
may fuse logits + top-k and never materialize logits). The entry receives the chain dict.
Reference: the production outputs recorded in the engine on the same inputs (mutated index buffers + returned
candidate blocks) - NOT an independent implementation [I: no torch reference of the fp4 paged logits here].
Score per output: int index tensors -> worst-row set recall r over valid (>= 0) entries, as -10 log10(1 - r)
(200 = identical sets; 20 dB = 0.99 recall); float tensors -> SNR. Case value = minimum.
Cold copies: tensors >= 1 MiB (index-K pools, logits scratch) and every output buffer are copied per call.
"""
import importlib
import json
import math
import pathlib

import torch

import wsk  # noqa: E402

DATA = pathlib.Path(__file__).resolve().parent.parent / "data" / "idx"
GATE_CEILING_DB = 20.0   # recall >= 0.99 on the worst row
GATE_DB = GATE_CEILING_DB
KIND_WEIGHT = {"plain": 3, "source": 1, "reindex": 4, "page8": 4}   # calls per step (decode_op_shapes.md rows 11-12)
P90_L = 300_000
CLASS_MODULES = ("sglang.kernels.ops.attention.dsv4.fp4_indexer_hip",
                 "sglang.kernels.ops.attention.dsv4.candidate_blocks_hip")


def _cases():
    out = []
    for p in sorted(DATA.glob("idx.*.pt")) if DATA.is_dir() else []:
        parts = p.name.split(".")              # idx.<kind>.pid<pid>.R<rows>.L<lmax>.<n>.pt
        kind, rows, lmax = parts[1], int(parts[3][1:]), int(parts[4][1:])
        b = max(1, rows // 6)
        cid = f"idx_{kind}_R{rows}_L{lmax}_{parts[5]}"
        out.append({"case_id": cid, "kind": kind, "B": b, "T": rows, "lmax": lmax, "file": p.name,
                    "bin": "S" if b <= 20 else "M", "weight": KIND_WEIGHT.get(kind, 1), "sets": ["full", "forge"]})
    return out


CASES = _cases()


def _revive(v):
    if isinstance(v, dict) and "__dtype__" in v:
        return getattr(torch, v["__dtype__"].split(".")[-1])
    if isinstance(v, dict) and "__repr__" in v:
        raise RuntimeError(f"captured value is not replayable: {v['__repr__']}")
    if isinstance(v, dict) and ("__namedtuple__" in v or "__object__" in v):
        name = v.get("__namedtuple__") or v.get("__object__")
        fields = {k: _revive(x) for k, x in v.items() if not k.startswith("__")}
        for mn in CLASS_MODULES:
            cls = getattr(importlib.import_module(mn), name, None)
            if cls is not None:
                if "__namedtuple__" in v:
                    return cls(**fields)
                obj = cls.__new__(cls)
                obj.__dict__.update(fields)
                return obj
        raise RuntimeError(f"cannot revive {name}")
    if isinstance(v, dict):
        return {k: _revive(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_revive(x) for x in v]
    if isinstance(v, tuple):
        return tuple(_revive(x) for x in v)
    if isinstance(v, torch.Tensor):
        return v.to(wsk.DEV)
    return v


def _tensors(v, acc):
    if isinstance(v, torch.Tensor):
        acc.append(v)
    elif isinstance(v, dict):
        for x in v.values():
            _tensors(x, acc)
    elif isinstance(v, (list, tuple)):
        for x in v:
            _tensors(x, acc)
    return acc


def _load(c):
    return torch.load(DATA / c["file"], map_location="cpu", weights_only=True)


def _same(b, a):
    """Byte equality (torch.equal has no kernel for float4_e2m1fn_x2 / fp8 on CPU)."""
    if b.shape != a.shape or b.dtype != a.dtype:
        return False
    return torch.equal(b.contiguous().view(torch.uint8), a.contiguous().view(torch.uint8))


def _mutated(call):
    """(where, key) of every argument tensor the production call changed."""
    out = []
    for i, (b, a) in enumerate(zip(call["args"], call.get("after_args", []))):
        if isinstance(b, torch.Tensor) and isinstance(a, torch.Tensor) and not _same(b, a):
            out.append(("args", i))
    for k, b in call["kwargs"].items():
        a = call.get("after_kwargs", {}).get(k)
        if isinstance(b, torch.Tensor) and isinstance(a, torch.Tensor) and not _same(b, a):
            out.append(("kwargs", k))
    return out


def cold_bytes(c):
    ch = _load(c)
    return sum(t.numel() * t.element_size() for t in _tensors([ch.get("logits"), ch["consumers"]], [])
               if t.numel() * t.element_size() >= 2**20)


def _copy_big(v, k, memo):
    if isinstance(v, torch.Tensor):
        if v.numel() * v.element_size() >= 2**20 and k:
            key = id(v)
            if key not in memo:
                memo[key] = v.clone()
            return memo[key]
        return v
    if isinstance(v, dict):
        return {x: _copy_big(y, k, memo) for x, y in v.items()}
    if isinstance(v, list):
        return [_copy_big(y, k, memo) for y in v]
    if isinstance(v, tuple):
        return type(v)(*[_copy_big(y, k, memo) for y in v]) if hasattr(v, "_fields") else tuple(
            _copy_big(y, k, memo) for y in v)
    return v


def build(c, n):
    ch = _load(c)
    base = {"kind": ch["kind"], "logits": None if ch.get("logits") is None else
            {"fn": ch["logits"]["fn"], "args": _revive(ch["logits"]["args"]), "kwargs": _revive(ch["logits"]["kwargs"])},
            "consumers": [{"fn": x["fn"], "args": _revive(x["args"]), "kwargs": _revive(x["kwargs"]),
                           "mutated": _mutated(x)} for x in ch["consumers"]]}
    copies = []
    for i in range(n):
        memo = {}
        cp = _copy_big(base, i, memo)
        # every mutated output buffer is per copy (no cross-copy write-after-write)
        for con in cp["consumers"]:
            con["before"] = {}
            for where, key in con["mutated"]:
                con[where][key] = con[where][key].clone()
                con["before"][f"{where}:{key}"] = con[where][key].clone()
        copies.append({"chain": cp})
    return copies


def pre_replay(copies):
    """Graph guard hook: restore every caller-initialised output buffer to its recorded pre-call contents."""
    for cp in copies:
        for con in cp["chain"]["consumers"]:
            for where, key in con["mutated"]:
                con[where][key].copy_(con["before"][f"{where}:{key}"])


def reference(c, inp):
    ch = _load(c)
    outs = []
    for x in ch["consumers"]:
        for where, key in _mutated(x):
            outs.append(x["after_" + where][key])
        outs += [t for t in _tensors(x.get("ret"), [])]
    return outs


def _recall_db(ref, out):
    ref, out = ref.long().cpu(), out.long().cpu()
    if ref.shape != out.shape:
        return float("-inf")
    if ref.dim() == 1:
        ref, out = ref[:, None], out[:, None]
    worst = 1.0
    for r, o in zip(ref.reshape(ref.shape[0], -1), out.reshape(out.shape[0], -1)):
        rs = set(r[r >= 0].tolist())
        if not rs:
            continue
        os_ = set(o[o >= 0].tolist())
        worst = min(worst, len(rs & os_) / len(rs))
    return 200.0 if worst >= 1.0 else -10 * math.log10(max(1e-20, 1 - worst))


def score(c, inp, out, ref):
    if len(out) != len(ref):
        return {"arity": float("-inf")}
    s = {}
    for i, (o, r) in enumerate(zip(out, ref)):
        if not isinstance(o, torch.Tensor):
            s[f"out{i}"] = float("-inf")
        elif r.is_floating_point():
            s[f"out{i}"] = wsk.snr_db(r.to(o.device).float(), o.float())
        else:
            s[f"out{i}"] = _recall_db(r, o)
    return s


def describe():
    return json.dumps([{k: c[k] for k in ("case_id", "kind", "T", "lmax")} for c in CASES], indent=1)
