"""Protected workset driver core for the dsv41 decode-op worksets (forge2, 2026-12-02; from forge's 21:04Z draft).

PROTECTED: Forge must not edit this file (sha256 recorded in workset.yaml). It is the only instrument of the workset:
correctness against an independent fp32 torch reference and cold-cache CUDA-graph timing.

Rules carried from the prior decode KF (dsv41_kf_20261120 notes):
  N4/N12  time the kernel only: the timed graph holds only `entry(**inputs)` calls; no packing/copies of outputs.
  N16     cold cache: every tensor the model reads cold (weights, KV pools) has N distinct copies, one graph holds the
          N calls (call i on copy i), N >= 2 x (256 MiB MALL + 32 MiB L2) / cold bytes per call (floor 4, cap 512).
  N13/N17 the entry point dispatch lives in the editable kernel file; this driver is protected.
  N14/N18 cases cover every graph bucket of both batch bins.
  guard   after capture all outputs are poisoned, the graph replayed once, and every copy must equal its eager result
          (bit-equal, or finite with SNR >= min(60 dB, gate + 10 dB) vs eager: reductions whose order may differ, atomics).
Gate: `gate.json` next to the op module (written by make_ws.py seal after the anchor run) overrides op.GATE_DB.

CLI (forge-loop driver contract, skill assets/workset_driver.py.in):
  forge_driver.py [--shape CASE_ID=<id>] [--impl PATH]            -> case_snr / case_allclose lines, SNR:, allclose:
  forge_driver.py --bench-mode [--shape ...] [--impl PATH]         -> case_ms: <id> <ms> lines, mean_ms:
  extra: --set forge|full|secondary (default forge), --json OUT, --groups G, --iters I
Env: WSK_DEVICE (default cuda; cpu only for the local reference unit tests).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import pathlib
import statistics
import sys

MALL_BYTES = 256 * 2**20
L2_BYTES = 8 * 4 * 2**20
CACHE_BYTES = MALL_BYTES + L2_BYTES
MAX_COPIES = 512
MIN_ITERS = 10
GUARD_SNR_DB = 60.0
GUARD_MARGIN_DB = 10.0
DEV = os.environ.get("WSK_DEVICE", "cuda")


def n_copies(cold_bytes: int) -> int:
    return int(min(MAX_COPIES, max(4, math.ceil(2 * CACHE_BYTES / max(1, cold_bytes)))))


def case_seed(case_id: str, copy: int) -> int:
    return int(hashlib.sha256(f"{case_id}:{copy}".encode()).hexdigest()[:8], 16)


def gen(seed: int):
    import torch
    return torch.Generator(device=DEV).manual_seed(seed)


def load_module(path: pathlib.Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def gate_db(op) -> float:
    p = pathlib.Path(op.__file__).with_name("gate.json")
    if p.is_file():
        return float(json.loads(p.read_text())["gate_db"])
    return float(op.GATE_DB)


def snr_db(ref, out) -> float:
    r = ref.double().flatten()
    o = out.double().flatten()
    if r.shape != o.shape:
        return float("-inf")
    if not bool(o.isfinite().all()):
        return float("-inf")
    noise = (r - o).pow(2).sum().item()
    sig = r.pow(2).sum().item()
    if noise == 0:
        return 200.0
    return 10 * math.log10(max(sig, 1e-300) / noise)


def _as_list(o):
    if isinstance(o, (list, tuple)):
        return list(o)
    return [o]


def _poison(t):
    import torch
    if t.is_floating_point() and t.dtype.itemsize >= 2:
        t.fill_(float("nan"))
    else:
        t.view(torch.uint8).fill_(0xA5)


def _same(a, b, gate, guard_db=None) -> bool:
    import torch
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
        return True
    if not a.is_floating_point() and a.dim() >= 1 and a.dtype in (torch.int16, torch.int32, torch.int64):
        # unordered index sets (top-k "rows unordered"): equal as sorted rows
        return torch.equal(torch.sort(a, dim=-1).values, torch.sort(b, dim=-1).values)
    if not a.is_floating_point() or a.dtype.itemsize < 2:
        return False
    # atomics in the incumbent itself (MoE stage 2 "atomic" kernels: eager vs eager 55-58 dB, 07:05Z v3-233) make a
    # fixed 60 dB bar fail the production kernel; the bar is the gate + 10 dB, at most 60 dB (template sec. 5.3)
    bar = guard_db if guard_db is not None else min(GUARD_SNR_DB, gate + GUARD_MARGIN_DB)
    return snr_db(a.float(), b.float()) >= bar


def bench(call, copies, groups, iters, warmup=3, gate=GUARD_SNR_DB, pre_replay=None, guard_db=None):
    import torch
    torch.cuda.synchronize()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(max(1, warmup)):
            for c in copies:
                call(c)
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    eager = [[t.clone() for t in _as_list(call(c))] for c in copies]
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    outs = []
    with torch.cuda.graph(g):
        for c in copies:
            outs.append(_as_list(call(c)))
    if pre_replay is not None:
        # outputs that are caller-initialised input buffers (indexer: page/raw index buffers pre-filled with -1):
        # the op restores their pre-call contents instead of poisoning; an empty graph still leaves them != eager
        pre_replay(copies)
    else:
        for lst in outs:
            for t in lst:
                _poison(t)
    torch.cuda.synchronize()
    g.replay()
    torch.cuda.synchronize()
    for i, (e, o) in enumerate(zip(eager, outs)):
        if len(e) != len(o) or not all(_same(a, b, gate, guard_db) for a, b in zip(e, o)):
            raise RuntimeError(f"graph guard: copy {i} replay != eager (empty graph, cross-copy reuse or "
                               f"nondeterminism beyond {guard_db if guard_db is not None else min(GUARD_SNR_DB, gate + GUARD_MARGIN_DB)} dB)")
    del eager
    for _ in range(3):
        g.replay()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    per = []
    n = len(copies)
    for _ in range(groups):
        torch.cuda.synchronize()
        s.record()
        for _ in range(iters):
            g.replay()
        e.record()
        e.synchronize()
        per.append(s.elapsed_time(e) / (iters * n))
    del g, outs
    m = statistics.median(per)
    rsd = statistics.pstdev(per) / statistics.fmean(per)
    return {"ms": m, "per_group_ms": per, "rsd": rsd, "copies": n}


def score_case(op, c, inp, out, ref):
    """op.score returns a float or {output_name: snr_db}; the case value is the minimum."""
    s = op.score(c, inp, out, ref)
    if isinstance(s, dict):
        return (min(s.values()) if s else float("-inf")), {k: round(v, 3) for k, v in s.items()}
    return s, {}


def main(op, kernel_rel: str, operator_id: str):
    import torch
    here = pathlib.Path(__file__).resolve().parent          # operators/<op>/scripts
    root = here.parents[2]                                    # workset root
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", default="")
    ap.add_argument("--impl")
    ap.add_argument("--bench-mode", action="store_true")
    ap.add_argument("--profile-run", action="store_true")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--groups", type=int, default=5)
    ap.add_argument("--set", default=os.environ.get("WSK_SET", "forge"), choices=["forge", "full", "secondary"])
    ap.add_argument("--json")
    ap.add_argument("--operator")      # accepted for run_*.sh compatibility
    ap.add_argument("--timing")        # accepted, ignored (always rotated cuda graph replay)
    a = ap.parse_args()
    if a.impl:
        impl_path = pathlib.Path(a.impl)
    elif root.name == ".infera_forge_workset":
        impl_path = root.parent / kernel_rel             # forge runs the driver bare (notes N3)
    else:
        impl_path = here / "baseline_entry.py"
    impl_path = impl_path.resolve()
    impl = load_module(impl_path, "wsk_impl_" + hashlib.sha1(str(impl_path).encode()).hexdigest()[:8])
    sel = a.shape.split("=", 1)[1] if "=" in a.shape else (a.shape or None)
    cases = [c for c in op.CASES if (sel is None and a.set in c["sets"]) or c["case_id"] == sel]
    if not cases:
        print(f"no case matches {a.shape!r} in set {a.set}", file=sys.stderr)
        return 2
    gate = gate_db(op)
    print(f"impl: {impl_path}")
    rows = []
    rc = 0
    if not (a.bench_mode or a.profile_run):
        worst = float("inf")
        allok = True
        for c in cases:
            inp = op.build(c, 1)[0]
            out = _as_list(impl.entry(**inp))
            torch.cuda.synchronize()
            ref = op.reference(c, inp)
            s, detail = score_case(op, c, inp, out, ref)
            ok = bool(s >= gate)
            allok &= ok
            worst = min(worst, s)
            rows.append({"case_id": c["case_id"], "bin": c["bin"], "snr_db": round(s, 3), "allclose": ok,
                         "outputs": detail})
            print(f"case_snr: {c['case_id']}={s:.3f}")
            print(f"case_allclose: {c['case_id']}={ok}")
            if detail:
                print(f"#   {c['case_id']} " + " ".join(f"{k}={v}" for k, v in detail.items()), file=sys.stderr)
            del inp, out, ref
            torch.cuda.empty_cache()
        print(f"SNR: {worst:.3f} dB")
        print(f"allclose: {allok}")
        rc = 0 if allok else 1
        payload = {"mode": "correctness", "impl": str(impl_path), "gate_db": gate, "passed": allok,
                   "operators": [{"operator_id": operator_id, "shapes": rows}]}
    else:
        tot = 0.0
        for c in cases:
            copies = op.build(c, n_copies(op.cold_bytes(c)))
            if a.profile_run:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                    for _ in range(3):
                        impl.entry(**copies[0])
                    torch.cuda.synchronize()
                print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))
                return 0
            iters = a.iters or max(MIN_ITERS, min(50, int(2000 / max(1, len(copies)))))
            r = bench(lambda inp: impl.entry(**inp), copies, a.groups, iters, a.warmup, gate,
                      getattr(op, "pre_replay", None), gate if getattr(op, "GUARD_EQUALS_GATE", False) else None)
            rows.append({"case_id": c["case_id"], "bin": c["bin"], "B": c["B"], "weight": c["weight"],
                         "weighted_mean_ms": r["ms"], "rsd": round(r["rsd"], 5), "copies": r["copies"],
                         "iters": iters, "per_group_ms": r["per_group_ms"]})
            print(f"case_ms: {c['case_id']} {r['ms']:.6f}")
            print(f"#   {c['case_id']} copies={r['copies']} iters={iters} rsd={r['rsd']:.4f}", file=sys.stderr)
            tot += r["ms"]
            del copies
            torch.cuda.empty_cache()
        print(f"mean_ms: {tot / len(cases):.6f}")
        payload = {"mode": "performance", "impl": str(impl_path), "timing": "cuda_graph_replay_rotated_copies",
                   "operators": [{"operator_id": operator_id, "shapes": rows}], "passed": True}
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(payload, indent=1))
    return rc
