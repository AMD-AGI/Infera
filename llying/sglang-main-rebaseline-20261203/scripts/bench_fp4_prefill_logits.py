#!/usr/bin/env python3
"""1-GPU bench of the FP4 DSA prefill indexer logits call, old (patches-fp4idx-tk) vs new (patches-fp4idx-tk2).

Runs in the sglang container with the prefill role's mounts of config/B0bestixpggdf-fp4idx-tk2.env (the new
fp4_index_hip.py at its package path) and patches-fp4idx-tk's fp4_index_hip.py mounted at --old-module
(bench_fp4_prefill_logits.sh does both).

  old  fp4_ragged_mqa_logits of patches-fp4idx-tk: one AITER launch + one table + one schedule per request run of
       each row chunk, tables rebased to the request's first page
  new  fp4_ragged_mqa_logits of patches-fp4idx-tk2: one AITER launch per row chunk over a single table of all the
       staged pages, CTAs moved to their row's first 256-key chunk; the schedule is built on the device and kept for
       the batch's other layers; --parallel-units sweeps the CTA budget (0 = the old max(4096, rows))

A case is a ragged prefill batch: --rows query rows split over N requests (--requests), each with a cached prefix
(log-uniform in [--prefix-min, --prefix-max], seeded; "prod" = PP0's trace shape, 1 request, 8192 rows over a
445k-key prefix), keys back to back as fp4_dcp_gather_index_k stages them, row r of request i scoring keys
[K_i, K_i + prefix_i + t + 1). Rows are chunked as Indexer._get_topk_ragged does on ROCm (2 GiB logits budget):
the chunk loop passes the batch's plans dict, the whole-batch call none (and ks_cpu, as production).

Per path and case, --batches batches of --layers indexer layers each; per layer: CUDA-event time around the Python
calls (gpu_ms), host issue time of the calls (host_ms), and wall time to torch.cuda.synchronize (wall_ms); layer 0
(plans built) is reported apart from the rest (plans hit). Logits must be bit-identical to old on every row's
valid window [ks, ke) (checked on every chunk of the first batch).

  python3 bench_fp4_prefill_logits.py                                    # prod + 1,4,16,64 requests
  python3 bench_fp4_prefill_logits.py --requests prod --parallel-units 0,4096,8192,16384,32768,65536
Exit: 0 ok, 1 logits differ, 2 no AITER FP4 kernels / old module missing.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import os
import statistics
import sys
import time

import torch

HEADS, DIM, PAGE = 32, 128, 64
ROCM_LOGITS_BUDGET = 2**31 - 1  # mqa_logits_utils.MQA_LOGITS_MAX_BYTES_ROCM
STATIC_SKIP_ELEMS = 8_000_000  # mqa_logits_utils.MQA_LOGITS_STATIC_SKIP_ELEMS
PROD_PREFIX = 437_000  # PP0 trace, first step: 13906 x 32 = 445k keys incl. the 8192 new rows


def log(msg: str) -> None:
    print(msg, flush=True)


def load_old(path: str):
    spec = importlib.util.spec_from_file_location("fp4_index_hip_old", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def build_case(args, spec: str, gen, f4):
    """Ragged prefill batch: (name, keys, q payload/scale, bf16 weights, ks, ke, ks_cpu, prefixes)."""
    R = args.rows
    dev = "cuda"
    if spec == "prod":
        prefixes, extends = [PROD_PREFIX], [R]
    else:
        n = int(spec)
        assert 1 <= n <= R
        rnd = torch.Generator().manual_seed(args.seed * 1000 + n)
        lo, hi = math.log(args.prefix_min), math.log(args.prefix_max)
        prefixes = [int(math.exp(lo + (hi - lo) * torch.rand(1, generator=rnd).item())) for _ in range(n)]
        cut = sorted(torch.randperm(R - 1, generator=rnd)[: n - 1].add(1).tolist())
        extends = [b - a for a, b in zip([0, *cut], [*cut, R])]
    ks_l, ke_l, base = [], [], 0
    for p, e in zip(prefixes, extends):
        ks_l += [base] * e
        ke_l += [base + p + t + 1 for t in range(e)]
        base += p + e
    N = base
    ks = torch.tensor(ks_l, dtype=torch.int32, device=dev)
    ke = torch.tensor(ke_l, dtype=torch.int32, device=dev)
    # keys: random bf16 index-K quantized into pages in order, as stage_fp4_index_k_rows leaves them
    pages = max(-(-N // PAGE), 1)
    payload = torch.empty(pages, f4.PAYLOAD_PAGE_BYTES, dtype=torch.uint8, device=dev)
    scale = torch.empty(pages, f4.SCALE_PAGE_BYTES, dtype=torch.uint8, device=dev)
    step = 1 << 20
    for s in range(0, N, step):
        e = min(N, s + step)
        k = torch.randn(e - s, DIM, generator=gen, device=dev).to(torch.bfloat16)
        f4.store_fp4_index_k(k, payload, scale, torch.arange(s, e, device=dev))
    keys = f4.Fp4IndexKeys(payload, scale, N)
    q = torch.randn(R, HEADS, DIM, generator=gen, device=dev).to(torch.bfloat16)
    gate = torch.randn(R, HEADS, generator=gen, device=dev).to(torch.bfloat16)
    q4, w = f4.indexer_q_fp4_head_gate(q, gate, 1.0, torch.bfloat16)
    del q, gate
    return dict(
        name=spec, keys=keys, q4=q4, w=w.squeeze(-1), ks=ks, ke=ke, ks_cpu=ks.cpu(),
        prefixes=prefixes, extends=extends, N=N,
    )


def chunks_of(args, R: int, N: int):
    budget = min(args.budget_bytes, ROCM_LOGITS_BUDGET)
    need_chunk = R * N >= STATIC_SKIP_ELEMS and R * N * 4 > budget
    max_rows = min(R, max(1, budget // (N * 4))) if need_chunk else R
    return need_chunk, [(s, min(R, s + max_rows)) for s in range(0, R, max_rows)]


def run_layer(fn, case, need_chunk, chunks, plans, ks, ke):
    """One indexer layer's logits calls, as Indexer._get_topk_ragged issues them (logits dropped)."""
    if not need_chunk:
        fn(case, 0, case["q4"].shape[0], None, ks, ke)
        return
    for s, e in chunks:
        fn(case, s, e, plans, ks[s:e], ke[s:e])


def time_path(args, fn, case, need_chunk, chunks):
    first, rest = [], []
    for _ in range(args.batches):
        # a new batch: new metadata tensors (the whole-batch call keys its plan on them) and plans dict
        ks, ke, plans = case["ks"].clone(), case["ke"].clone(), {}
        for layer in range(args.layers):
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            t0 = time.perf_counter()
            e0.record()
            run_layer(fn, case, need_chunk, chunks, plans, ks, ke)
            e1.record()
            t1 = time.perf_counter()
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            m = (e0.elapsed_time(e1), (t1 - t0) * 1e3, (t2 - t0) * 1e3)
            (first if layer == 0 else rest).append(m)

    def agg(xs):
        if not xs:
            return (float("nan"),) * 3
        return tuple(statistics.median(x[i] for x in xs) for i in range(3))

    return agg(first), agg(rest)


def check_equal(old_fn, new_fn, case, chunks) -> tuple[bool, int]:
    """old vs new logits on every row's [ks, ke), chunk by chunk; returns (equal, compared elements)."""
    ks, ke = case["ks"], case["ke"]
    N = case["N"]
    cols = torch.arange(N, device="cuda")
    n = 0
    for s, e in chunks:
        a = old_fn(case, s, e, {}, ks[s:e], ke[s:e])
        b = new_fn(case, s, e, {}, ks[s:e], ke[s:e])
        blk = max(1, min(64, (1 << 26) // N))  # a <= 64 MiB window mask per block
        for r0 in range(0, e - s, blk):
            r1 = min(e - s, r0 + blk)
            win = (cols[None, :] >= ks[s + r0 : s + r1, None]) & (cols[None, :] < ke[s + r0 : s + r1, None])
            x, y = a[r0:r1][win], b[r0:r1][win]
            if not torch.equal(x, y):
                bad = (x != y) & ~(torch.isnan(x) & torch.isnan(y))
                if bad.any():
                    log(f"    MISMATCH chunk [{s},{e}) rows +{r0}: {int(bad.sum())} of {x.numel()} differ")
                    return False, n
            n += x.numel()
        del a, b
    return True, n


def bench_case(args, spec, gen, f4, old, units_list):
    case = build_case(args, spec, gen, f4)
    R, N = case["q4"].shape[0], case["N"]
    need_chunk, chunks = chunks_of(args, R, N)
    ks_cpu = case["ks_cpu"]
    old_launches = sum(
        1 + int((ks_cpu[s + 1 : e] != ks_cpu[s : e - 1]).sum()) for s, e in chunks
    )
    q_old = old.Fp4IndexQuery(case["q4"].payload, case["q4"].scale)
    k_old = old.Fp4IndexKeys(*case["keys"])
    scale = DIM**-0.5

    def old_fn(c, s, e, plans, ks, ke):
        return old.fp4_ragged_mqa_logits(
            q_old[s:e], c["w"][s:e], scale, k_old, ks, ke, plans, ks_cpu=ks_cpu[s:e]
        )

    def new_fn_for(units):
        def fn(c, s, e, plans, ks, ke):
            return f4.fp4_ragged_mqa_logits(
                c["q4"][s:e], c["w"][s:e], scale, c["keys"], ks, ke, plans,
                ks_cpu=ks_cpu[s:e], parallel_units=units,
            )  # fmt: skip

        return fn

    pre = case["prefixes"]
    log(
        f"case requests={spec} rows={R} keys={N} prefixes[min/med/max]={min(pre)}/{int(statistics.median(pre))}/"
        f"{max(pre)} chunks={len(chunks)} (rows/chunk {chunks[0][1] - chunks[0][0]}) "
        f"launches/layer old={old_launches} new={len(chunks)}"
    )
    ok = True
    # warm up every variant (compiles), then check values, then time
    for fn in [old_fn] + [new_fn_for(u) for u in units_list]:
        run_layer(fn, case, need_chunk, chunks[:1], {}, case["ks"], case["ke"])
    torch.cuda.synchronize()
    for u in units_list:
        eq, n = check_equal(old_fn, new_fn_for(u), case, chunks)
        log(f"  new(parallel_units={u}) logits == old on valid windows: {eq} ({n} values)")
        ok &= eq
        torch.cuda.empty_cache()
    res = {}
    res["old"] = time_path(args, old_fn, case, need_chunk, chunks)
    for u in units_list:
        res[f"new{u}"] = time_path(args, new_fn_for(u), case, need_chunk, chunks)
    base = res["old"][1][2]
    for name, (f, r) in res.items():
        log(
            f"  {name:>9}: layer0 gpu {f[0]:8.3f} host {f[1]:7.3f} wall {f[2]:8.3f} ms | "
            f"layers1+ gpu {r[0]:8.3f} host {r[1]:7.3f} wall {r[2]:8.3f} ms | vs old {r[2] / base:6.3f}x"
        )
    del case
    torch.cuda.empty_cache()
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--requests", default="prod,1,4,16,64", help="cases: 'prod' or a request count")
    ap.add_argument("--rows", type=int, default=8192, help="query rows of the batch (chunked-prefill size)")
    ap.add_argument("--prefix-min", type=int, default=16384)
    ap.add_argument("--prefix-max", type=int, default=409600)
    ap.add_argument("--parallel-units", default="0,8192,16384,32768", help="new path CTA budgets (0 = old rule)")
    ap.add_argument("--layers", type=int, default=7, help="indexer layers per batch (PP0 runs 7)")
    ap.add_argument("--batches", type=int, default=3)
    ap.add_argument("--budget-bytes", type=int, default=ROCM_LOGITS_BUDGET)
    ap.add_argument("--old-module", default="/fp4bench/old/fp4_index_hip.py", help="patches-fp4idx-tk's copy")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from sglang.kernels.ops.attention.dsa import fp4_index_hip as f4

    log(
        f"device {torch.cuda.get_device_name()}  aiter FP4 logits: {f4.aiter_has_fp4_mqa_logits()}  "
        f"new module {f4.__file__}  {f4._PARALLEL_UNITS_ENV if hasattr(f4, '_PARALLEL_UNITS_ENV') else ''}="
        f"{os.environ.get('SGLANG_FP4_PREFILL_PARALLEL_UNITS', '')}"
    )
    if not f4.aiter_has_fp4_mqa_logits():
        log("BLOCKER: this AITER has no FlyDSL FP4 MQA-logits kernels")
        return 2
    if not hasattr(f4, "_fp4_prefill_plan"):
        log("BLOCKER: the mounted fp4_index_hip.py is not patches-fp4idx-tk2's (no _fp4_prefill_plan)")
        return 2
    if not os.path.exists(args.old_module):
        log(f"BLOCKER: no old module at {args.old_module}")
        return 2
    old = load_old(args.old_module)
    units_list = [int(x) for x in args.parallel_units.split(",") if x != ""]
    gen = torch.Generator(device="cuda").manual_seed(args.seed)
    t0 = time.time()
    bad = []
    for spec in [x for x in args.requests.split(",") if x]:
        if not bench_case(args, spec, gen, f4, old, units_list):
            bad.append(spec)
    log(f"done in {time.time() - t0:.0f}s")
    for b in bad:
        log(f"FAIL requests={b}: new logits differ from old")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
