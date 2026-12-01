#!/usr/bin/env python3
"""Test of instr/d_smla_flydsl.py (vllm#68996 + aiter#8366: decode fp8 sparse MLA on aiter's FlyDSL kernel).

One GPU, engine image, the vendored aiter#8366 files mounted into aiter/ops/flydsl/ (scripts/decode_backport_test.sh
<name> d_smla_flydsl_test.py does both). The call is our decode call of _plain_fp8_sparse_mla: fp8 q [T, 64, 512], e4m3
SWA and compressed caches [blocks, 128, 512] (our --block-size 128) with one shared per-tensor scale, ragged int32 lists
(SWA window <= 128, top-k <= 512; FULL rows dominate, like long agentic contexts; one empty row like graph padding),
[64] sink, inverse RoPE + MXFP8 output; bound 640 (128 + 512) as _forward_decode states it.

  0. environment: flydsl version (aiter#8366's base wants >= 0.5.0; image 0.4.2), the MLIR ops the kernel uses
     (rocdl.ds_read_tr8_b64 / global_load_async_lds, llvm.LoadOp / mlir_undef), import of the vendored module,
     warm-up compile of all three head groups for (extra, MXFP8) and (no extra, MXFP8). A failure here = the backport
     needs a FlyDSL >= 0.5 image (stop: c33 cannot run).
  1. dispatch: flydsl_decode() takes 6..2048 rows and declines 1 row / bound None / bound 1025 (Triton then).
  2. numerics at ROWS (default 6,260,1300,1728,2048), with / without the top-k list, kv/q scales 1 and non-unit:
     dequantized MXFP8 rows FlyDSL vs Triton (orig rocm_aiter_ops.triton_sparse_mla_fwd): per-row cosine min >= 0.998
     (vllm#68996's criterion), finite, the empty row zeros in both; plus both vs an fp64 reference on REF_ROWS sampled rows
     with the bf16 output (no RoPE) mode: report per-row cosine / rel. error of each (which one is closer).
  3. graph: the FlyDSL call captured in a CUDA graph replays bit-identically to the eager output.
  4. timing: per call, one graph of NCALL launches over two big cold pools (SWA 128 MB + compressed 512 MB each), best of
     ROUNDS x REPS replays, Triton vs FlyDSL at TIME_ROWS (default 260,1300,1728,2048); step estimate x 43 layers.
     (Launches alternate between the two pools' lists; q / outputs are per launch.)
Env: ROWS, TIME_ROWS, REF_ROWS, NCALL, REPS, ROUNDS, SEEDS.
"""
import os
import sys

os.environ.update(VLLM_ROCM_USE_AITER="1", VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA="1", VPD_D_SMLA_FLYDSL="1")
sys.path.insert(0, "/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/instr")
import d_smla_flydsl as dsf  # noqa: E402

import torch  # noqa: E402

H, D, WINDOW, TOPK, BLOCK, ROPE = 64, 512, 128, 512, 128, 64
BOUND = WINDOW + TOPK
ROWS = [int(s) for s in os.environ.get("ROWS", "6,260,1300,1728,2048").split(",")]
TIME_ROWS = [int(s) for s in os.environ.get("TIME_ROWS", "260,1300,1728,2048").split(",")]
REF_ROWS = int(os.environ.get("REF_ROWS", "24"))
NCALL = int(os.environ.get("NCALL", "20"))
REPS = int(os.environ.get("REPS", "10"))
ROUNDS = int(os.environ.get("ROUNDS", "7"))
SEEDS = int(os.environ.get("SEEDS", "2"))
dev = torch.device("cuda")
fails = []


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        fails.append(msg)


# ---- 0
print(f"device {torch.cuda.get_device_name()}  torch {torch.__version__}", flush=True)
try:
    import flydsl

    print(f"     flydsl {getattr(flydsl, '__version__', '?')} at {flydsl.__file__}")
    from flydsl._mlir.dialects import llvm as _llvm
    from flydsl._mlir.dialects import rocdl as _rocdl

    for mod, name in ((_rocdl, "ds_read_tr8_b64"), (_rocdl, "global_load_async_lds"), (_llvm, "LoadOp"),
                      (_llvm, "mlir_undef")):
        print(f"     {mod.__name__}.{name}: {hasattr(mod, name)}")
except Exception as e:  # noqa: BLE001
    print(f"     flydsl probe failed: {e!r}")
ops = dsf._ops()
check(bool(ops), "0: vendored aiter.ops.flydsl.sparse_mla_decode_fp8_h64 imports")
if not ops:
    print("RESULT FAIL (no kernel module; mount instr/vendor/aiter8366-468965bd or use a FlyDSL >= 0.5 image)")
    sys.exit(1)
can_use, fwd, warmup = ops
for extra in (True, False):
    try:
        warmup(dev, p_terms=dsf._PTERMS, mxfp8=True, has_extra=extra)
        dsf._WARM[(dev.index or 0, extra, True)] = True
        ok = True
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"     warm-up extra={extra}: {e!r}"[:2000])
    check(ok, f"0: FlyDSL compiles all head groups (extra list {extra}, MXFP8 out) with this FlyDSL")
if fails:
    print("RESULT FAIL (FlyDSL kernel does not compile here -> needs a FlyDSL >= 0.5.0 image)")
    sys.exit(1)

from vllm._aiter_ops import rocm_aiter_ops  # noqa: E402

triton_fwd = rocm_aiter_ops.triton_sparse_mla_fwd  # unpatched: the rocm model module is not imported here


def ragged(rows, hi, slots, empty, gen, full=0.9):
    lens = torch.randint(1, hi + 1, (rows,), generator=gen)
    lens[torch.rand(rows, generator=gen) < full] = hi
    lens[empty] = 0
    indptr = torch.zeros(rows + 1, dtype=torch.int32)
    indptr[1:] = lens.cumsum(0)
    indices = torch.randint(0, slots, (int(indptr[-1]),), generator=gen)
    return indptr.to(dev), indices.to(dev, torch.int32)


def make_call(rows, seed, extra=True, scales=(1.0, 1.0), swa_blocks=512, comp_blocks=2048, mxfp8=True):
    gen = torch.Generator().manual_seed(seed)
    gpu = torch.Generator(device=dev).manual_seed(seed)

    def e4m3(*shape):
        return torch.randn(*shape, generator=gpu, device=dev).to(torch.float8_e4m3fn)

    empty = rows // 2 if rows > 1 else -1
    swa, comp = e4m3(swa_blocks, BLOCK, D), e4m3(comp_blocks, BLOCK, D)
    si, sx = ragged(rows, WINDOW, swa_blocks * BLOCK, empty, gen)
    ti, tx = ragged(rows, TOPK, comp_blocks * BLOCK, empty, gen)
    angles = torch.rand(65536, ROPE // 2, generator=gen) * 6.3
    qs, ks = scales
    call = dict(q=e4m3(rows, H, D), kv_buffer=swa, sm_scale=D**-0.5, kv_indptr=si, kv_indices=sx,
                kv_lora_rank=D, qk_rope_head_dim=0, q_scale=torch.full((1,), qs, device=dev),
                kv_scale=torch.full((1,), ks, device=dev), attn_sink=torch.randn(H, generator=gen).to(dev),
                extra_kv_buffer=comp if extra else None, extra_kv_indptr=ti if extra else None,
                extra_kv_indices=tx if extra else None, has_invalid=False, dot_precision="fp8")
    if mxfp8:
        call.update(o=None, inv_rope_positions=torch.randint(0, 65536, (rows,), generator=gen).to(dev),
                    inv_rope_cos_sin_cache=torch.cat([angles.cos(), angles.sin()], 1).to(dev),
                    out_mxfp8=(torch.empty(rows, H * D, dtype=torch.float8_e4m3fn, device=dev),
                               torch.empty(rows, H * D // 32, dtype=torch.uint8, device=dev)))
    else:
        call.update(o=torch.empty(rows, H, D, dtype=torch.bfloat16, device=dev), inv_rope_positions=None,
                    inv_rope_cos_sin_cache=None, out_mxfp8=None)
    return call, empty


def fly_kwargs(c):
    return dict(kv_scale=c["kv_scale"], kv_lora_rank=D, qk_rope_head_dim=0, has_invalid=False, dot_precision="fp8",
                q_scale=c["q_scale"], out=c["o"], attn_sink=c["attn_sink"], extra_kv=c["extra_kv_buffer"],
                extra_indptr=c["extra_kv_indptr"], extra_indices=c["extra_kv_indices"],
                inv_rope_positions=c["inv_rope_positions"], inv_rope_cos_sin_cache=c["inv_rope_cos_sin_cache"],
                out_mxfp8=c["out_mxfp8"], return_lse=False)


def run_fly(c, bound=BOUND):
    return dsf.flydsl_decode(c["q"], c["kv_buffer"], c["sm_scale"], c["kv_indptr"], c["kv_indices"], bound,
                             **fly_kwargs(c))


def run_triton(c):
    triton_fwd(**c)


def out_rows(c):
    if c["out_mxfp8"] is None:
        return c["o"].float().view(c["o"].shape[0], -1).clone()
    codes, scales = c["out_mxfp8"]
    r = codes.shape[0]
    return (codes.float().view(r, -1, 32) * torch.exp2(scales.float() - 127).view(r, -1, 1)).view(r, -1).clone()


def poison(c):
    if c["out_mxfp8"] is not None:
        for t in c["out_mxfp8"]:
            t.view(torch.uint8).fill_(0xFF)
    else:
        c["o"].fill_(float("nan"))


# ---- 1
c1, _ = make_call(16, 0)
check(run_fly(c1) is True, "1: 16 rows, bound 640 -> FlyDSL")
check(run_fly(c1, bound=1025) is False, "1: bound 1025 -> declined (Triton)")
c1b, _ = make_call(1, 1)
check(run_fly(c1b) is False, "1: 1 row -> declined (Triton)")
c1c, _ = make_call(dsf._ROWS[1] + 1, 2, swa_blocks=64, comp_blocks=256)
check(run_fly(c1c) is False, f"1: {dsf._ROWS[1] + 1} rows -> declined (Triton)")
del c1, c1b, c1c

# ---- 2
for rows in ROWS:
    for extra in (True, False):
        for scales in ((1.0, 1.0), (0.37, 1.9)):
            worst = 1.0
            for seed in range(SEEDS):
                c, empty = make_call(rows, 1000 * rows + seed, extra, scales)
                poison(c)
                ok = run_fly(c)
                torch.cuda.synchronize()
                fo = out_rows(c)
                poison(c)
                run_triton(c)
                torch.cuda.synchronize()
                to = out_rows(c)
                keyed = torch.ones(rows, dtype=torch.bool, device=dev)
                if empty >= 0:
                    keyed[empty] = False
                    check(not fo[empty].any() and not to[empty].any(), f"2: rows {rows}: empty row zeros in both")
                cos = torch.nn.functional.cosine_similarity(fo[keyed], to[keyed], dim=1)
                worst = min(worst, float(cos.min()))
                check(ok and bool(fo.isfinite().all()), f"2: rows {rows} extra {extra} scales {scales} seed {seed}: "
                      f"FlyDSL ran, finite")
                del c
            check(worst >= 0.998, f"2: rows {rows} extra {extra} scales {scales}: min row cosine FlyDSL vs Triton "
                  f"{worst:.5f} >= 0.998")


def rows_of(cache, idx):
    flat = cache.view(-1, D)
    return flat[idx.long()]


def reference(c, sel):
    qf = c["q"].double() * float(c["q_scale"])
    ks = float(c["kv_scale"])
    ip, xp = c["kv_indptr"].tolist(), None if c["extra_kv_buffer"] is None else c["extra_kv_indptr"].tolist()
    out = torch.zeros(len(sel), H, D, dtype=torch.float64, device=dev)
    sink = c["attn_sink"].double()
    for j, t in enumerate(sel):
        parts = [rows_of(c["kv_buffer"], c["kv_indices"][ip[t]:ip[t + 1]])]
        if xp is not None:
            parts.append(rows_of(c["extra_kv_buffer"], c["extra_kv_indices"][xp[t]:xp[t + 1]]))
        kv = torch.cat(parts).double() * ks
        s = torch.einsum("hd,kd->hk", qf[t], kv) * c["sm_scale"]
        p = torch.softmax(torch.cat([s, sink[:, None]], dim=1), dim=1)[:, :-1]
        out[j] = p @ kv
    return out.view(len(sel), -1)


for rows in (260, 1300):
    c, empty = make_call(rows, 77 + rows, True, (0.37, 1.9), mxfp8=False)
    sel = [t for t in torch.randperm(rows)[:REF_ROWS].tolist() if t != empty]
    ref = reference(c, sel)
    res = {}
    for name, fn in (("flydsl", run_fly), ("triton", run_triton)):
        poison(c)
        fn(c)
        torch.cuda.synchronize()
        o = out_rows(c)[sel].double()
        cs = torch.nn.functional.cosine_similarity(o, ref, dim=1)
        rel = ((o - ref).norm(dim=1) / ref.norm(dim=1)).max()
        res[name] = (float(cs.min()), float(rel))
    print(f"     2-ref rows {rows} (bf16 out, vs fp64): FlyDSL min cos {res['flydsl'][0]:.6f} max rel {res['flydsl'][1]:.3g}"
          f" | Triton min cos {res['triton'][0]:.6f} max rel {res['triton'][1]:.3g}", flush=True)
    check(res["flydsl"][1] <= res["triton"][1] * 1.5 + 1e-3, f"2-ref rows {rows}: FlyDSL not worse than Triton vs fp64")
    del c

# ---- 3
for rows in (260, 1728):
    c, _ = make_call(rows, 5 + rows)
    run_fly(c)
    torch.cuda.synchronize()
    eager = out_rows(c)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run_fly(c)
    for t in c["out_mxfp8"]:
        t.zero_()
    g.replay()
    torch.cuda.synchronize()
    check(torch.equal(out_rows(c), eager), f"3: graph replay == eager at {rows} rows")
    del c, g


# ---- 4
def bench(fn, rows):
    calls = [make_call(rows, 9000 + 37 * i + rows, True, (1.0, 1.0), swa_blocks=2048, comp_blocks=8192)[0]
             if i < 2 else None for i in range(NCALL)]
    # Two big pools (cold in the MALL) shared by all launches; each launch has its own q / lists / outputs.
    for i in range(2, NCALL):
        c, _ = make_call(rows, 9000 + 37 * i + rows, True, (1.0, 1.0), swa_blocks=1, comp_blocks=1)
        base = calls[i % 2]
        c["kv_buffer"], c["extra_kv_buffer"] = base["kv_buffer"], base["extra_kv_buffer"]
        c["kv_indices"], c["extra_kv_indices"] = base["kv_indices"], base["extra_kv_indices"]
        c["kv_indptr"], c["extra_kv_indptr"] = base["kv_indptr"], base["extra_kv_indptr"]
        calls[i] = c
    for c in calls:
        fn(c)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for c in calls:
            fn(c)
    g.replay()
    torch.cuda.synchronize()
    best = 1e30
    for _ in range(ROUNDS):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(REPS):
            g.replay()
        e.record()
        e.synchronize()
        best = min(best, s.elapsed_time(e) * 1e3 / REPS / NCALL)
    del calls, g
    torch.cuda.empty_cache()
    return best


for rows in TIME_ROWS:
    tt, tf = bench(run_triton, rows), bench(run_fly, rows)
    print(f"     4 rows {rows}: Triton {tt:.1f} us, FlyDSL {tf:.1f} us per call ({tt / tf:.2f}x) -> 43 layers/step "
          f"save {43 * (tt - tf) / 1e3:.3f} ms", flush=True)

print("RESULT", "PASS" if not fails else f"FAIL ({len(fails)}): " + "; ".join(fails))
sys.exit(1 if fails else 0)
