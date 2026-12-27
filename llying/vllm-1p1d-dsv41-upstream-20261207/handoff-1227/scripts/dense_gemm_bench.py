#!/usr/bin/env python3
"""Dense (non-MoE) MXFP8 GEMM config search for DeepSeek-V4.1-Flash on one MI355X (gfx950, 256 CU): engine default vs
every alternative kernel the selecting aiter library exposes, at the P (32k / 16k token chunk) and D (~1k token) shapes.
Random fp8 operands, no model load, no RCCL. Candidate #4 of analysis/k39-step-breakdown.zh-CN.md; method and results in
analysis/dense-gemm-tuning.zh-CN.md.

How the engine picks these kernels (image infera-vllm-dsv41:054985cc1e03, see the analysis doc):
  * every 32x32-block-scaled linear (fused_wqa_wkv, wq_b, wo_b, shared gate_up / down, engram wkv, indexer wq_b) runs
    RocmDotScaledMxfp8LinearKernel -> rocm_mxfp8_block32_gemm[_quant] -> aiter.gemm_a8w8_blockscale_bpreshuffle(x fp8,
    W (16,16)-preshuffled, x_scale [M,K/32] e8m0, w_scale [N/32,K/32] e8m0) -> _gemm_mxscale_bpreshuffle: a TUNED ROW of
    AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE (merged configs/ + model_configs/dsv41_*.csv, key gfx,cu_num,
    M (exact, else get_padded_m), N, K, w_scale_block) names the kernel: kernelId "mxfp8" = flydsl_mxpsh_* / flydsl_mxfp8_8w_*
    (run_gemm_a8w8_mxfp8_gfx950), kernelId "bmm" = flydsl_bmm_mxfp8_mfma_* at B=1 (run_bmm_a8w8_mxfp8); no row -> the
    flydsl bmm heuristic. (The "w_scale 1x32 is untuned on gfx950" log lines come from vLLM's probe for the OTHER kernel
    class, AiterFlyDSLMxfp8LinearKernel, at M=1; the 32x32 path in use has rows for every shape.)
  * wo_a (8 groups, [T,8,4096] x [8,1024,4096]) -> aiter.batched_gemm_a8w8_mxscale_bpreshuffle -> tuned row of
    AITER_CONFIG_BATCHED_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE (key gfx,cu_num,b,m,n,k,w_scale_block): libtype opus
    (kernelId = OPUS kid) or flydsl (kernelName = flydsl_bmm_mxfp8_mfma_*); no row -> flydsl heuristic.
  * MoE router gate (bf16 [M,5120] x [384,5120] -> fp32, hipBLASLt Cijk_*) = torch.mm(out_dtype=fp32); --router times
    hipBLASLt's other solutions via aiter.hipb_mm (applying one needs a Python patch; informational).

Candidates per (shape, M): the engine default (exact engine call), a CONTROL (the same call captured separately = noise
floor), every kernelName of the merged tuned tables for the same (N, K) at any M and for any (N, K) at M/2..2M, the
mxpsh neighbourhood of those (waves_per_eu / xcd / split-K / prefetch / nt), all fitting 8-wave variants, the flydsl bmm
candidates (aiter's own bmm_candidate_names), and OPUS kids that run the shape (wo_a: CSV-applicable; 2-D shapes: B=1
through the batched entry, needs a Python patch -> marked [instr]). --space full adds every fitting mxpsh instance.

Timing: each candidate = a HIP graph of `inner` calls (no host launch cost; D runs FULL graphs too) over rotating weight /
activation copies (> --rotate-mb so weights are not MALL-resident at D sizes, as in the engine). Screening: one sandwich
(A X A) per candidate; the --top best plus the control then get --rounds paired rounds (order shuffled per round, each X
timed between two default replays, ratio = X / mean(neighbouring A)). speedup = 1/median(ratio); WIN only if correct
(max|X-A|/max|A| <= --tol), launches a different kernel than the default (profiler, SAMEK otherwise), and the median ratio
beats 1 - max(--min-gain, 2 x control spread).

Output: 'RESULT' lines per candidate, one 'SUMMARY shape=.. M=..' line per (shape, M), 'EST' ms/step lines, and (with
--out DIR) DIR/winners-<tag>.csv rows in aiter's tuned-CSV schema. Then:
  --emit-override DIR   build DIR/a8w8_blockscale_mxscale_bpreshuffle_override.csv and
                        DIR/batched_gemm_a8w8_blockscale_mxscale_bpreshuffle_override.csv = the image's merged tables with
                        the winner rows replaced (only CSV-applicable winners; no duplicate keys, which aiter would
                        "fix" by rewriting the file).
  --verify-override DIR run with the two AITER_CONFIG_* env vars pointing at those files: checks aiter's own lookup returns
                        each winner and that the override equals the base table everywhere else.
Usage (engine image, one GPU; wrapper scripts/dense_gemm_bench.sh):
  python3 -u dense_gemm_bench.py --side P|D|both [--shapes wq_b,wo_a,..] [--ms 32768] [--space seeds|full] [--top 8]
         [--rounds 10] [--router] [--no-opus] [--out DIR] [--list]
"""
import argparse
import csv
import glob
import math
import os
import random
import statistics
import sys
import time
import traceback

# name: (kind, N, K, B, calls per P full step (32k, rank0 trace k95), calls per D step, note)
SHAPES = {
    "wqa_wkv": ("2d", 1792, 5120, 1, 20, 40, "attn fused_wqa_wkv"),
    "wq_b": ("2d", 32768, 1280, 1, 20, 40, "attn wq_b"),
    "wo_a": ("bmm", 1024, 4096, 8, 20, 40, "attn wo_a, 8 groups"),
    "wo_b": ("2d", 5120, 8192, 1, 20, 40, "attn wo_b"),
    "shexp_gate_up": ("2d", 4608, 5120, 1, 20, 40, "shared expert (P: aux stream, partly hidden)"),
    "shexp_down": ("2d", 5120, 2304, 1, 20, 40, "shared expert (P: aux stream, partly hidden)"),
    "engram_wkv": ("2d", 25600, 6144, 1, 2, 2, "engram layers 1,14"),
    "idx_wq_b": ("2d", 4096, 1280, 1, 4, 8, "indexer wq_b (index source layers)"),
    "router": ("router", 384, 5120, 1, 20, 40, "MoE gate, bf16->fp32 hipBLASLt (only with --router)"),
}
DEFAULT_MS = {"P": "16384,32768", "D": "960,992,1024,1088,1152,1216"}
WSB = "32x32"
CAND_FIELDS = ["table", "gfx", "cu_num", "b", "M", "N", "K", "w_scale_block", "libtype", "kernelId", "splitK", "us",
               "kernelName", "tflops", "bw", "errRatio", "speedup", "needs_instr", "shape"]

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--side", default="both", choices=("P", "D", "both"))
ap.add_argument("--shapes", default="wqa_wkv,wq_b,wo_a,wo_b,shexp_gate_up,shexp_down,engram_wkv,idx_wq_b")
ap.add_argument("--ms", default="", help="M list overriding the side defaults (P 16384,32768; D 960..1216)")
ap.add_argument("--space", default="seeds", choices=("seeds", "full"))
ap.add_argument("--max-cands", type=int, default=64, help="cap per (shape, M) after the default/control")
ap.add_argument("--top", type=int, default=8, help="candidates kept after screening for the paired rounds")
ap.add_argument("--rounds", type=int, default=10, help="paired rounds for the kept candidates")
ap.add_argument("--target-us", type=float, default=3000.0, help="GPU time per graph replay")
ap.add_argument("--rotate-mb", type=int, default=512, help="weight+activation bytes rotated per graph when M <= 4096")
ap.add_argument("--tol", type=float, default=2e-2, help="max|X-A|/max|A| above this = BAD")
ap.add_argument("--min-gain", type=float, default=0.03, help="minimum speedup-1 for a WIN")
ap.add_argument("--router", action="store_true", help="also bench the MoE router gate (hipBLASLt solutions)")
ap.add_argument("--no-opus", action="store_true")
ap.add_argument("--no-graph", action="store_true", help="eager event timing instead of HIP graphs (debug)")
ap.add_argument("--skip", default=os.environ.get("DGB_SKIP", ""), help="'shape/M/label' entries to skip (GPU faults)")
ap.add_argument("--out", default="", help="dir for winners-<tag>.csv and done-<tag>.txt")
ap.add_argument("--tag", default=os.environ.get("DGB_TAG", "gpu"), help="file suffix in --out")
ap.add_argument("--list", action="store_true", help="print the candidates per (shape, M) and exit (no timing)")
ap.add_argument("--emit-override", default="", metavar="DIR")
ap.add_argument("--verify-override", default="", metavar="DIR")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

import torch  # noqa: E402

DEV = torch.device("cuda", 0)
E8M0 = torch.float8_e8m0fnu
FP8 = torch.float8_e4m3fn
random.seed(args.seed)
torch.manual_seed(args.seed)


def P(*a):
    print(*a, flush=True)


def gfx_cu():
    from aiter.jit.utils.chip_info import get_cu_num, get_gfx
    return get_gfx(), get_cu_num()


def table_paths():
    from aiter.jit.core import AITER_CONFIGS
    return (AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE_FILE,
            AITER_CONFIGS.AITER_CONFIG_BATCHED_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE_FILE)


def read_table(path):
    import pandas as pd
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _num(s):
    try:
        return int(float(s))
    except (TypeError, ValueError):
        return None


def key2d(r):
    return (str(r["gfx"]), _num(r["cu_num"]), _num(r["M"]), _num(r["N"]), _num(r["K"]), str(r.get("w_scale_block", "")))


def keybmm(r):
    return (str(r["gfx"]), _num(r["cu_num"]), _num(r["b"]), _num(r["m"]), _num(r["n"]), _num(r["k"]),
            str(r.get("w_scale_block", "")))


# ----------------------------------------------------------------------------------------------- override building
def emit_override(d):
    import pandas as pd
    rows = []
    for f in sorted(glob.glob(os.path.join(d, "winners-*.csv"))):
        with open(f) as fh:
            rows += [r for r in csv.DictReader(fh) if r["needs_instr"] == "0"]
    p2d, pbmm = table_paths()
    out = {}
    for table, base_path, keyf, cols in (
            ("2d", p2d, key2d, ("gfx", "cu_num", "M", "N", "K", "w_scale_block")),
            ("bmm", pbmm, keybmm, ("gfx", "cu_num", "b", "m", "n", "k", "w_scale_block"))):
        base = read_table(base_path)
        win = {}
        for r in rows:
            if r["table"] != table:
                continue
            rr = {"gfx": r["gfx"], "cu_num": r["cu_num"], "w_scale_block": r["w_scale_block"], "libtype": r["libtype"],
                  "kernelId": r["kernelId"], "splitK": r["splitK"], "us": r["us"], "kernelName": r["kernelName"],
                  "tflops": r["tflops"], "bw": r["bw"], "errRatio": r["errRatio"]}
            if table == "2d":
                rr.update(M=r["M"], N=r["N"], K=r["K"])
            else:
                rr.update(b=r["b"], m=r["M"], n=r["N"], k=r["K"])
            k = keyf(rr)
            if k not in win or float(r["speedup"]) > float(win[k][1]):
                win[k] = (rr, r["speedup"])
        keep = base[[keyf(r) not in win for r in base.to_dict("records")]]
        add = pd.DataFrame([{c: str(v[0].get(c, "")) for c in base.columns} for v in win.values()], columns=base.columns)
        merged = pd.concat([keep, add], ignore_index=True)
        dup = merged.apply(lambda r: keyf(r), axis=1).duplicated(keep=False)
        if dup.any():
            P(f"OVERRIDE FAIL {table}: {int(dup.sum())} duplicate keys {list(cols)} -> not written")
            continue
        name = ("a8w8_blockscale_mxscale_bpreshuffle_override.csv" if table == "2d"
                else "batched_gemm_a8w8_blockscale_mxscale_bpreshuffle_override.csv")
        path = os.path.join(d, name)
        merged.to_csv(path + ".tmp", index=False)
        os.replace(path + ".tmp", path)
        out[table] = path
        P(f"OVERRIDE {table}: base {base_path} ({len(base)} rows) -> {path}: {len(win)} rows replaced/added")
        for (rr, sp) in win.values():
            P(f"   {table} {keyf(rr)} -> {rr['libtype']}/{rr['kernelId']} sk{rr['splitK']} {rr['kernelName']} x{sp}")
    env = []
    if "2d" in out:
        env.append(f"AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE={out['2d']}")
    if "bmm" in out:
        env.append(f"AITER_CONFIG_BATCHED_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE={out['bmm']}")
    P("ENV " + " ".join(env) if env else "ENV (no CSV-applicable winners)")


def verify_override(d):
    """Run with the AITER_CONFIG_* env vars set to the override files (wrapper does it)."""
    from aiter.ops.batched_gemm_op_a8w8 import lookup_mxscale_bmm_config
    from aiter.ops.gemm_op_a8w8 import get_mxscale_bpreshuffle_config
    gfx, cu = gfx_cu()
    p2d, pbmm = table_paths()
    P(f"verify: aiter reads 2d={p2d} bmm={pbmm}")
    ok = True
    for f in sorted(glob.glob(os.path.join(d, "winners-*.csv"))):
        with open(f) as fh:
            for r in csv.DictReader(fh):
                if r["needs_instr"] != "0":
                    continue
                M, N, K, B = int(r["M"]), int(r["N"]), int(r["K"]), int(r["b"])
                if r["table"] == "2d":
                    row = get_mxscale_bpreshuffle_config(M, N, K, r["w_scale_block"])
                else:
                    row = lookup_mxscale_bmm_config(B, M, N, K, w_scale_block=r["w_scale_block"], bpreshuffle=True,
                                                    gfx=gfx, cu_num=cu)
                got = None if row is None else str(row.get("kernelName"))
                good = got == r["kernelName"]
                ok &= good
                P(f"VERIFY {'ok ' if good else 'BAD'} {r['shape']} M={M}: want {r['kernelName']} got {got}")
    P("VERIFY RESULT " + ("PASS" if ok else "FAIL"))


if args.emit_override:
    emit_override(args.emit_override)
    sys.exit(0)
if args.verify_override:
    verify_override(args.verify_override)
    sys.exit(0)

# ----------------------------------------------------------------------------------------------- operands
from aiter.ops.shuffle import shuffle_weight  # noqa: E402


def rand_fp8(*shape):
    return (torch.randn(*shape, device=DEV) * 1.5).clamp_(-6, 6).to(FP8)


def rand_scale(*shape):
    return torch.randint(122, 131, shape, dtype=torch.uint8, device=DEV)


def deq_x(xq, xs):  # [R, K] fp8, [R, K/32] u8 -> fp32
    return xq.float() * torch.exp2(xs.float() - 127).repeat_interleave(32, dim=-1)


def deq_w(wr, ws):  # [N, K] fp8 row-major, [N/32, K/32] u8 -> fp32
    s = torch.exp2(ws.float() - 127).repeat_interleave(32, 0).repeat_interleave(32, 1)
    return wr.float() * s[: wr.shape[0], : wr.shape[1]]


class Ops:
    """Operands of one (shape, M), `copies` rotating sets (index i % copies), plus preallocated outputs."""

    def __init__(self, kind, M, N, K, B):
        self.kind, self.M, self.N, self.K, self.B = kind, M, N, K, B
        per = (M * K * B + N * K * B) if kind != "router" else 2 * (M * K + N * K)
        self.copies = 1 if M > 4096 else max(1, min(16, math.ceil(args.rotate_mb * 2**20 / max(per, 1))))
        self.x, self.xs, self.w, self.ws, self.y = [], [], [], [], []
        for _ in range(self.copies):
            if kind == "router":
                self.x.append(torch.randn(M, K, device=DEV, dtype=torch.bfloat16))
                self.w.append(torch.randn(N, K, device=DEV, dtype=torch.bfloat16) * 0.02)
                continue
            x = rand_fp8(M, B, K) if kind == "bmm" else rand_fp8(M, K)
            xs = rand_scale(M, B, K // 32) if kind == "bmm" else rand_scale(M, K // 32)
            wr = rand_fp8(B * N, K)
            ws = rand_scale(B * N // 32, K // 32)
            self.x.append(x)
            self.xs.append(xs)
            self.w.append(shuffle_weight(wr, layout=(16, 16)))
            self.ws.append(ws)
            if not hasattr(self, "wr0"):
                self.wr0 = wr  # row-major copy of set 0 for the fp32 reference
        if kind == "router":
            self.y.append(torch.empty(M, N, device=DEV, dtype=torch.float32))
        else:
            self.y.append(torch.empty((M, B, N) if kind == "bmm" else (M, N), device=DEV, dtype=torch.bfloat16))

    # views in the engine's dtypes
    def two_d(self, i):
        j = i % self.copies
        return self.x[j], self.w[j], self.xs[j].view(E8M0), self.ws[j].view(E8M0)

    def bmm(self, i):  # vLLM _aiter_wo_a_bmm: uint8 scales, w [G, R, K], w_scale [G, R/32, K/32]
        j = i % self.copies
        B, N, K = self.B, self.N, self.K
        return (self.x[j], self.w[j].view(B, N, K), self.xs[j], self.ws[j].view(B, N // 32, K // 32))

    def reference(self, rows=128):
        r = min(rows, self.M)
        if self.kind == "router":
            return self.x[0][:r].float() @ self.w[0].float().T
        if self.kind == "2d":
            return deq_x(self.x[0][:r], self.xs[0][:r]) @ deq_w(self.wr0, self.ws[0]).T
        outs = []
        for g in range(self.B):
            wr = self.wr0[g * self.N:(g + 1) * self.N]
            ws = self.ws[0][g * self.N // 32:(g + 1) * self.N // 32]
            outs.append(deq_x(self.x[0][:r, g], self.xs[0][:r, g]) @ deq_w(wr, ws).T)
        return torch.stack(outs, 1)


# ----------------------------------------------------------------------------------------------- candidates
class Cand:
    def __init__(self, label, fn, table=None, libtype="", kernel_id="", split_k=1, kname="", needs_instr=False,
                 src=""):
        self.label, self.fn, self.table, self.libtype = label, fn, table, libtype
        self.kernel_id, self.split_k, self.kname, self.needs_instr, self.src = kernel_id, split_k, kname, needs_instr, src
        self.err, self.launched, self.t_screen, self.ratios, self.times, self.mode = None, None, None, [], [], ""


def tuned_rows(kind):
    """gfx950/cu rows with a 32x32 w_scale from the merged table the engine reads."""
    gfx, cu = gfx_cu()
    p2d, pbmm = table_paths()
    df = read_table(p2d if kind == "2d" else pbmm)
    out = []
    for r in df.to_dict("records"):
        if r.get("gfx") == gfx and _num(r.get("cu_num")) == cu and r.get("w_scale_block", "") == WSB:
            out.append(r)
    return out


def mxpsh_catalog():
    from aiter.ops.flydsl.gemm_tune import flydsl_gemm_mxscale_preshuffle_common as cm
    by_name = {}
    for ki in cm.kernels_list.values():
        if (ki.a_dtype, ki.b_dtype, ki.out_dtype) == ("fp8", "fp8", "bf16"):
            by_name.setdefault(ki.name, ki)
    eight = {ki.name: ki for ki in cm.kernels_list_8wave.values()}
    return cm, by_name, eight


def fn_2d_default(ops):
    from aiter import gemm_a8w8_blockscale_bpreshuffle

    def f(i):  # exactly vLLM's _aiter_gemm (one chunk: M*max(K, 2N) < 2^31 for all shapes here)
        x, w, xs, ws = ops.two_d(i)
        gemm_a8w8_blockscale_bpreshuffle(x, w, xs, ws, torch.bfloat16, out=ops.y[0])
    return f


def fn_2d_mxfp8(ops, name):
    from aiter.ops.flydsl.mxscale_preshuffle_kernels import run_gemm_a8w8_mxfp8_gfx950

    def f(i):
        x, w, xs, ws = ops.two_d(i)
        run_gemm_a8w8_mxfp8_gfx950(x, w, xs, ws, ops.y[0], name, WSB)
    return f


def fn_2d_bmm(ops, name):
    from aiter.ops.flydsl.batched_gemm_a8w8 import run_bmm_a8w8_mxfp8
    M, N, K = ops.M, ops.N, ops.K

    def f(i):
        x, w, xs, ws = ops.two_d(i)
        run_bmm_a8w8_mxfp8(x.view(M, 1, K), w.view(1, N, K), xs.view(M, 1, K // 32), ws.view(1, N // 32, K // 32),
                           ops.y[0].view(M, 1, N), kernel_name=name)
    return f


def fn_opus(ops, kid, sk, b1=False):
    from aiter.ops.opus.gemm_op_a8w8 import bmm_a8w8_mxscale_opus_bpreshuffle
    M, N, K = ops.M, ops.N, ops.K

    def f(i):
        if b1:
            j = i % ops.copies
            x, w, xs, ws = (ops.x[j].view(M, 1, K), ops.w[j].view(1, N, K), ops.xs[j].view(M, 1, K // 32),
                            ops.ws[j].view(1, N // 32, K // 32))
            out = ops.y[0].view(M, 1, N)
        else:
            x, w, xs, ws = ops.bmm(i)
            out = ops.y[0]
        bmm_a8w8_mxscale_opus_bpreshuffle(x, w, xs, ws, out, dtype=torch.bfloat16, kernelId=kid, splitK=sk,
                                          group_size=32, group_n=32)
    return f


def fn_bmm_default(ops):
    from aiter.ops.batched_gemm_op_a8w8 import batched_gemm_a8w8_mxscale_bpreshuffle

    def f(i):  # exactly vLLM's _aiter_wo_a_bmm (one chunk); returns a fresh [M, G, N]
        x, w, xs, ws = ops.bmm(i)
        return batched_gemm_a8w8_mxscale_bpreshuffle(x, w, xs, ws, torch.bfloat16)
    return f


def fn_bmm_flydsl(ops, name):
    from aiter.ops.flydsl.batched_gemm_a8w8 import run_bmm_a8w8_mxfp8

    def f(i):
        x, w, xs, ws = ops.bmm(i)
        run_bmm_a8w8_mxfp8(x, w, xs, ws, ops.y[0], kernel_name=name)
    return f


def opus_kids(b, m, n, k):
    """(kid, splitK, instance name) of OPUS preshuffled 32x32 MXFP8 BMM kernels whose launch plan accepts the shape."""
    if args.no_opus:
        return []
    try:
        import aiter.ops.opus.policy as pol
        gfx, cu = pol.get_gfx(), pol.get_cu_num()
        reg = pol.get_registry("a8w8_mxscale_bmm", gfx, cu)
    except Exception as e:  # noqa: BLE001
        P(f"   (opus enumeration unavailable: {type(e).__name__}: {e})")
        return []
    out = []
    for kid, inst in sorted(reg.items()):
        kid = int(kid)
        sc = {"gfx": gfx, "cu_num": cu}
        try:
            if not (pol.mxscale_bmm_kid_block(kid, **sc) == WSB and pol.mxscale_bmm_kid_takes_b_layout(kid, True, **sc)
                    and pol.mxscale_bmm_kid_takes_plain_scales(kid, **sc) and pol.mxscale_bmm_kid_runs_m(kid, m, **sc)):
                continue
        except Exception:  # noqa: BLE001
            continue
        for sk in ((1,) if m >= 4096 else (1, 2, 4)):
            try:
                pol._get_cached_a8w8_mxscale_bmm_plan(gfx, kid, "bf16", m, b, n, k, sk, cu)
            except Exception:  # noqa: BLE001
                continue
            out.append((kid, sk, str(getattr(inst, "name", kid))))
    return out


def candidates(shape, M):
    kind, N, K, B = SHAPES[shape][:4]
    ops = Ops(kind, M, N, K, B)
    cands = []
    if kind == "router":
        cands.append(Cand("default torch.mm(out_dtype=fp32)", _router_default(ops), src="engine"))
        cands.append(Cand("control", _router_default(ops), src="control"))
        try:
            import aiter
            aiter.hipb_create_extension()
            sols = aiter.hipb_findallsols(ops.x[0], ops.w[0].t(), out_dtype=torch.float32)
            for s in list(sols)[: args.max_cands]:
                cands.append(Cand(f"hipb sol {int(s)}", _router_hipb(ops, int(s)), libtype="hipblaslt",
                                  kernel_id=str(int(s)), needs_instr=True, src="hipb_findallsols"))
        except Exception as e:  # noqa: BLE001
            P(f"   (hipBLASLt solution enumeration failed: {type(e).__name__}: {e})")
        return ops, cands, None

    gfx, cu = gfx_cu()
    rows = tuned_rows(kind)
    if kind == "2d":
        from aiter.ops.gemm_op_a8w8 import get_mxscale_bpreshuffle_config
        drow = get_mxscale_bpreshuffle_config(M, N, K, WSB)
        cands.append(Cand(f"default [{_rowname(drow)}]", fn_2d_default(ops), src="engine"))
        cands.append(Cand("control", fn_2d_default(ops), src="control"))
        cm, by_name, eight = mxpsh_catalog()
        fits_mx = cm.MXFP8_ROW_W32X32_PIPELINES[0].fits
        fits_8w = cm.MXFP8_ROW_W32X32_PIPELINES[1].fits
        same = [r for r in rows if _num(r["N"]) == N and _num(r["K"]) == K]
        near = [r for r in rows if M / 2 <= (_num(r["M"]) or 0) <= M * 2]
        mx_names, bmm_names = {}, {}
        for r, src in [(r, "table N,K") for r in same] + [(r, "table near M") for r in near]:
            (mx_names if r["kernelId"] == "mxfp8" else bmm_names).setdefault(r["kernelName"], src)
        # mxpsh neighbourhood of the table names
        tiles = {(by_name[n].tile_m, by_name[n].tile_n, by_name[n].tile_k) for n in mx_names if n in by_name}
        for nm, ki in by_name.items():
            if (ki.tile_m, ki.tile_n, ki.tile_k) in tiles and (M <= 4096 or ki.split_k == 1):
                mx_names.setdefault(nm, "mxpsh neighbour")
        for nm in eight:
            mx_names.setdefault(nm, "8-wave")
        if args.space == "full":
            for nm in by_name:
                mx_names.setdefault(nm, "mxpsh full")
        mx_ok = []
        for nm, src in mx_names.items():
            ki = by_name.get(nm) or eight.get(nm)
            if ki is None or not (fits_mx(ki, M, N, K) if nm in by_name else fits_8w(ki, M, N, K)):
                continue
            mx_ok.append((nm, src, getattr(ki, "split_k", 1)))
        try:
            from aiter.ops.flydsl.batched_gemm_a8w8_gfx950 import bmm_candidate_names
            for nm in bmm_candidate_names(1, M, N, K, seeds=tuple(bmm_names), x_scale_k=32, w_scale_n=32,
                                          w_scale_k=32, x_scale_transposed=False):
                bmm_names.setdefault(nm, "bmm candidates")
        except Exception as e:  # noqa: BLE001
            P(f"   (bmm_candidate_names failed: {e})")
        lst = []
        for nm, src, sk in mx_ok:
            lst.append(Cand(f"mxfp8 {nm}", fn_2d_mxfp8(ops, nm), "2d", "flydsl", "mxfp8", sk, nm, src=src))
        for nm, src in bmm_names.items():
            sk = _bmm_split(nm)
            if sk is None:
                continue
            lst.append(Cand(f"bmm {nm}", fn_2d_bmm(ops, nm), "2d", "flydsl", "bmm", sk, nm, src=src))
        for kid, sk, iname in opus_kids(1, M, N, K):
            lst.append(Cand(f"opus-b1 kid{kid} sk{sk} [instr]", fn_opus(ops, kid, sk, b1=True), "2d", "opus", kid, sk,
                            iname, needs_instr=True, src="opus registry"))
    else:  # bmm (wo_a)
        from aiter.ops.batched_gemm_op_a8w8 import lookup_mxscale_bmm_config
        drow = lookup_mxscale_bmm_config(B, M, N, K, w_scale_block=WSB, bpreshuffle=True, gfx=gfx, cu_num=cu)
        cands.append(Cand(f"default [{_rowname(drow)}]", fn_bmm_default(ops), src="engine"))
        cands.append(Cand("control", fn_bmm_default(ops), src="control"))
        names = {}
        for r in rows:
            if r.get("libtype") == "flydsl" and _num(r["n"]) == N and _num(r["k"]) == K:
                names.setdefault(r["kernelName"], f"table b{r['b']}")
        try:
            from aiter.ops.flydsl.batched_gemm_a8w8_gfx950 import bmm_candidate_names
            for nm in bmm_candidate_names(B, M, N, K, seeds=tuple(names), x_scale_k=32, w_scale_n=32, w_scale_k=32,
                                          x_scale_transposed=False):
                names.setdefault(nm, "bmm candidates")
        except Exception as e:  # noqa: BLE001
            P(f"   (bmm_candidate_names failed: {e})")
        lst = []
        for nm, src in names.items():
            sk = _bmm_split(nm)
            if sk is None:
                continue
            lst.append(Cand(f"bmm {nm}", fn_bmm_flydsl(ops, nm), "bmm", "flydsl", "-1", sk, nm, src=src))
        for kid, sk, iname in opus_kids(B, M, N, K):
            lst.append(Cand(f"opus kid{kid} sk{sk}", fn_opus(ops, kid, sk), "bmm", "opus", kid, sk, iname,
                            src="opus registry"))
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    lst = [c for c in lst if f"{shape}/{M}/{c.label}" not in skip]
    table_first = sorted(lst, key=lambda c: (not c.src.startswith("table"), c.label))
    if len(table_first) > args.max_cands:
        head = [c for c in table_first if c.src.startswith("table")]
        rest = [c for c in table_first if not c.src.startswith("table")]
        random.shuffle(rest)
        table_first = (head + rest)[: args.max_cands]
    return ops, cands + table_first, drow


def _rowname(row):
    if row is None:
        return "no tuned row -> heuristic"
    return f"{row.get('libtype')}/{row.get('kernelId')} {row.get('kernelName')} tuned {row.get('us')}us"


def _bmm_split(name):
    try:
        from aiter.ops.flydsl.batched_gemm_a8w8_gfx950 import parse_bmm_kernel_name
        cfg = parse_bmm_kernel_name(name)
        return None if cfg is None else int(cfg["splits"])
    except Exception:  # noqa: BLE001
        return None


def _router_default(ops):
    def f(i):
        j = i % ops.copies
        return torch.mm(ops.x[j], ops.w[j].T, out_dtype=torch.float32)
    return f


def _router_hipb(ops, sol):
    import aiter

    def f(i):
        j = i % ops.copies
        return aiter.hipb_mm(ops.x[j], ops.w[j].t(), sol, out_dtype=torch.float32)
    return f


# ----------------------------------------------------------------------------------------------- timing
STREAM = None
POOL = None


def launched_kernels(fn):
    try:
        from torch.autograd import DeviceType
        from torch.profiler import ProfilerActivity, profile
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            fn(0)
            torch.cuda.synchronize()
        names = {e.name for e in prof.events() if e.device_type == DeviceType.CUDA}
        return tuple(sorted(n for n in names if not any(s in n.lower() for s in ("memset", "memcpy", "fill"))))
    except Exception as e:  # noqa: BLE001
        return (f"?profiler: {type(e).__name__}",)


def output_of(fn, ops):
    r = fn(0)
    torch.cuda.synchronize()
    return (r if isinstance(r, torch.Tensor) else ops.y[0]).clone()


def rel_err(a, b, chunk=4096):
    """max|a-b| / max|b| over rows, in fp32 chunks (a P wq_b output is 2 GiB in bf16)."""
    d = m = 0.0
    for i in range(0, b.shape[0], chunk):
        bb = b[i:i + chunk].float()
        d = max(d, (a[i:i + chunk].float() - bb).abs().max().item())
        m = max(m, bb.abs().max().item())
    return d / max(m, 1e-30)


def eager_us(fn, n):
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for i in range(n):
        fn(i)
    e.record()
    e.synchronize()
    return s.elapsed_time(e) * 1000 / n


class Timer:
    def __init__(self, fn, inner):
        self.fn, self.inner, self.g = fn, inner, None
        if args.no_graph:
            return
        with torch.cuda.stream(STREAM):
            for i in range(2):
                fn(i)
        STREAM.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=POOL, stream=STREAM):
            for i in range(inner):
                fn(i)
        torch.cuda.synchronize()
        self.g = g

    def us(self, reps=2):
        if self.g is None:
            return eager_us(self.fn, self.inner * reps)
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(STREAM):
            s.record()
            for _ in range(reps):
                self.g.replay()
            e.record()
        e.synchronize()
        return s.elapsed_time(e) * 1000 / (reps * self.inner)


def pct(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, max(0, int(round(p / 100 * (len(v) - 1)))))]


def run_one(shape, M, done):
    global STREAM, POOL
    kind, N, K, B, cp, cd, note = SHAPES[shape]
    if f"{shape}/{M}" in done:
        P(f"== {shape} M={M}: done earlier, skipped")
        return None
    P(f"\n== {shape} ({note}) M={M} N={N} K={K} B={B}")
    ops, cands, drow = candidates(shape, M)
    P(f"   operands: {ops.copies} rotating set(s); {len(cands) - 2} alternatives; default row: {_rowname(drow)}")
    if args.list:
        for c in cands:
            P(f"   CAND {c.label} <{c.src}>")
        return None
    flops = 2.0 * M * N * K * B
    nbytes = (M * K * B + N * K * B) + M * N * B * (4 if kind == "router" else 2)
    STREAM = torch.cuda.Stream(DEV)
    POOL = torch.cuda.graph_pool_handle()
    A = cands[0]
    ref = output_of(A.fn, ops)
    exact = ops.reference()
    rows = min(128, M)
    a_ref = rel_err(ref[:rows], exact)
    P(f"   default vs fp32 dequant reference ({rows} rows): rel {a_ref:.2e}")
    A.launched = launched_kernels(A.fn)
    t0 = eager_us(A.fn, 3)
    inner = int(max(2, min(256, round(args.target_us / max(t0, 1.0)))))
    good = []
    for c in cands:
        P(f"TRY {shape} {M} {c.label}")
        try:
            out = output_of(c.fn, ops)
            c.err = rel_err(out, ref)
            del out
            c.timer = Timer(c.fn, inner)
            c.mode = "eager" if c.timer.g is None else "graph"
            c.t_screen = c.timer.us()
            good.append(c)
        except Exception as e:  # noqa: BLE001
            msg = str(e).splitlines()[0][:160] if str(e) else ""
            P(f"   FAIL {c.label}: {type(e).__name__}: {msg}")
            torch.cuda.synchronize()
    if A not in good:
        P(f"SUMMARY shape={shape} M={M} default FAILED")
        return None
    # screening: one sandwich per candidate
    a_prev = A.timer.us()
    for c in good[1:]:
        t = c.timer.us()
        a_next = A.timer.us()
        c.ratios = [t / ((a_prev + a_next) / 2)]
        a_prev = a_next
    ctrl = next((c for c in good if c.src == "control"), None)
    others = [c for c in good if c.src not in ("engine", "control")]
    alts = sorted([c for c in others if c.err is not None and c.err <= args.tol], key=lambda c: c.ratios[0])
    kept = alts[: args.top]
    finals = ([ctrl] if ctrl else []) + kept
    for c in finals:
        c.ratios, c.times = [], []
    a_times = []
    for _ in range(args.rounds):
        order = finals[:]
        random.shuffle(order)
        a_prev = A.timer.us()
        a_times.append(a_prev)
        for c in order:
            t = c.timer.us()
            a_next = A.timer.us()
            a_times.append(a_next)
            c.ratios.append(t / ((a_prev + a_next) / 2))
            c.times.append(t)
            a_prev = a_next
    t_a = statistics.median(a_times)
    for c in kept:
        c.launched = launched_kernels(c.fn)
    spread = 0.0
    if ctrl and ctrl.ratios:
        spread = max(abs(1 - pct(ctrl.ratios, 10)), abs(pct(ctrl.ratios, 90) - 1))
    need = max(args.min_gain, 2 * spread)
    P(f"   default: {t_a:9.2f} us  {flops / t_a / 1e6:7.1f} TFLOPS  {nbytes / t_a / 1e6:6.2f} TB/s  inner {inner} "
      f"({A.timer.g is None and 'eager' or 'graph'})  kernels {';'.join(A.launched)[:160]}")
    if ctrl:
        P(f"   control: median ratio {statistics.median(ctrl.ratios):.4f} p10 {pct(ctrl.ratios, 10):.4f} "
          f"p90 {pct(ctrl.ratios, 90):.4f} -> WIN threshold speedup >= {1 + need:.3f}")
    best = None
    for c in sorted(kept, key=lambda c: statistics.median(c.ratios)):
        med = statistics.median(c.ratios)
        samek = c.launched == A.launched
        win = (not samek) and med <= 1 - need and pct(c.ratios, 90) < 1.0
        tag = "SAMEK" if samek else ("WIN" if win else "")
        P(f"RESULT {shape} M={M} x{1 / med:6.3f} (p10 {1 / pct(c.ratios, 90):.3f} p90 {1 / pct(c.ratios, 10):.3f}) "
          f"{statistics.median(c.times):9.2f} us {flops / statistics.median(c.times) / 1e6:7.1f} TF err {c.err:.1e} "
          f"{c.mode} {tag:5s} {c.label} <{c.src}> kernels {';'.join(c.launched)[:140]}")
        if win and best is None:
            best = c
    for c in alts[args.top:][:20]:
        P(f"   screened out: x{1 / c.ratios[0]:.3f} {c.label}")
    bad = [c for c in others if c.err is None or c.err > args.tol]
    for c in bad:
        P(f"   BAD numerics (err {c.err:.1e}): {c.label}")
    t_best = statistics.median(best.times) if best else t_a
    P(f"SUMMARY shape={shape} M={M} default={t_a:.2f}us best={t_best:.2f}us speedup={t_a / t_best:.3f} "
      f"saved_per_call={t_a - t_best:.2f}us best={'none' if best is None else best.label} "
      f"instr={'-' if best is None else int(best.needs_instr)} control_spread={spread:.4f}")
    if best is not None and args.out and best.table:
        gfx, cu = gfx_cu()
        path = os.path.join(args.out, f"winners-{args.tag}.csv")
        new = not os.path.exists(path)
        with open(path, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=CAND_FIELDS)
            if new:
                w.writeheader()
            w.writerow({"table": best.table, "gfx": gfx, "cu_num": cu, "b": B, "M": M, "N": N, "K": K,
                        "w_scale_block": WSB, "libtype": best.libtype, "kernelId": best.kernel_id,
                        "splitK": best.split_k, "us": f"{t_best:.4f}", "kernelName": best.kname,
                        "tflops": f"{flops / t_best / 1e6:.2f}", "bw": f"{nbytes / t_best / 1e6 * 1000:.2f}",
                        "errRatio": f"{best.err:.4f}", "speedup": f"{t_a / t_best:.4f}",
                        "needs_instr": int(best.needs_instr), "shape": shape})
    if args.out:
        with open(os.path.join(args.out, f"done-{args.tag}.txt"), "a") as fh:
            fh.write(f"{shape}/{M}\n")
    del ops, cands
    torch.cuda.empty_cache()
    return t_a, t_best, (best.needs_instr if best else False)


def main():
    torch.cuda.set_device(DEV)
    gfx, cu = gfx_cu()
    p2d, pbmm = table_paths()
    P(f"dense_gemm_bench on {torch.cuda.get_device_name(DEV)} {gfx} cu {cu}; tables: {p2d} | {pbmm}")
    shapes = [s.strip() for s in args.shapes.split(",") if s.strip()]
    if args.router and "router" not in shapes:
        shapes.append("router")
    for s in shapes:
        if s not in SHAPES:
            sys.exit(f"unknown shape {s}; known: {','.join(SHAPES)}")
    done = set()
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        f = os.path.join(args.out, f"done-{args.tag}.txt")
        if os.path.exists(f):
            done = {ln.strip() for ln in open(f) if ln.strip()}
    sides = ("P", "D") if args.side == "both" else (args.side,)
    est = {}
    for side in sides:
        ms = [int(m) for m in (args.ms or DEFAULT_MS[side]).split(",") if m]
        for s in shapes:
            for M in ms:
                try:
                    r = run_one(s, M, done)
                except Exception:  # noqa: BLE001
                    P(f"SUMMARY shape={s} M={M} ERROR")
                    traceback.print_exc()
                    continue
                if r is None:
                    continue
                t_a, t_b, instr = r
                calls = SHAPES[s][4] if side == "P" else SHAPES[s][5]
                est.setdefault((side, M), []).append((s, (t_a - t_b) * calls / 1000, instr))
    for (side, M), lst in sorted(est.items()):
        csv_ms = sum(v for _, v, i in lst if not i)
        all_ms = sum(v for _, v, _ in lst)
        det = ", ".join(f"{s} {v:.3f}" for s, v, _ in lst if v > 0)
        note = " (per 32k full P step)" if side == "P" and M == 32768 else (
            " (P: counts assume 32k steps; scale by steps' chunk count)" if side == "P" else "")
        P(f"EST side={side} M={M}: saved ms/step CSV-only {csv_ms:.3f}, incl. [instr] {all_ms:.3f}{note} "
          f"({det or 'none'})")
    P("DONE")


if __name__ == "__main__":
    main()
