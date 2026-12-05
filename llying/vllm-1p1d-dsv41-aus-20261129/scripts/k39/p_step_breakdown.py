#!/usr/bin/env python3
"""Critical-path breakdown of full prefill steps from one torch-profiler trace (.json / .json.gz), streaming (low memory).

  python3 -I p_step_breakdown.py TRACE [--steps 1,2,3] [--tokens 16384] [--main-queue 6] [--aux-queue 2]

Steps = the main queue's gpu_user_annotation "execute_context_1(<tokens>)..." windows (index 0 is usually a cold step).
In ROCm traces the kernel "stream" is the HW queue. Every elementary time interval of a step is attributed once:
  main queue busy                 -> the category of the main-queue kernel(s) running
  main idle, other compute busy   -> that category, marked [main idle]   (aux queue: shared expert, Engram, ...)
  main idle, only RCCL running    -> MoE comm [main idle]
  nothing running                 -> GPU idle
so the rows add up to the step span. "kernel ms" is the plain kernel-time sum (overlapped time included).
Also prints, per full-token MoE layer (3 chunks), the main-queue idle between the router top-k and the first gemm1
("head") and between the last gemm2 and the residual add ("tail"). Used by analysis/p-step-breakdown.zh-CN.md.
"""
import argparse
import collections
import gzip
import json
import re
import statistics as st

CATS = [
    ("MoE GEMM1", r"gemm1_a4w4"),
    ("MoE GEMM2", r"gemm2_a4w4"),
    ("MoE sort", r"moe_sorting|mxfp4_moe_sort|sort_quant_kernel"),
    ("MoE router (gate GEMM + top-k)", r"topkGatingSoftplus|_rocm_fp32_router_gemm|^Cijk_"),
    ("MoE comm (RCCL AG / FP8 send-recv)", r"nccl"),
    ("MoE dispatch quant (mxfp4)", r"_dynamic_mxfp4_quant_kernel_rt"),
    ("MoE combine quant / dequant-add (fp8)", r"^quant_kernel|dequant_add_kernel"),
    ("MoE residual add", r"CUDAFunctor_add<c10::BFloat16>"),
    ("sparse MLA", r"_sparse_mla"),
    ("attn prep: qnorm/RoPE/KV insert (FullCache)", r"fusedDeepseekV4FullCache"),
    ("indexer", r"mqa_logits|radix_topk|topKPerRow|topk_per_row|_q_rope_mxfp4|_k_norm_rope_mxfp4|_prefill_topk_global"
                r"|_pack_global_topk|_compute_topk_lens|_mask_candidates"),
    ("compressor / SWA", r"_fused_save_compress_norm|_rope_plain_insert|_zero_kv_blocks"),
    ("mHC", r"mhc|hc_prenorm|_hc_head_reduce"),
    ("Engram lookup", r"_engram_lookup"),
    ("Engram post / hash", r"_fused_engram_post_wkv|_hash_ids"),
    ("dense GEMM (mxfp8 FlyDSL / bmm)", r"flydsl_|bmm_a8w8"),
    ("dense bf16 GEMM (hgemm / wvSplitK)", r"hgemm_bf16|wvSplitK"),
    ("activation quant mxfp8 (_kernel)", r"^_kernel\.kd"),
    ("norm", r"rms_norm|MeanOps"),
]
OTHER = "other small (metadata / elementwise / Triton)"


def events(path):
    """Yield the trace's X events one by one (raw_decode over a 1 MiB rolling buffer)."""
    dec = json.JSONDecoder()
    f = gzip.open(path, "rt") if path.endswith(".gz") else open(path)
    buf = ""
    while True:
        chunk = f.read(1 << 20)
        if not chunk:
            return
        buf += chunk
        i = buf.find('"traceEvents"')
        if i >= 0:
            buf = buf[buf.index("[", i) + 1:]
            break
    eof = False
    while True:
        s = buf.lstrip(" \n\r\t,")
        if s.startswith("]"):
            return
        try:
            ev, end = dec.raw_decode(s)
        except json.JSONDecodeError:
            if eof:
                return
            chunk = f.read(1 << 20)
            eof = not chunk
            buf = s + chunk
            continue
        buf = s[end:]
        if ev.get("ph") == "X":
            yield ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--steps", default="1,2,3")
    ap.add_argument("--tokens", default="16384")
    ap.add_argument("--main-queue", default="6")
    ap.add_argument("--aux-queue", default="2")
    a = ap.parse_args()
    kern, ann = [], []
    for ev in events(a.trace):
        c = ev.get("cat")
        if c == "kernel":
            kern.append((float(ev["ts"]), float(ev["ts"]) + float(ev.get("dur", 0)),
                         str(ev.get("args", {}).get("stream", "")), ev["name"]))
        elif c == "gpu_user_annotation" and (f"({a.tokens})" in ev.get("name", "") or (a.tokens == "any" and ev.get("name", "").startswith("execute_context"))) and str(ev.get("tid")) == a.main_queue:
            ann.append((float(ev["ts"]), float(ev["ts"]) + float(ev.get("dur", 0))))
    kern.sort()
    ann.sort()
    rx = [(c, re.compile(r)) for c, r in CATS]

    def cat(name, q):
        if q == a.aux_queue and not re.search(r"nccl|_dynamic_mxfp4_quant|^quant_kernel|dequant_add", name):
            return "shared expert (aux queue)"
        for c, r in rx:
            if r.search(name):
                return c
        return OTHER

    idx = [int(x) for x in a.steps.split(",")]
    tk, tx, span = collections.defaultdict(float), collections.defaultdict(float), 0.0
    heads, tails = [], []
    for wi in idx:
        s, e = ann[wi]
        ks = [(k0, k1, cat(n, q), q, n) for k0, k1, q, n in kern if s <= k0 <= e]
        e = max(e, max(k[1] for k in ks))
        span += e - s
        for k in ks:
            tk[k[2]] += k[1] - k[0]
        evs = sorted([(k[0], 1, i) for i, k in enumerate(ks)] + [(k[1], -1, i) for i, k in enumerate(ks)])
        act, t = set(), s
        for tt, typ, i in evs:
            if tt > t:
                d = tt - t
                main = [j for j in act if ks[j][3] == a.main_queue]
                side = [j for j in act if ks[j][3] != a.main_queue and "comm" not in ks[j][2]]
                comm = [j for j in act if "comm" in ks[j][2]]
                if main:
                    for j in main:
                        tx[ks[j][2]] += d / len(main)
                elif side:
                    for j in side:
                        tx[ks[j][2] + " [main idle]"] += d / len(side)
                elif comm:
                    tx["MoE comm (RCCL AG / FP8 send-recv) [main idle]"] += d
                else:
                    tx["GPU idle (no kernel)"] += d
                t = tt
            (act.add if typ == 1 else act.discard)(i)
        if e > t:
            tx["GPU idle (no kernel)"] += e - t
        # per MoE layer head / tail idle on the main queue
        tops = [k for k in ks if "topkGatingSoftplus" in k[4]]
        for i, tp in enumerate(tops):
            nxt = tops[i + 1][0] if i + 1 < len(tops) else e
            seg = [k for k in ks if tp[0] <= k[0] < nxt]
            g1 = [k for k in seg if "gemm1_a4w4" in k[4]]
            g2 = [k for k in seg if "gemm2_a4w4" in k[4]]
            add = [k for k in seg if "CUDAFunctor_add<c10::BFloat16>" in k[4]]
            if len(g1) >= 2 and add:
                heads.append((g1[0][0] - tp[1]) / 1e3)
                tails.append((add[0][0] - g2[-1][1]) / 1e3)
    n = len(idx)
    sp = span / n / 1e3
    print(f"steps {idx}: mean span {sp:.2f} ms")
    print(f"{'category':48s} {'kernel':>8s} {'main':>8s} {'+idle':>7s} {'=crit':>8s} {'%':>6s}")
    keys = set(tk) | {k.replace(" [main idle]", "") for k in tx}
    out = []
    for c in keys:
        kt, b, b2 = tk.get(c, 0) / n / 1e3, tx.get(c, 0) / n / 1e3, tx.get(c + " [main idle]", 0) / n / 1e3
        out.append((b + b2, c, kt, b, b2))
    for tot, c, kt, b, b2 in sorted(out, reverse=True):
        print(f"{c:48s} {kt:8.2f} {b:8.2f} {b2:7.2f} {tot:8.2f} {100 * tot / sp:5.1f}%")
    if heads:
        print(f"full MoE layers: {len(heads) / n:.0f}/step, head idle mean {st.mean(heads):.3f} ms (median "
              f"{st.median(heads):.3f}), tail idle mean {st.mean(tails):.3f} ms")


if __name__ == "__main__":
    main()
