#!/usr/bin/env python3
"""Critical-path breakdown of DSV4.1 decode (DSpark verify) steps from one torch-profiler trace, streaming (low memory).

  python3 -I d_step_breakdown.py TRACE [--main-queue 6] [--skip-first 1] [--layers]

Step = the main queue's gpu_user_annotation "execute_context_*" window (the FULL-graph target forward) plus the gap up to
the next window (target lm_head, rejection sampler, DSpark draft forward + draft sampling, input prep for the next step),
so a step's span equals the step period seen in steplog-d (dt_ms).
The classic HIP graph executor spreads one dependency chain over several HW queues (2/4/6/8), so queue = role does NOT
hold; we attribute on the whole-GPU union instead. Every elementary interval goes to the active kernel with the highest
priority (MoE / attention chain > shared expert > Engram), so overlapped shared-expert time is not counted, and
  only RCCL running -> "MoE comm (RCCL)", nothing running -> "GPU idle".
Rows add up to the step span; "kernel" = plain kernel-time sum (overlap included). Used by
analysis/d-step-breakdown.zh-CN.md. --layers prints per-call medians for the main per-layer kernels.
"""
import argparse
import collections
import re
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p_step_breakdown import events  # noqa: E402

# (category, regex, priority) -- first match wins; higher priority wins an overlapped interval
CATS = [
    ("MoE GEMM1", r"mfma_moe1|gemm1_a4w4", 9),
    ("MoE GEMM2 (gemm2_a4w4)", r"gemm2_a4w4", 9),
    ("MoE sort", r"moe_sorting|mxfp4_moe_sort", 9),
    ("MoE router (gate GEMM + top-k)", r"_dsv4_topk|topkGatingSoftplus|^Cijk_Alik_Bljk_BSS_BH_Bias_S_HA_S_SAV_UserArgs_MT64x64x256"
                                       r"|^Cijk_Alik_Bljk_BSS_BH_Bias_S_HA_S_SAV_UserArgs_MT32x16x1024", 9),
    ("MoE comm (RCCL AG + FP8 combine)", r"nccl", 9),
    ("MoE dispatch quant", r"dynamic_per_group_scaled_quant|_dynamic_mxfp4_quant_kernel_rt", 9),
    ("MoE combine quant / dequant-add", r"^quant_kernel|dequant_add_kernel", 9),
    ("MoE residual add", r"CUDAFunctor_add<c10::BFloat16>", 9),
    ("shared expert (gate_up / silu / down)", r"bmm_a8w8_mxscale_t128x192x128_w1x4_nb3_sk1_bd2_(xcd_)?b1|_silu_and_mul_mxfp8|flydsl_mxpsh_96x128x128"
                                              r"|flydsl_mxpsh_96x256|bmm_a8w8_mxscale_t112x128x128", 5),
    ("sparse MLA decode", r"sparse_mla", 9),
    ("attn prep: qnorm/RoPE/KV insert", r"fusedDeepseekV4FullCache", 9),
    ("indexer: mqa logits", r"mqa_logits", 9),
    ("indexer: top-k (radix) + pack", r"radix_topk|_pack_global_topk|_compute_topk_lens|_remap_compact_topk|_prepare_candidates", 9),
    ("indexer: q/k rope + quant, wq_b", r"_q_rope_mxfp4|_k_norm_rope_mxfp4|bmm_a8w8_mxscale_t96x256x128_w1x4_nb3_sk1_bd2_b1", 9),
    ("compressor (fp32 GEMMs / save / SWA)", r"_fused_save_compress_norm|_rope_plain_insert|_zero_kv_blocks|^Cijk_SS_|"
                                             r"^Cijk_Alik_Bljk_BSS_BH_Bias_S_HA_S_SAV_UserArgs_MT(128x192|96x96|64x96|128x96|32x16x256)|hgemm_bf16", 9),
    ("dense attn GEMM wq_a/wkv (1792x5120)", r"bmm_a8w8_mxscale_t(64|48)x128x256", 9),
    ("dense attn GEMM wq_b (32768x1280)", r"flydsl_mxpsh_(192x256|128x128)|flydsl_bpreshuffle_mxfp8.*_k1280", 9),
    ("dense attn GEMM wo_a (bmm 8192x4096)", r"bmm_a8w8_mxscale_t192x256x128|bmm_a8w8_mxscale_t128x128x128|bmm_a8w8_mxscale_t128x256x128", 9),
    ("dense attn GEMM wo_b (5120x8192)", r"bmm_a8w8_mxscale_t96x256x128_w1x4_nb4|bmm_a8w8_mxscale_t96x128x128", 9),
    ("mHC (mega_mhc / pre / post / head)", r"mhc|hc_prenorm|_hc_head_reduce|MeanOps", 9),
    ("Engram lookup", r"_engram_lookup", 3),
    ("Engram post / hash / k6144 GEMM", r"_fused_engram_post_wkv|_hash_ids|k6144", 9),
    ("lm_head (bf16 Cijk)", r"^Cijk_Alik_Bljk_BBS|^Cijk_Ailk_Bjlk_S_B", 9),
    ("sampler / rejection", r"_gumbel_sample|_rejection_kernel|_resample_kernel|_compute_local_logits_stats|_gather_draft_sampled"
                            r"|_insert_resampled|_get_num_sampled|_post_update|bfloat16tofloat32", 9),
    ("activation quant mxfp8 (_kernel / kernel)", r"^_kernel\.kd|^kernel\.kd|add_rmsnorm_quant", 9),
]
OTHER = ("other small (metadata / elementwise / copies)", 9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--main-queue", default="6")
    ap.add_argument("--skip-first", type=int, default=0)
    ap.add_argument("--layers", action="store_true")
    a = ap.parse_args()
    kern, ann = [], []
    for ev in events(a.trace):
        c = ev.get("cat")
        if c == "kernel":
            kern.append((float(ev["ts"]), float(ev["ts"]) + float(ev.get("dur", 0)), str(ev.get("args", {}).get("stream", "")),
                         ev["name"]))
        elif c == "gpu_user_annotation" and ev.get("name", "").startswith("execute_context") and str(ev.get("tid")) == a.main_queue:
            ann.append((float(ev["ts"]), float(ev["ts"]) + float(ev.get("dur", 0)), ev["name"]))
    kern.sort()
    ann.sort()
    rx = [(c, re.compile(r), p) for c, r, p in CATS]
    cache = {}

    def cat(name):
        if name not in cache:
            cache[name] = next(((c, p) for c, r, p in rx if r.search(name)), OTHER)
        return cache[name]

    # step i = [ann[i].start, ann[i+1].start); the last window has no following gap -> dropped
    steps = list(range(a.skip_first, len(ann) - 1))
    tk = collections.defaultdict(float)
    tx = collections.defaultdict(float)
    span_g = span_d = 0.0
    percall = collections.defaultdict(list)
    ki = 0
    for si in steps:
        s, g, e = ann[si][0], ann[si][1], ann[si + 1][0]
        span_g += g - s
        span_d += e - g
        while ki < len(kern) and kern[ki][0] < s:
            ki += 1
        ks = []
        j = ki
        while j < len(kern) and kern[j][0] < e:
            k0, k1, q, n = kern[j]
            c, p = cat(n)
            reg = "G" if k0 <= g else "D"
            # gap kernels: split target-side (lm_head / rejection) from the DSpark draft forward
            ks.append((k0, min(k1, e), c, p, reg, n))
            tk[(reg, c)] += min(k1, e) - k0
            percall[re.sub(r"\(.*", "", n)[:70]].append(k1 - k0)
            j += 1
        # mark the draft part of the gap: from the first _prepare_dflash_inputs kernel on
        dstart = next((k[0] for k in ks if k[4] == "D" and "_prepare_dflash_inputs" in k[5]), e)
        evs = sorted([(k[0], 1, i) for i, k in enumerate(ks)] + [(k[1], -1, i) for i, k in enumerate(ks)])
        act, t = set(), s
        for tt, typ, i in evs:
            if tt > t:
                d = tt - t
                reg = "G" if t < g else ("D1" if t < dstart else "D2")
                if act:
                    pm = max(ks[x][3] for x in act)
                    top = [x for x in act if ks[x][3] == pm]
                    comp = [x for x in top if "comm" not in ks[x][2]]
                    win = comp or top
                    for x in win:
                        tx[(reg, ks[x][2])] += d / len(win)
                else:
                    tx[(reg, "GPU idle (no kernel)")] += d
                t = tt
            (act.add if typ == 1 else act.discard)(i)
        if e > t:
            tx[("G" if t < g else ("D1" if t < dstart else "D2"), "GPU idle (no kernel)")] += e - t
    n = len(steps)
    sg, sd = span_g / n / 1e3, span_d / n / 1e3
    sp = sg + sd
    print(f"{n} steps: mean period {sp:.2f} ms = graph window {sg:.2f} + gap {sd:.2f}")
    names = {"G": "target forward (FULL graph)", "D1": "gap: lm_head + rejection + prep", "D2": "gap: DSpark draft + draft sample"}
    for reg in ("G", "D1", "D2"):
        rows = sorted(((v, c) for (r, c), v in tx.items() if r == reg), reverse=True)
        tot = sum(v for v, _ in rows) / n / 1e3
        print(f"\n== {names[reg]}: {tot:.2f} ms ({100 * tot / sp:.1f}%)")
        print(f"{'category':48s} {'kernel':>8s} {'crit':>8s} {'%step':>6s}")
        for v, c in rows:
            kt = tk.get(("G" if reg == "G" else "D", c), 0) / n / 1e3 if reg == "G" else float("nan")
            print(f"{c:48s} {kt:8.3f} {v / n / 1e3:8.3f} {100 * v / n / 1e3 / sp:5.1f}%")
    tot = collections.defaultdict(float)
    for (r, c), v in tx.items():
        tot[c] += v
    print("\n== whole step (all regions)")
    for c, v in sorted(tot.items(), key=lambda x: -x[1]):
        print(f"{c:48s} {v / n / 1e3:8.3f} {100 * v / n / 1e3 / sp:5.1f}%")
    if a.layers:
        print("\n== per-call medians (us), calls/step")
        for k, v in sorted(percall.items(), key=lambda x: -sum(x[1])):
            if sum(v) / n > 300:
                print(f"{st.median(v):8.1f} {len(v) / n:6.1f} {sum(v) / n / 1e3:7.3f} ms  {k}")


if __name__ == "__main__":
    main()
