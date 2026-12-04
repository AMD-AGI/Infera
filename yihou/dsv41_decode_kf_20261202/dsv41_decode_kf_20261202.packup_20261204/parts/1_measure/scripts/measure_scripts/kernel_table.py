#!/usr/bin/env python3
"""Per-kernel GPU time table from kineto chrome traces (*.trace.json.gz / *.json), mapped to decode op families.

Usage: kernel_table.py --steps N [--family-map FILE] [--top 60] [--json OUT] TRACE [TRACE ...]
- Sums device kernel events (cat 'kernel', plus 'gpu_memcpy'/'gpu_memset' reported separately) per trace,
  divides by --steps (forward steps / DSPARK iterations inside the profiled window) to get per-step microseconds.
- Several traces (one per rank) are averaged per kernel name (mean over ranks) and also reported as max-rank busy time.
- Family mapping: ordered (regex, family) rules; first match wins; unmatched -> 'other'. Default rules below are
  provisional and must be checked against the actual kernel names (they are printed with their family).
Stdlib only.
"""
import argparse
import gzip
import json
import re
import sys
from collections import defaultdict

DEFAULT_RULES = [
    # ordered; first match wins. Checked against 5d521f0d2a kernel names (tool3 t3g_b32_l128k, 2026-12-02).
    (r"pa_mqa_logits|mqa_logits|fp4_indexer|index_q_|index_k_|indexer", "indexer_logits_q"),
    (r"topk_mode_1|topk_transform|candidate_block|_candidate|topk_split_select|topk_main", "indexer_topk_select"),
    (r"_sparse_mla|pa_decode_sparse|sparse_split_reduce|sparse_decode_reduce|flash_mla|compact_attention|_init_compressed_attn", "sparse_attention"),
    (r"fused_k_norm_rope|norm_rope|rope_store|kv_store|set_swa|c1_decode|c2_decode|compress", "kv_write_rope_compress"),
    (r"mfma_moe|gemm2_a4w4|a4w4|fused_moe|moe_sorting|MoeSorting|mxfp4_moe_sort|fused_mx_quant_moe_sort|moe_align", "moe_experts"),
    (r"topk_gating|router_gate|grouped_topk|biased_grouped|topk_softmax|sqrtsoftplus|router_gemv|split_k_gemv", "moe_router_topk"),
    (r"nccl|rccl|allgather|all_gather|allreduce|all_reduce|reduce_scatter|cross_device|quick_reduce|custom_ar", "collective"),
    (r"hc_boundary|mhc|sinkhorn|hc_mix|hc_pre|hc_post|hc_head|hc_combine|rmsnorm|rms_norm|layernorm", "mhc_norm"),
    (r"bmm_a8w8|batched_gemm|wo_a|inverse_rope_group_quant", "wo_a_batched"),
    (r"afp8wfp8|gemm_a8w8|blockscale|a8w8", "gemm_fp8_dense"),
    (r"Cijk|hgemm|hipblaslt|wvSplitK|_mm_", "gemm_bf16_hipblaslt"),
    (r"mxfp8_quant|dynamic_per_group|act_quant|fake_quant|_quant_kernel", "act_quant"),
    (r"silu_and_mul|silu_mul|swiglu", "act_silu"),
    (r"engram", "engram"),
    (r"argmax|markov|accept|sampl|multinomial|verify|softmax", "sampling_accept_draft_head"),
    (r"copyBuffer|Memcpy|memset|fillBuffer", "copy"),
    (r"elementwise|vectorized|reduce_kernel|index_select|gather|scatter|arange|masked_fill|Fill|cat_|CatArray|mask_indices|page_table|rotary", "elementwise_misc"),
]


def load_events(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        data = json.load(f)
    return data.get("traceEvents", data if isinstance(data, list) else [])


PHASE_FAM = {}  # (phase, family) -> us, filled per trace; phases from gpu_user_annotation "step[VERIFY bs=..]" ranges


def table(path):
    import bisect
    kern = defaultdict(lambda: [0.0, 0])
    other = defaultdict(float)
    evs = load_events(path)
    ann = sorted((float(e["ts"]), float(e["ts"]) + float(e.get("dur", 0)), e["name"].split()[0].strip("step[").rstrip("]"))
                 for e in evs if e.get("ph") == "X" and str(e.get("cat", "")).lower() == "gpu_user_annotation"
                 and str(e.get("name", "")).startswith("step["))
    starts = [a[0] for a in ann]
    phase = defaultdict(float)
    kphase = defaultdict(float)
    for e in evs:
        if e.get("ph") != "X":
            continue
        cat = str(e.get("cat", "")).lower()
        if cat == "kernel":
            k = kern[e.get("name", "?")]
            d = float(e.get("dur", 0.0))
            k[0] += d
            k[1] += 1
            t = float(e.get("ts", 0)); i = bisect.bisect_right(starts, t) - 1
            ph = ann[i][2] if i >= 0 and t < ann[i][1] else "outside"
            phase[ph] += d
            kphase[(ph, e.get("name", "?"))] += d
        elif cat in ("gpu_memcpy", "gpu_memset"):
            other[cat] += float(e.get("dur", 0.0))
    other["_phase"] = phase
    other["_kphase"] = kphase
    return kern, other


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--steps", type=float, required=True, help="steps inside the profiled window (per trace)")
    ap.add_argument("--family-map", help="JSON list of [regex, family] (replaces the defaults)")
    ap.add_argument("--top", type=int, default=60)
    ap.add_argument("--json")
    a = ap.parse_args()
    rules = DEFAULT_RULES if not a.family_map else [tuple(x) for x in json.load(open(a.family_map))]
    rules = [(re.compile(r, re.I), f) for r, f in rules]

    def fam(name):
        for r, f in rules:
            if r.search(name):
                return f
        return "other"

    per = [table(p) for p in a.traces]
    names = set().union(*[k.keys() for k, _ in per])
    rows = []
    for n in names:
        us = [k[n][0] if n in k else 0.0 for k, _ in per]
        cnt = [k[n][1] if n in k else 0 for k, _ in per]
        rows.append({"kernel": n, "family": fam(n), "us_per_step_mean": sum(us) / len(us) / a.steps,
                     "calls_per_step_mean": sum(cnt) / len(cnt) / a.steps})
    total = sum(r["us_per_step_mean"] for r in rows)
    busy = [sum(v[0] for v in k.values()) / a.steps for k, _ in per]
    for r in rows:
        r["share"] = r["us_per_step_mean"] / total if total else 0.0
    rows.sort(key=lambda r: -r["us_per_step_mean"])
    fams = defaultdict(float)
    for r in rows:
        fams[r["family"]] += r["us_per_step_mean"]
    print(f"traces={len(per)} steps={a.steps} kernel_busy_us_per_step mean={total:.1f} per-rank={[round(b, 1) for b in busy]}")
    print(f"memcpy/memset us/step (rank mean): " + ", ".join(
        f"{c}={sum(o.get(c, 0) for _, o in per) / len(per) / a.steps:.1f}" for c in ("gpu_memcpy", "gpu_memset")))
    print("\n## families")
    for f, us in sorted(fams.items(), key=lambda x: -x[1]):
        print(f"{f:24s} {us:10.1f} us/step  {us / total:6.1%}")
    ph = defaultdict(float); fph = defaultdict(float)
    for _, o in per:
        for k, v in o["_phase"].items():
            ph[k] += v / len(per) / a.steps
        for (p_, n), v in o["_kphase"].items():
            fph[(p_, fam(n))] += v / len(per) / a.steps
    print("\n## phase (gpu_user_annotation step[...] ranges)")
    for k, v in sorted(ph.items(), key=lambda x: -x[1]):
        print(f"{k:24s} {v:10.1f} us/step  {v / total:6.1%}")
    print("\n## family x phase (us/step)")
    phases = sorted(ph, key=lambda x: -ph[x])
    print(f"{'family':24s} " + " ".join(f"{p_:>10s}" for p_ in phases))
    for f_, us in sorted(fams.items(), key=lambda x: -x[1]):
        print(f"{f_:24s} " + " ".join(f"{fph.get((p_, f_), 0):10.1f}" for p_ in phases))
    print(f"\n## top {a.top} kernels")
    for r in rows[: a.top]:
        print(f"{r['us_per_step_mean']:9.1f} us {r['share']:6.1%} x{r['calls_per_step_mean']:6.1f}  [{r['family']}]  {r['kernel'][:150]}")
    if a.json:
        json.dump({"traces": a.traces, "steps": a.steps, "total_us_per_step": total, "busy_per_rank": busy,
                   "families": fams, "phases": ph, "family_phase": {f"{k[0]}|{k[1]}": v for k, v in fph.items()},
                   "rows": rows}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
