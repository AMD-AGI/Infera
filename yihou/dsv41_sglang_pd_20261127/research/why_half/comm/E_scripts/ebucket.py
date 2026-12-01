#!/usr/bin/env python3
"""LENS E bucket table, same regex for both engines. Input: kdump.py output files. Prints ms/step and calls/step per bucket.
Usage: ebucket.py <kdump.txt>..."""
import re, sys, collections
B = [("comm", r"nccl"),
     ("moe_gemm_full", r"mfma_moe\S*_bf16\S*_t64|gemm[12]_a4w4\S*_bm128_"),
     ("moe_gemm_tail", r"mfma_moe|gemm[12]_a4w4|flydsl_moe"),
     ("moe_aux(sort,gate)", r"moe_sorting|moe_sort_kernel|topk_gating|topkGating"),
     ("moe_act_quant", r"dynamic_per_group_scaled_quant"),
     ("sparse_mla", r"opus_mla|_sparse_mla"),
     ("indexer", r"mqa_logits|topk_main_kernel|radix_topk|index_q_rope|q_rope_mxfp4"),
     ("mhc", r"mhc|hc_|sinkhorn"),
     ("dense_gemm", r"flydsl_mxfp8_gemm|flydsl_mxpsh|flydsl_bpreshuffle|bmm_a8w8|Cijk|hgemm|_gemm_afp8wfp8"),
     ("kv_write/rope", r"fused_k_norm_rope|fusedDeepseekV4FullCache|inverse_rope|compress"),
     ("quant_other", r"quant|mxfp8|scale_layout"),
     ("engram", r"engram"),
     ("act(silu)", r"silu")]
def bucket(n):
    for k, p in B:
        if re.search(p, n): return k
    return "other"
for f in sys.argv[1:]:
    agg = collections.defaultdict(lambda: [0.0, 0.0]); tot = 0
    for line in open(f):
        m = re.match(r"\s*([\d.]+) ms\s+([\d.]+) calls\s+[\d.]+ us/call\s+(.*)", line)
        if not m: continue
        b = bucket(m.group(3)); agg[b][0] += float(m.group(1)); agg[b][1] += float(m.group(2)); tot += float(m.group(1))
    print(f"== {f}  total(>=0.05ms kernels)={tot:.1f}")
    for k, _ in B + [("other", "")]:
        if k in agg: print(f"   {k:22s} {agg[k][0]:7.1f} ms  {agg[k][1]:6.1f} calls")
