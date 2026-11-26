"""Kernel-family totals per step from a trace (main stream and all streams), for the step-D candidate operators."""
import gzip, json, sys, re, collections
FAM = {
 "moe_stage1_a8w4": r"mfma_moe1_silu_mul_afp8_wfp4",
 "moe_stage2_a4w4": r"gemm2_a4w4",
 "bmm_a8w8_mxscale": r"bmm_a8w8_mxscale",
 "gemm_mxfp8_flydsl": r"flydsl_mxpsh|flydsl_bpreshuffle_mxfp8",
 "sparse_mla_fp8": r"_sparse_mla_fp8|_sparse_attn_decode",
 "engram_lookup": r"_engram_lookup",
 "mega_mhc": r"mega_mhc|mhc_post|mhc_pre|hc_prenorm",
 "indexer": r"_pa_mqa_logits|radix_topk",
 "nccl": r"nccl",
 "moe_misc": r"topkGating|moe_sorting|mxfp4_moe_sort|dynamic_per_group_scaled_quant",
}
ev = json.load(gzip.open(sys.argv[1]))["traceEvents"]
steps = int(sys.argv[2])
k = [e for e in ev if e.get("ph") == "X" and e.get("cat") == "kernel"]
main = collections.Counter(e["args"].get("stream") for e in k).most_common(1)[0][0]
tot_main = sum(e["dur"] for e in k if e["args"].get("stream") == main)
for f, pat in FAM.items():
    r = re.compile(pat)
    a = sum(e["dur"] for e in k if r.search(e["name"]))
    m = sum(e["dur"] for e in k if r.search(e["name"]) and e["args"].get("stream") == main)
    print(f"{f:20s} all {a/1000/steps:7.2f} ms/step  main {m/1000/steps:7.2f} ms/step  {100*m/tot_main:5.1f}% of main")
print(f"main-stream kernel time {tot_main/1000/steps:.2f} ms/step (stream {main})")
