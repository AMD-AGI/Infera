#!/usr/bin/env python3
"""Per-step indexer (and other small-op) kernel times vs context, both engines.
Usage: idx_steps.py sglang <trace...> | idx_steps.py vllm <trace> <ctx_csv: comma list of ctx_sum per full step in order>
Groups (regex on kernel name):"""
import gzip, json, re, sys, collections
G = [("idx_logits", r"mqa_logits"),
     ("idx_topk", r"topk_main_kernel|radix_topk|topKPerRow"),
     ("idx_aux", r"index_q_rope|q_rope_mxfp4|prefill_row_plan|prefill_cta_info|prefill_schedule_prep|pad_page_table|expand_index_page_table|compact_dense_row|count_valid_row|prefill_topk_global|remap_compact|apply_candidate|candidate"),
     ("moe_aq", r"dynamic_per_group_scaled_quant"),
     ("mxfp8_q", r"_mxfp8_quant_kernel|^_kernel\.kd$|rmsnorm_fake_quant|scale_layout|add_rmsnorm_quant"),
     ("silu", r"silu_and_mul"),
     ("gating", r"topk_gating|topkGating"),
     ("sort", r"moe_sorting|mxfp4_moe_sort"),
     ("meta", r"page_table|swa_token|swa_indices|combine_topk_swa|combined_to_csr|init_compressed_attn|req_to_token|arange|FillFunctor|compare_scalar|CompareFunctor|masked_fill|repeat_interleave|compute_cuda_kernel|Memcpy|direct_copy|index_elementwise|vectorized_gather_kernel|zero_kv_blocks|elementwise_kernel_with_index")]
def grp(n):
    for k, p in G:
        if re.search(p, n): return k
    return None
eng = sys.argv[1]
paths = sys.argv[2:] if eng == "sglang" else [sys.argv[2]]
ctxs = [int(x) for x in sys.argv[3].split(",")] if eng == "vllm" else None
print("rank step E_ctx wall " + " ".join(k for k, _ in G) + "  [ms; logits calls; topk calls]")
for p in paths:
    d = json.load(gzip.open(p)); ev = d.get("traceEvents", d)
    X = [e for e in ev if e.get("ph") == "X"]
    if eng == "sglang":
        st = [e for e in X if str(e.get("name","")).startswith("step[") and e.get("cat") == "gpu_user_annotation" and e["dur"] < 1.5e6]
    else:
        st = []
        for e in X:
            m = re.match(r"execute_context_(\d+)\((\d+)\)_generation_0\(0\)", str(e.get("name","")))
            if e.get("cat") == "gpu_user_annotation" and m and int(m.group(2)) >= 16000 and e["dur"] > 1e5: st.append(e)
    st.sort(key=lambda e: e["ts"])
    kern = sorted([e for e in X if e.get("cat") == "kernel"], key=lambda e: e["ts"])
    tag = re.search(r"TP-\d|dp\d", p).group(0)
    for i, s in enumerate(st):
        t0, t1 = s["ts"], s["ts"] + s["dur"]
        if eng == "sglang":
            csk = int(re.search(r"c_sk=(\d+)", s["name"]).group(1)); E = csk - 8192
        else:
            E = ctxs[i] + 8192 if ctxs and i < len(ctxs) else -1
        agg = collections.Counter(); nl = nt = 0
        for k in kern:
            if t0 <= k["ts"] < t1:
                g = grp(k["name"])
                if g: agg[g] += k["dur"] / 1e3
                if g == "idx_logits": nl += 1
                if g == "idx_topk": nt += 1
        print(f"{tag} {i} {E} {s['dur']/1e3:.0f} " + " ".join(f"{agg[k]:.2f}" for k, _ in G) + f"  {nl} {nt}  {s['name'][:40]}")
