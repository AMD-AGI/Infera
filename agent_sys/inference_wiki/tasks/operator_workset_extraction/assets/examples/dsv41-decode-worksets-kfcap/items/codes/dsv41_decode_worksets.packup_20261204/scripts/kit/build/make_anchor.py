#!/usr/bin/env python3
"""In-model per-call anchor table for the three decode worksets, from measure/ws_baseline/kernel_per_call.csv
(tool2 graph replay, cold weight rotation, runs t2wsc1-4_l4k on cluster-1 node-C, 2026-12-02).

usage: make_anchor.py KERNEL_PER_CALL_CSV OUT_JSON
Output: {"source": ..., "ops": {operator_id: {case_id: us_per_call}}}; GEMM shared expert gate_up/down cannot be told
apart by kernel name, so their anchor is the pair sum under the pseudo-case "shared_pair_M<M>".
us/call = profile_ms_per_step / calls_per_step * 1000 (the csv's us_per_call column is empty on some rows).
"""
import csv
import collections
import json
import sys


def main():
    src, out = sys.argv[1], sys.argv[2]
    rows = collections.defaultdict(list)
    with open(src) as f:
        for r in csv.DictReader(f):
            b = int(r["B_per_rank"])
            calls = int(r["calls_per_step"])
            us = float(r["profile_ms_per_step"]) / calls * 1000.0
            rows[b].append((r["op_row"], r["kernel"], calls, us))
    ops = {"dsv41_mxfp8_gemm_decode": {}, "dsv41_sparse_mla_decode": {}, "dsv41_mhc_boundary_decode": {},
           "dsv41_moe_experts_decode": {}}
    for b, lst in sorted(rows.items()):
        m = 6 * b
        g = ops["dsv41_mxfp8_gemm_decode"]
        for row, name in (("attn.wqkv_a", "wqkv_a"), ("attn.wq_b", "wq_b"), ("attn.wo_b", "wo_b")):
            v = [us for r, k, c, us in lst if r == row and k.startswith("_gemm_afp8wfp8")]
            if len(v) == 1:
                g[f"{name}_M{m}"] = round(v[0], 3)
        v = [us for r, k, c, us in lst if r == "mlp.shared_experts" and k.startswith("_gemm_afp8wfp8")]
        if len(v) == 2:
            g[f"shared_pair_M{m}"] = round(sum(v), 3)
        # sparse MLA: the kernel variant with the most calls (38 compressed layers at small B; one variant for all 40
        # layers from B12) + the split reduce when present
        sm = [(c, us) for r, k, c, us in lst if k.startswith("_sparse_mla")]
        if sm:
            c_main, us_main = max(sm)
            red = [us for r, k, c, us in lst if k.startswith("_gfx_sparse_decode_reduce")]
            ops["dsv41_sparse_mla_decode"][f"smla_T{m}"] = round(us_main + (red[0] if red else 0.0), 3)
        # routed MoE: every kernel of the mlp.experts row (sorting x2, quant+sort, moe1, mxfp4 sort, moe2) per call;
        # tool2 ran seeded uniform routing, so this anchors the workset's "secondary" (uniform) cases
        me = [us for r, k, c, us in lst if r == "mlp.experts" and c >= 40]
        if me:
            ops["dsv41_moe_experts_decode"][f"moe_uni_R{4 * m}"] = round(sum(me), 3)
        hb = [us for r, k, c, us in lst if k.startswith("_hc_boundary_partial_kernel")]
        sk = [us for r, k, c, us in lst if k.startswith("_rmsnorm_sinkhorn_kernel")]
        if len(hb) == 1 and len(sk) == 1:
            ops["dsv41_mhc_boundary_decode"][f"mhc_M{m}"] = round(hb[0] + sk[0], 3)
    doc = {"source": src, "note": "tool2 per-op graph replay with cold weight rotation (us per call)", "ops": ops}
    with open(out, "w") as f:
        json.dump(doc, f, indent=1, sort_keys=True)
    for op, d in ops.items():
        print(op, len(d), "anchored cases")


if __name__ == "__main__":
    main()
