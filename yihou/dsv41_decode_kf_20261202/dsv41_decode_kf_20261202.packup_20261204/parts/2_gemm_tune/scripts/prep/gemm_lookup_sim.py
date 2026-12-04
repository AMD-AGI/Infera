#!/usr/bin/env python3
"""Offline simulation of the aiter 581579ab tuned-config lookups for every GEMM/GEMV of the
DSv4.1-Flash D decode step (SGLang 5d521f0d2a, MI355X gfx950, 256 CU), per graph bucket.

Reads only files under prep/aiter_src (a checkout of ROCm/aiter at 581579ab). No GPU.
Usage: python3 -I gemm_lookup_sim.py <aiter_src> <out_csv>

Lookup rules replicated (file:line in aiter 581579ab):
  getPaddedM                csrc/py_itfs_cu/gemm_common.cu:17-51
  CK/group32 csv            aiter/ops/gemm_op_a8w8.py:582-632 (exact, gl0, gl1)
  bf16 tgemm csv            aiter/tuned_gemm.py:112-160 (exact, gl0, gl1)
  mxscale BMM csv           aiter/ops/opus/policy.py:744-789 (exact, gl0, gl1)
  Triton JSON (group32 run) aiter/ops/triton/utils/gemm_config_utils.py:62-125
                            (first M_LEQ_<bound> with M <= bound; file M_BOUNDS)
"""
import csv
import glob
import json
import os
import sys

GFX, CU = "gfx950", "256"


def next_pow2(m):
    return 1 if m <= 1 else 1 << (m - 1).bit_length()


def padded_m(m, n, k, gl):
    if gl == 0:
        if 0 < m < 16:
            return next_pow2(m)
        if m <= 256:
            return (m + 15) // 16 * 16
        if m <= 1024:
            return (m + 31) // 32 * 32
        if m <= 4096:
            return (m + 63) // 64 * 64
        return (m + 127) // 128 * 128
    if m > 8192 and n > 4096:
        return 8192
    return next_pow2(m)


def walk(has, m, n, k):
    """exact -> gl0 -> gl1, as the CK / bf16 / BMM lookups do."""
    if has(m):
        return "exact", m
    for gl in (0, 1):
        pm = padded_m(m, n, k, gl)
        if has(pm):
            return f"padded_gl{gl}", pm
    return "miss", None


class Tables:
    def __init__(self, root):
        cfg = os.path.join(root, "aiter", "configs")
        self.g32 = set()
        for f in [os.path.join(cfg, "a8w8_blockscale_group32_tuned_gemm.csv")] + glob.glob(
            os.path.join(cfg, "model_configs", "*a8w8_blockscale_group32_tuned_gemm*.csv")
        ):
            if "untuned" in f:
                continue
            for r in csv.DictReader(open(f)):
                if r.get("gfx") == GFX and r["cu_num"] == CU:
                    self.g32.add((int(r["M"]), int(r["N"]), int(r["K"])))
        self.bmm = {}
        for f in [os.path.join(cfg, "batched_gemm_a8w8_blockscale_mxscale_bpreshuffle_tuned.csv")] + glob.glob(
            os.path.join(cfg, "model_configs", "*batched_gemm_a8w8_blockscale_mxscale_bpreshuffle_tuned*.csv")
        ):
            if "untuned" in f:
                continue
            for r in csv.DictReader(open(f)):
                if r.get("gfx") == GFX and r["cu_num"] == CU:
                    key = (int(r["b"]), int(r["m"]), int(r["n"]), int(r["k"]), r["w_scale_block"])
                    self.bmm[key] = r["libtype"]
        self.bf16 = {}
        for f in [os.path.join(cfg, "bf16_tuned_gemm.csv")] + glob.glob(
            os.path.join(cfg, "model_configs", "*bf16_tuned_gemm*.csv")
        ):
            if "untuned" in f:
                continue
            for r in csv.DictReader(open(f)):
                if (
                    r.get("gfx") == GFX
                    and r["cu_num"] == CU
                    and r["bias"] == "False"
                    and r["dtype"] == "torch.bfloat16"
                    and r["outdtype"] == "torch.bfloat16"
                    and r["scaleAB"] == "False"
                    and r["bpreshuffle"] == "False"
                ):
                    self.bf16[(int(r["M"]), int(r["N"]), int(r["K"]))] = r["libtype"]
        self.tdir = os.path.join(
            root, "aiter", "ops", "triton", "configs", "gfx950", "triton", "gemm", "gemm_afp8wfp8_a32_w32x32"
        )

    def triton(self, m, n, k):
        f = os.path.join(self.tdir, f"GEMM-AFP8WFP8_A32_W32X32-N={n}-K={k}.json")
        if not os.path.exists(f):
            return "untuned_default_any", None
        d = json.load(open(f))
        bounds = d.get("M_BOUNDS") or [1, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
        for b in bounds:
            if m <= b and f"M_LEQ_{b}" in d:
                return ("exact" if b == m else "bucket"), b
        return "any", None

    def g32_csv(self, m, n, k):
        return walk(lambda x: (x, n, k) in self.g32, m, n, k)

    def bmm_csv(self, b, m, n, k, blk):
        st, pm = walk(lambda x: (b, x, n, k, blk) in self.bmm, m, n, k)
        lib = self.bmm.get((b, pm, n, k, blk)) if pm else None
        return st, pm, lib

    def bf16_csv(self, m, n, k):
        st, pm = walk(lambda x: (x, n, k) in self.bf16, m, n, k)
        lib = self.bf16.get((pm, n, k)) if pm else None
        return st, pm, lib


BUCKETS = {"S(B1-20)": [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20],
           "M(B21-40)": [22, 24, 26, 28, 30, 32, 40]}
EAGER_B = {"S(B1-20)": list(range(1, 21)), "M(B21-40)": list(range(21, 41))}

# (op, phase, call_site, backend, dtype, N, K, G, rows_per_bs, kind, layers, M_note)
# kind: tri = aiter group32 -> Triton GEMM-AFP8WFP8_A32_W32X32 JSON; bmm = aiter mxscale BMM bpreshuffle csv;
#       bf16 = aiter tgemm bf16 csv; gemv = sglang Triton split-K GEMV (M<=64, hard-coded tiles);
#       hip = torch -> hipBLASLt heuristic (no aiter table); sgltri = sglang in-tree Triton, hard-coded tiles
OPS = [
    ("wqkv_a", "verify", "srt/models/deepseek_v4.py:1121 (def); call :2217 (_forward_prepare_multi_stream_hip) / :2033 / :2312, variant chosen at :2870-2921", "aiter gemm_a8w8_blockscale group32 -> Triton gemm_afp8wfp8", "MXFP8 (fp8 e4m3 + e8m0 32x32 W / 1x32 A)", 1792, 5120, 1, 6, "tri", "40 target layers", "M=6*bs"),
    ("wq_b", "verify", "srt/models/deepseek_v4.py:1144 (def); call :2236/:2239 (hip multi-stream) or :2383/:2387", "aiter group32 -> Triton gemm_afp8wfp8", "MXFP8", 32768, 1280, 1, 6, "tri", "40", "M=6*bs"),
    ("wo_a (batched, G=8)", "verify", "srt/models/deepseek_v4.py:3034-3062 -> amd/deepseek_v4_wo_a_fp8.py:142-158,270-282", "aiter batched_gemm_a8w8_mxscale_bpreshuffle (flydsl/opus per row)", "MXFP8 32x32", 1024, 4096, 8, 6, "bmm", "40", "M=6*bs per group"),
    ("wo_b", "verify", "srt/models/deepseek_v4.py:1184 (def); :3228 in _project_wo_b (fused mori wo_b+AR at :3224-3227 off by default)", "aiter group32 -> Triton gemm_afp8wfp8", "MXFP8", 5120, 8192, 1, 6, "tri", "40", "M=6*bs"),
    ("shared_expert gate_up (TP1)", "verify", "srt/models/deepseek_v2.py:907 (TP1 MLP), :315 (def), :389/:402 (call)", "aiter group32 -> Triton gemm_afp8wfp8", "MXFP8", 4608, 5120, 1, 6, "tri", "MoE layers", "M=6*bs local rows"),
    ("shared_expert down (TP1)", "verify", "srt/models/deepseek_v2.py:323 (def), :502 (call)", "aiter group32 -> Triton gemm_afp8wfp8", "MXFP8", 5120, 2304, 1, 6, "tri", "MoE layers", "M=6*bs local rows"),
    ("engram wkv", "verify", "srt/layers/engram.py:1836 (def), :1875 (call)", "aiter group32 -> Triton gemm_afp8wfp8", "MXFP8", 25600, 6144, 1, 6, "tri", "layers 1,14", "M=6*bs"),
    ("indexer wq_b", "verify", "srt/layers/attention/dsv4/dsv41_sparse.py:229 (def); dsv4/low_ratio_backend_hip.py:162/:181 (call)", "aiter group32 -> Triton gemm_afp8wfp8 [dtype inferred: dsv41 tables carry N=4096,K=1280]", "MXFP8 [inferred]", 4096, 1280, 1, 6, "tri", "layers 2,8,14,20,24,28,32,36", "M=6*bs"),
    ("indexer weights_proj (M<=64)", "verify", "dsv4/low_ratio_backend_hip.py:163 / :130-146; kernels/ops/gemm/router_gemv_hip.py:14-34", "sglang Triton split-K GEMV rocm_router_gemv_split_k", "bf16 in, fp32 partials", 32, 5120, 1, 6, "gemv", "8 indexer layers", "M=6*bs<=64"),
    ("indexer weights_proj (M>64)", "verify", "dsv41_sparse.py:283-288 -> unquant.py:1131-1153 tgemm.mm", "aiter tgemm.mm bf16 table", "bf16", 32, 5120, 1, 6, "bf16", "8 indexer layers", "M=6*bs>64"),
    ("indexer wk (index K)", "verify", "dsv41_sparse.py:261-264 (tiny_gemm off on HIP :193-202) -> nn.Linear", "torch F.linear -> hipBLASLt", "bf16", 128, 512, 1, 6, "hip", "kv-source layers 2,8,14,20", "M<=6*bs (compressed entries)"),
    ("compressor wkv_gate (ratio 2)", "verify", "dsv41_sparse.py:162-177 -> kernels/ops/gemm/bf16_fp32.py:105-109", "torch.mm(out_dtype=fp32) -> hipBLASLt", "bf16 in, fp32 out", 1024, 5120, 1, 6, "hip", "layers 2,8,14", "M=6*bs"),
    ("compressor wkv (ratio 1)", "verify", "dsv41_sparse.py:162-163 (nn.Linear)", "torch F.linear -> hipBLASLt", "bf16", 512, 5120, 1, 6, "hip", "layer 20", "M=6*bs"),
    ("router gate (4Tp<=64)", "verify", "amd/deepseek_v2_hip_moe.py:45-54 -> rocm_linear_utils.py:38-56", "sglang Triton split-K GEMV", "bf16 in, fp32 out", 384, 5120, 1, 24, "gemv", "MoE layers", "M=4*6*bs (gathered)"),
    ("router gate (4Tp>64)", "verify", "deepseek_v2.py:575-612 -> rocm_linear_utils.py:30-35 tgemm.mm", "aiter tgemm.mm bf16 table", "bf16", 384, 5120, 1, 24, "bf16", "MoE layers", "M=4*6*bs (gathered)"),
    ("lm_head (verify logits)", "verify", "srt/layers/logits_processor.py:95 (aiter lm_head gfx1250-only), :1501-1505 torch.matmul", "torch.matmul -> hipBLASLt", "bf16", 129280, 5120, 1, 6, "hip", "once", "M=6*bs"),
    ("draft wq_a", "draft", "srt/models/deepseek_v4_dspark.py:118 (fuse_wqa_wkv=False), :194 (call)", "aiter group32 -> Triton gemm_afp8wfp8", "MXFP8", 1280, 5120, 1, 5, "tri", "3 draft layers", "M=5*bs"),
    ("draft wkv", "draft", "deepseek_v4_dspark.py:151-153 (kv_proj_only), :297/:308", "aiter group32 -> Triton gemm_afp8wfp8", "MXFP8", 512, 5120, 1, 5, "tri", "3", "M=5*bs"),
    ("draft wq_b", "draft", "deepseek_v4_dspark.py:196", "aiter group32 -> Triton gemm_afp8wfp8", "MXFP8", 32768, 1280, 1, 5, "tri", "3", "M=5*bs"),
    ("draft wo_a (G=8, bf16)", "draft", "deepseek_v4_dspark.py:366-373 -> deepseek_v4.py:596-599 -> amd/deepseek_v4_gfx95_dense.py:229-252 -> kernels/ops/gemm/gfx95_batched_gemm_bf16_fp8_grid.py:20-36,296-302", "sglang Triton batched_gemm_bf16_fp8_grid (hard-coded tile table)", "bf16", 1024, 4096, 8, 5, "sgltri", "3", "M=5*bs per group"),
    ("draft wo_b", "draft", "deepseek_v4_dspark.py:378", "aiter group32 -> Triton gemm_afp8wfp8", "MXFP8", 5120, 8192, 1, 5, "tri", "3", "M=5*bs"),
    ("draft shared_expert gate_up", "draft", "DSpark stage = DeepseekV4 decoder layer (deepseek_v4_dspark.py:573-596) -> deepseek_v2.py:907 [inferred same N,K]", "aiter group32 -> Triton gemm_afp8wfp8", "MXFP8 [inferred]", 4608, 5120, 1, 5, "tri", "3", "M=5*bs [inferred]"),
    ("draft shared_expert down", "draft", "as above [inferred]", "aiter group32 -> Triton gemm_afp8wfp8", "MXFP8 [inferred]", 5120, 2304, 1, 5, "tri", "3", "M=5*bs [inferred]"),
    ("draft router gate (128 experts)", "draft", "deepseek_v2.py:575-612 (split-K GEMV needs 384 experts: rocm_router_gate.py:17,34) -> tgemm.mm", "aiter tgemm.mm bf16 table", "bf16 [router_fp32 ND]", 128, 5120, 1, 20, "bf16", "3", "M=4*5*bs (gathered)"),
    ("draft lm_head (base logits)", "draft", "deepseek_v4_dspark.py:1011 -> dspark.py:129-150 torch.matmul", "torch.matmul -> hipBLASLt", "bf16", 129280, 5120, 1, 5, "hip", "once", "M=5*bs"),
    ("draft markov_w2 step (x5 sequential)", "draft", "deepseek_v4_dspark.py:503-521 (SGLANG_DSPARK_OPT_MARKOV_W2_BF16 default True, environ.py:639)", "torch F.linear -> hipBLASLt", "bf16", 129280, 256, 1, 1, "hip", "5 steps", "M=bs; N=vocab (TP-shard width with attn-TP1 [inferred full]); K=markov_rank 256 [from decode_op_shapes.md]"),
    ("draft confidence head", "draft", "deepseek_v4_dspark.py:534 build -> dspark.py:459 nn.Linear", "torch F.linear -> hipBLASLt", "bf16", 1, 5376, 1, 5, "hip", "once", "M=5*bs"),
    ("dspark main_proj (eager)", "eager", "deepseek_v4_dspark.py:606 (def), :843-846 (call)", "aiter group32 -> Triton gemm_afp8wfp8", "MXFP8", 5120, 15360, 1, 6, "tri_eager", "once", "M=6*B raw (eager, not graph-padded) [inferred]"),
    ("dspark commit KV (3 stacked wkv)", "eager", "deepseek_v4_dspark.py:859-874 -> kernels/ops/speculative/dspark/dspark_draft_model.py:206-283", "aiter group32 -> Triton gemm_afp8wfp8 (stacked weight)", "MXFP8", 1536, 5120, 1, 6, "tri_eager", "once", "M=6*B raw [inferred]"),
]


def main():
    root, out = sys.argv[1], sys.argv[2]
    t = Tables(root)
    rows = []
    for op, phase, site, backend, dtype, n, k, g, rpb, kind, layers, mnote in OPS:
        for binname in BUCKETS:
            bss = EAGER_B[binname] if kind == "tri_eager" else BUCKETS[binname]
            for bs in bss:
                m = rpb * bs
                if kind == "gemv" and m > 64:
                    continue
                if kind == "bf16" and m <= 64 and ("router gate (4Tp>64)" in op or "weights_proj (M>64)" in op):
                    continue
                lookup, table, tuned_m, status = "", "", "", ""
                if kind in ("tri", "tri_eager"):
                    st, b = t.triton(m, n, k)
                    cst, cpm = t.g32_csv(m, n, k)
                    table = "triton gemm_afp8wfp8_a32_w32x32/*.json (effective); group32 csv (marker only)"
                    if st == "untuned_default_any":
                        status, tuned_m = "untuned", ""
                        lookup = "no N,K json -> DEFAULT.json 'any'; csv " + cst
                    elif st == "exact":
                        status, tuned_m = "tuned_exact", b
                        lookup = f"M_LEQ_{b}; csv {cst}->{cpm}"
                    else:
                        status, tuned_m = "nearest_tuned_M", b
                        lookup = f"M_LEQ_{b} (tuned at M={b}); csv {cst}->{cpm}"
                elif kind == "bmm":
                    st, pm, lib = t.bmm_csv(g, m, n, k, "32x32")
                    table = "*batched_gemm_a8w8_blockscale_mxscale_bpreshuffle_tuned*.csv"
                    if st == "exact":
                        status, tuned_m, lookup = "tuned_exact", pm, f"exact ({lib})"
                    elif st == "miss":
                        status, lookup = "untuned", "miss -> flydsl heuristic"
                    else:
                        status, tuned_m, lookup = "nearest_tuned_M", pm, f"{st}->{pm} ({lib})"
                elif kind == "bf16":
                    st, pm, lib = t.bf16_csv(m, n, k)
                    table = "bf16_tuned_gemm.csv + model_configs/*bf16_tuned_gemm*.csv"
                    if st == "exact":
                        status, tuned_m, lookup = "tuned_exact", pm, f"exact ({lib})"
                    elif st == "miss":
                        status, lookup = "untuned", "miss -> aiter default (tuned_gemm.py:247-317)"
                    else:
                        status, tuned_m, lookup = "nearest_tuned_M", pm, f"{st}->{pm} ({lib})"
                elif kind == "gemv":
                    status, table, lookup = "no_table", "none (hard-coded BLOCK_M16/N16/K512 split-K)", "router_gemv_hip.py:14-19"
                elif kind == "sgltri":
                    status, table, lookup = "no_table", "none (sglang _TILE_BY_MAX_M)", "gfx95_batched_gemm_bf16_fp8_grid.py:27-36"
                else:
                    status, table, lookup = "no_table", "none (hipBLASLt heuristic; offline hipBLASLt tuning only)", "torch"
                rows.append(dict(op=op, phase=phase, bin=binname, bs_bucket=bs, M=m, N=n, K=k, G=g,
                                 dtype=dtype, backend=backend, layers=layers, M_rule=mnote,
                                 table=table, lookup=lookup, tuned_M=tuned_m, status=status, call_site=site))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
