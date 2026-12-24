"""PROTECTED case builder + reference: dense MXFP8 GEMMs of the DSv4.1-Flash D-engine decode step (verify rows).

Production call (SGLang 5d521f0d2a, aiter 581579ab, gfx950 aiter route, rows < 2048):
  fp8_hip.apply_dense -> mxfp8_aiter_gfx95.aiter_mxfp8_blockscaled_linear -> aiter.gemm_a8w8_blockscale(xq, w, xs, ws,
  dtype=bf16) -> group32 table (libtype triton) -> gemm_a8w8_blockscale_group32 -> gemm_afp8wfp8 (Triton
  _gemm_afp8wfp8_kernel, tile from GEMM-AFP8WFP8_A32_W32X32 JSON).
Operands: xq fp8 e4m3 [M, K], xs ue8m0 bytes [M, K/32]; w fp8 e4m3 [N, K] (plain, not preshuffled), ws ue8m0 bytes
[N/32, K/32] (32x32 blocks); out bf16 [M, N]. M = 6 x graph bucket (verify rows, DSPARK block 5 + 1).
Inputs are synthetic (seeded): random e4m3 codes and random exponents; shapes/dtypes/layout = live capture
(measure/results/node_v3200_final t2x*/aiter_shapes_summary). Weights + weight scales are rotated (cold);
activations are shared across copies (warm, as in the model).
Reference: fp32 dequantized matmul (independent of aiter).
"""
import torch

import wsk  # noqa: E402  (scripts dir is on sys.path: forge_driver.py / tests)

SHAPES = {  # name: (N, K, calls/step, ws_baseline row)
    "wqkv_a": (1792, 5120, 40),
    "wq_b": (32768, 1280, 40),
    "wo_b": (5120, 8192, 40),
    "gate_up": (4608, 5120, 40),
    "down": (5120, 2304, 40),
}
BUCKETS_S = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20]
BUCKETS_M = [22, 24, 26, 28, 30, 32, 40]
GATE_CEILING_DB = 45.0  # template sec. 6 (GEMM bf16 out)
GATE_DB = GATE_CEILING_DB  # pre-seal default; sealed gate.json = min(ceiling, incumbent worst SNR - 3 dB)

CASES = []
for name, (N, K, calls) in SHAPES.items():
    for b in BUCKETS_S + BUCKETS_M:
        CASES.append({
            "case_id": f"{name}_M{6 * b}", "op": name, "M": 6 * b, "N": N, "K": K, "B": b,
            "bin": "S" if b <= 20 else "M", "weight": calls,
            "sets": ["full", "forge"],
        })


def cold_bytes(c):
    return c["N"] * c["K"] + c["N"] * c["K"] // 1024


def _rand_fp8(shape, g):
    x = torch.randn(shape, generator=g, device=wsk.DEV, dtype=torch.float32) * 1.5
    return x.clamp(-440, 440).to(torch.float8_e4m3fn)


def build(c, n):
    M, N, K = c["M"], c["N"], c["K"]
    g = wsk.gen(wsk.case_seed(c["case_id"], -1))
    xq = _rand_fp8((M, K), g)
    xs = torch.randint(121, 128, (M, K // 32), generator=g, device=wsk.DEV, dtype=torch.uint8)
    copies = []
    for i in range(n):
        gi = wsk.gen(wsk.case_seed(c["case_id"], i))
        w = _rand_fp8((N, K), gi)
        ws = torch.randint(117, 124, ((N + 31) // 32, K // 32), generator=gi, device=wsk.DEV, dtype=torch.uint8)
        copies.append({"xq": xq, "xs": xs, "w": w, "ws": ws})
    return copies


def _deq(q, s, rows, cols):
    sc = torch.exp2(s.float() - 127.0)
    sc = sc.repeat_interleave(rows, 0)[: q.shape[0]].repeat_interleave(cols, 1)[:, : q.shape[1]]
    return q.float() * sc


def reference(c, inp):
    x = _deq(inp["xq"], inp["xs"], 1, 32)
    w = _deq(inp["w"], inp["ws"], 32, 32)
    return [x @ w.t()]


def score(c, inp, out, ref):
    if len(out) != 1 or out[0].dtype != torch.bfloat16 or tuple(out[0].shape) != (c["M"], c["N"]):
        return float("-inf")
    return wsk.snr_db(ref[0], out[0].float())
