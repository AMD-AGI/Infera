"""KF overlay5 shim: dense MXFP8 GEMM (Forge dsv41_mxfp8_gemm_decode, HEAD 950c607).

Same conventions as ab_overlay4/sitecustomize.py (_patch_gemm there is the source of this file). The sitecustomize
loads the commit's Forge entry module E ($KFOV_ROOT/src/dsv41_mxfp8_gemm_decode/gemm_decode.py; importing it installs
the checkout meta-path finder for aiter.ops.triton.gemm.basic.gemm_afp8wfp8 and its _triton_kernels module), then,
when the image's sglang.kernels.ops.gemm.mxfp8_aiter_gfx95 is imported, calls

    patch(m, E, hit)

which replaces m.aiter_mxfp8_blockscaled_linear:
  plain [N, K] weight (weight_preshuffled False), no bias, 1 <= M <= 256  ->  E.entry(xq, xs, w, ws)
      with (xq, xs) = m.mxfp8_operand(input_2d, input_scale), exactly as the original builds them;
  everything else -> the image's original function.

Checked against the 950c607 series (15 patches, blob chain verified; reconstructed tree in ab_overlay5/src/): the entry
signature is still entry(xq, xs, w, ws); it has no M bound of its own; it dispatches per (N, K, M) to
  ragged  _RAGGED_ROWS   (wq_b 32768x1280, M 24..240)
  ring    _RING_ROWS     (down, gate_up, wqkv_a, wq_b M 6..18, wo_b)
  row     _ROWS          (plain Triton kernel with a commit-chosen config: wo_b, gate_up)
  json    any other (N, K, M): the checkout's gemm_afp8wfp8 with aiter's tuned GEMM-AFP8WFP8_A32_W32X32 row (the same
          config family the production gemm_a8w8_blockscale -> group32 path uses; the checkout's plain kernel differs
          only in split-K counter spacing and padding-row masking of the fused split fold).
So overlay4's assumptions still hold; no behavioural change was needed. Delta vs overlay4: code moved to this module,
plus opt-in per-path counters (KFOV_GEMM_DETAIL=1 adds gemm_<path>_N<N>_K<K>_M<M>; the "gemm" key is unchanged).
Counters run in Python, i.e. at eager warmup / graph capture, not per graph replay. Deletes nothing.
"""
import os

RUN = ("dsv41_mxfp8_gemm_decode", "gemm_decode.py")
MODULE = "sglang.kernels.ops.gemm.mxfp8_aiter_gfx95"
M_MAX = 256
DETAIL = os.environ.get("KFOV_GEMM_DETAIL", "0") == "1"

# (N, K) of the commit's workset (kit/build/ops/op_gemm.py SHAPES); measured M = 6 * B for these B.
SHAPES = {(1792, 5120): "wqkv_a", (32768, 1280): "wq_b", (5120, 8192): "wo_b", (4608, 5120): "gate_up",
          (5120, 2304): "down"}
MEASURED_B = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 40)


def classify(E, M, N, K):
    """Which branch E.entry takes for contiguous fp8 operands (mirrors entry(): ragged, then ring, then plain)."""
    if E._ragged_cfg(M, N, K) is not None:
        return "ragged"
    if E._ring_cfg(M, N, K) is not None:
        return "ring"
    if E._ROWS.get((N, K), {}).get(M) is not None:
        return "row"
    return "json"


def routed(M, bias, weight_preshuffled):
    return not weight_preshuffled and bias is None and 1 <= M <= M_MAX


def patch(m, E, hit):
    """m: the image's sglang.kernels.ops.gemm.mxfp8_aiter_gfx95; E: the loaded Forge entry; hit(key): counter."""
    orig = m.aiter_mxfp8_blockscaled_linear
    ent = E.entry

    def aiter_mxfp8_blockscaled_linear(input, weight, weight_scale_ue8m0, input_scale=None, bias=None,
                                       weight_preshuffled=False):
        input_2d = input.view(-1, input.shape[-1])
        M = input_2d.shape[0]
        if not routed(M, bias, weight_preshuffled):
            return orig(input, weight, weight_scale_ue8m0, input_scale, bias, weight_preshuffled)
        hit("gemm")
        if DETAIL:
            N, K = weight.shape
            hit(f"gemm_{classify(E, M, N, K)}_N{N}_K{K}_M{M}")
        xq, xs = m.mxfp8_operand(input_2d, input_scale)
        out = ent(xq, xs, weight, weight_scale_ue8m0)
        return out.view(*input.shape[:-1], weight.shape[0])

    m._kfov_orig_gemm = orig
    m.aiter_mxfp8_blockscaled_linear = aiter_mxfp8_blockscaled_linear
