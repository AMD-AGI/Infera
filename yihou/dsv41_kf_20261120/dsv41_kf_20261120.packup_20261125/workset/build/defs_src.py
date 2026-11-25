"""Source strings for the two mHC seam Definitions (kf workset). Generated into definitions/*.json by make_workset.py."""

# --- reference: vLLM's own torch mHC (vllm/model_executor/kernels/mhc/torch.py @9c1d45c2, imported) + RMSNorm by its
# published formula + vLLM's mxfp8_e4m3_quantize (bit-exact claim of the MXFP8 seam, aiter_ops.py:5573). Not written
# from the kernel. Output = scale-faithful concatenation of every seam output (see _pack).
REFERENCE_COMMON = r'''
from __future__ import annotations
import torch




_W = {}


def _weights(path):
    # Real layer-20 hc weights of DeepSeek-V4.1-Flash (workset data/), loaded once per process and cached: production
    # holds them resident, and random fp32 weights give logits ~1000x too large (saturated gates, ill-conditioned Sinkhorn).
    if path not in _W:
        import torch as _t
        d = _t.load(path, map_location="cuda")
        _W[path] = (d["fn"].contiguous(), d["scale"].contiguous(), d["base"].contiguous(), d["norm_weight"].contiguous())
    return _W[path]


def _pack(big, small):
    # One bf16 tensor for the SNR gate: the big outputs as they are, each small fp32 output scaled by sqrt(numel ratio)
    # so its energy matches the big ones (an error in the 16-wide comb_mix must not drown in the 20480-wide residual).
    import torch as _t
    n = big[0].numel()
    return _t.cat([b.reshape(-1) for b in big] + [(x.float() * ((n / x.numel()) ** 0.5)).to(_t.bfloat16).reshape(-1) for x in small])


def _seam(residual, weights, pre_mix, sublayer_out, post_layer_mix, comb_res_mix,
          rms_eps, hc_eps, hc_post_mult_value, sinkhorn_repeat, norm_eps):
    fn, hc_scale, hc_base, norm_weight = _weights(weights)
    from vllm.model_executor.kernels.mhc.torch import mhc_post_torch, mhc_pre_delayed_torch
    res = mhc_post_torch(sublayer_out, residual, post_layer_mix.reshape(-1, 4, 1), comb_res_mix)
    post_mix, comb_mix, layer_input, next_pre = mhc_pre_delayed_torch(
        res, fn, hc_scale, hc_base, rms_eps, hc_eps, hc_eps, hc_post_mult_value, sinkhorn_repeat, pre_mix=pre_mix)
    x = layer_input.float()
    normed = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + norm_eps) * norm_weight.float()).to(torch.bfloat16)
    return res, post_mix, comb_mix, normed, next_pre
'''

REFERENCE_BF16 = REFERENCE_COMMON + r'''

def run(residual, weights, pre_mix, sublayer_out, post_layer_mix, comb_res_mix,
        rms_eps, hc_eps, hc_post_mult_value, sinkhorn_repeat, norm_eps, **_):
    res, post_mix, comb_mix, normed, next_pre = _seam(
        residual, weights, pre_mix, sublayer_out, post_layer_mix, comb_res_mix,
        rms_eps, hc_eps, hc_post_mult_value, sinkhorn_repeat, norm_eps)
    return _pack([res, normed], [post_mix, comb_mix, next_pre])
'''

REFERENCE_MXFP8 = REFERENCE_COMMON + r'''

def run(residual, weights, pre_mix, sublayer_out, post_layer_mix, comb_res_mix,
        rms_eps, hc_eps, hc_post_mult_value, sinkhorn_repeat, norm_eps, **_):
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize
    res, post_mix, comb_mix, normed, next_pre = _seam(
        residual, weights, pre_mix, sublayer_out, post_layer_mix, comb_res_mix,
        rms_eps, hc_eps, hc_post_mult_value, sinkhorn_repeat, norm_eps)
    q, s = mxfp8_e4m3_quantize(normed)
    # MXFP8 outputs enter the gate as raw bytes reinterpreted, no dequant kernel: e4m3 values as bf16 of their float value
    # (exact) and the E8M0 exponent bytes as bf16 integers (exact): bit-exactness claims show as inf SNR on these parts.
    return _pack([res, normed, q.to(torch.bfloat16)], [post_mix, comb_mix, next_pre, s.view(torch.uint8).float()])
'''

# --- baseline: aiter/ops/mega_mhc.py of the image VERBATIM (relative imports made absolute: the harness execs the file
# without a package) + the run delegation = exactly rocm_aiter_ops._mega_mhc_seam (vllm/_aiter_ops.py:5604-5670).
RUN_DELEGATION = r'''

# ----- entry point (kf workset): vllm rocm_aiter_ops._mega_mhc_seam, @9c1d45c2 vllm/_aiter_ops.py:5604-5670 -----
_PACKED = {}
_SIDE = None

_W = {}


def _weights(path):
    # Real layer-20 hc weights of DeepSeek-V4.1-Flash (workset data/), loaded once per process and cached: production
    # holds them resident, and random fp32 weights give logits ~1000x too large (saturated gates, ill-conditioned Sinkhorn).
    if path not in _W:
        import torch as _t
        d = _t.load(path, map_location="cuda")
        _W[path] = (d["fn"].contiguous(), d["scale"].contiguous(), d["base"].contiguous(), d["norm_weight"].contiguous())
    return _W[path]


def _pack(big, small):
    # One bf16 tensor for the SNR gate: the big outputs as they are, each small fp32 output scaled by sqrt(numel ratio)
    # so its energy matches the big ones (an error in the 16-wide comb_mix must not drown in the 20480-wide residual).
    import torch as _t
    n = big[0].numel()
    return _t.cat([b.reshape(-1) for b in big] + [(x.float() * ((n / x.numel()) ** 0.5)).to(_t.bfloat16).reshape(-1) for x in small])



def _packed(fn):
    key = (fn.data_ptr(), tuple(fn.shape))
    if key not in _PACKED:  # production packs once at weight load (mega_mhc_pack_fn)
        _PACKED[key] = mega_mhc_shuffle_fn(fn)
    return _PACKED[key]


def run(residual, weights, pre_mix, sublayer_out, post_layer_mix, comb_res_mix,
        rms_eps, hc_eps, hc_post_mult_value, sinkhorn_repeat, norm_eps, **_):
    fn, hc_scale, hc_base, norm_weight = _weights(weights)
    T, hc, H = residual.shape
    residual_out = torch.empty_like(residual)
    # Mega-MHC scratch is per stream and cannot be allocated while capturing (vLLM warms it on its capture stream,
    # mega_mhc_prepare_stream). The harness captures on a fresh stream, so the call is pinned to one side stream that
    # the first eager call warms, with fork/join events — what vLLM's MHCOverlapStream does inside its graphs.
    global _SIDE
    if _SIDE is None:
        _SIDE = torch.cuda.Stream()
    main = torch.cuda.current_stream()
    _SIDE.wait_stream(main)
    with torch.cuda.stream(_SIDE):
        _, post_mix, comb_mix, layer_input, next_pre = mega_mhc(
            residual, _packed(fn), hc_scale, hc_base, rms_eps, hc_eps, hc_eps, hc_post_mult_value,
            sinkhorn_repeat, pre_mix, norm_weight=norm_weight, norm_eps=norm_eps, w_preshuffle_bf16=True,
            out_dtype=OUT_DTYPE, scale_row_major=OUT_DTYPE == "mxfp8", sublayer_out=sublayer_out,
            post_layer_mix=post_layer_mix, comb_res_mix=comb_res_mix, residual_out=residual_out)
    main.wait_stream(_SIDE)
    if OUT_DTYPE == "mxfp8":
        normed, q, s = layer_input
        return _pack([residual_out, normed, q.to(torch.bfloat16)], [post_mix, comb_mix, next_pre, s.view(torch.uint8).float()])
    return _pack([residual_out, layer_input], [post_mix, comb_mix, next_pre])
'''
