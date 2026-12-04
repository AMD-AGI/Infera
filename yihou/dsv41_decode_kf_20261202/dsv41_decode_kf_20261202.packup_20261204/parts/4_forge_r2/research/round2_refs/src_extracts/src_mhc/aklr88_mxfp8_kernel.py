"""DeepSeek-V4 mHC sublayer boundary and the RMSNorm after it with its MXFP8 codes and E8M0 scales, in
one Triton launch (gfx950).

The deferred hc_post of x onto the four streams (stored bf16), the collapse under the previous pre
mix (rounded to bf16), this boundary's mix logits as three exact bf16 MFMA products of the fp32 hc_fn,
the reduce + Sinkhorn of the mixes, the RMSNorm of the collapsed row and the MXFP8 quantization of
that bf16 norm per 32 values, joined by a per-row-tile barrier (see boundary.py).
"""

from .boundary import launch


def run(
    *,
    x,
    residual,
    post_in,
    comb_in,
    pre_prev,
    hc_fn,
    hc_scale,
    hc_base,
    norm_weight,
    rms_eps,
    norm_eps,
    hc_eps,
    sinkhorn_iters,
    residual_out,
    norm,
    quantized,
    scales,
    pre,
    post,
    comb,
) -> None:
    launch(
        x=x,
        residual=residual,
        post_in=post_in,
        comb_in=comb_in,
        pre_prev=pre_prev,
        hc_fn=hc_fn,
        hc_scale=hc_scale,
        hc_base=hc_base,
        norm_weight=norm_weight,
        rms_eps=rms_eps,
        norm_eps=norm_eps,
        hc_eps=hc_eps,
        sinkhorn_iters=sinkhorn_iters,
        residual_out=residual_out,
        norm=norm,
        quantized=quantized,
        scales=scales,
        pre=pre,
        post=post,
        comb=comb,
    )
