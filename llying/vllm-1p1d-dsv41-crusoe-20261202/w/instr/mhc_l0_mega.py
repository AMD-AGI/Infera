"""DSV4.1 layer-0 attention mHC seam on AITER Mega-MHC instead of the TileLang path (12-05, crusoe;
analysis/mhc-speedup.zh-CN.md #1).

What. `DeepseekV4DecoderLayer.forward` (vllm/models/deepseek_v41/amd/model.py) treats the model entry (residual None,
x = 2-D embedding) specially: it expands x to the 4 hc copies, then projects the *2-D embedding* with the folded
`hc_attn_fn_broadcast` through `mhc_pre_delayed_tilelang` (the fused AITER seam does not take `x`), and runs the
attention RMSNorm (+ MXFP8 quant) as separate kernels. In the k95 traces that seam is the slowest mHC call of the step:
  P (32k tokens):  expand copy 2.36 ms + hc_prenorm_gemm_block_m_tilelang 2.0 ms + mhc_pre_big_fuse_tilelang 1.1 ms
                   + rms_norm 0.33 ms + mxfp8 quant 0.19 ms, all on the main queue
  D (963 rows):    expand 0.10 ms + hc_prenorm_gemm_tilelang 0.09 ms + mhc_pre_big_fuse_tilelang 1.22 ms
                   + add_rmsnorm_quant 7.5 us   (big_fuse is one 96-thread block per token, serial Sinkhorn)
while every other seam is one Mega-MHC launch (no-post Mega-MHC: P 0.44 ms, D 25 us).
The layer's own 3-D branch (`residual is None and x.dim() == 3`, the one DSpark already uses for its embeddings) runs
exactly the Mega-MHC no-post seam with the carried pre-mix None (= identity: stream 0), the unfolded `hc_attn_fn`
packed at load (`hc_attn_fn_packed`), the attention RMSNorm folded in and, where the first GEMM reads MXFP8
(`attn_seam_mxfp8`), the MXFP8 copy of the layer input. So this module only hands layer 0 the expanded 3-D stream:
x -> x.unsqueeze(1).expand(-1, hc_mult, -1).contiguous() (the same copy the 2-D branch makes) when
  residual is None, pre_mix is None, x.dim() == 2, layer.use_mega_mhc, layer.fuse_seam_norm,
  layer.hc_attn_fn_packed is not None and layer.mono is None (mono decode keeps its own entry seam).
Everything else (post seams, Engram seams, replay layers, the draft) is untouched.

Numerics. Same math (the reference projects the 4 equal copies; the folded fn only pre-sums them): the 24 mixes come
from bf16 hi/lo fn operands with fp32 MFMA accumulation over 4 x 5120 instead of fp32 TileLang over 5120 (rel. diff
~1e-6, the same kernel/precision as the other 79 seams), the sum of squares is over 4 copies / 4H (same mean); the
collapse is stream 0 = x exactly; RMSNorm and the ue8m0 MXFP8 quant happen inside Mega-MHC like on every other
seam. Not bit-exact vs the TileLang path (gates differ at fp32 rounding, layer input at most 1 bf16 ulp) -> first arm
GATE=1 (gsm8k). scripts/mhc_test.sh checks it against an fp64 reference and the stock path.

Graph capture: one more Mega-MHC no-post launch at the same token count as the Engram seams of the same step, on the
same stream, so the per-stream scratch is already warmed up; no allocation besides the outputs.

VPD_MHC_L0_EXPAND=cat makes the copy torch.cat([x] * hc_mult, -1) (contiguous sources -> vectorized copy) instead of
the generic strided expand copy (P: 2.36 ms for 1.3 GB); bit-identical. Default "expand" (= stock copy kernel) so the
first A/B changes one thing; switch only after scripts/mhc_test.sh section B shows cat faster.

Loaded through mhc_l0_mega.pth; does nothing unless VPD_MHC_L0=1.
"""

import os
import sys

_ON = os.environ.get("VPD_MHC_L0") == "1"
_EXPAND = os.environ.get("VPD_MHC_L0_EXPAND", "expand")
_TARGET = "vllm.models.deepseek_v41.amd.model"
_st = {"mega": 0, "skip": 0, "logged": 0}


def _log(msg):
    sys.stderr.write(f"[mhc_l0_mega] {msg}\n")


def eligible(layer, x, pre_mix, residual):
    """True when layer 0's entry seam can go through the layer's own 3-D (Mega-MHC no-post) branch."""
    return (
        residual is None
        and pre_mix is None
        and x.dim() == 2
        and bool(getattr(layer, "use_mega_mhc", False))
        and bool(getattr(layer, "fuse_seam_norm", False))
        and getattr(layer, "hc_attn_fn_packed", None) is not None
        and getattr(layer, "mono", None) is None
    )


def expand(x, hc_mult, mode=None):
    """The 4-copy hc stream of the embedding, contiguous (T, hc_mult, H)."""
    mode = _EXPAND if mode is None else mode
    if mode == "cat":
        import torch

        return torch.cat([x] * hc_mult, dim=-1).view(x.shape[0], hc_mult, x.shape[1])
    return x.unsqueeze(1).expand(-1, hc_mult, -1).contiguous()


def _patch(m):
    import functools

    import torch

    cls = m.DeepseekV4DecoderLayer
    orig = cls.forward
    if getattr(orig, "_vpd_mhc_l0", False):
        return

    # forward(self, x, positions, input_ids, pre_mix=None, post_mix=None, res_mix=None, residual=None,
    #         engram_hashes=None, engram_mask=None); _run_layers passes everything positionally.
    @functools.wraps(orig)
    def forward(self, x, *args, **kwargs):
        if x.dim() == 2:
            pre_mix = args[2] if len(args) > 2 else kwargs.get("pre_mix")
            residual = args[5] if len(args) > 5 else kwargs.get("residual")
            if eligible(self, x, pre_mix, residual):
                x = expand(x, self.hc_mult)
                if not torch.compiler.is_compiling():
                    _st["mega"] += 1
                    if _st["logged"] < 1:
                        _st["logged"] += 1
                        _log(
                            f"pid {os.getpid()}: layer-0 entry seam -> Mega-MHC no-post on the expanded stream "
                            f"{tuple(x.shape)} (expand={_EXPAND}, mxfp8={getattr(self, 'attn_seam_mxfp8', None)})"
                        )
            elif not torch.compiler.is_compiling():
                _st["skip"] += 1
                if _st["logged"] < 1 and residual is None and pre_mix is None:
                    _st["logged"] += 1
                    _log(
                        f"pid {os.getpid()}: layer-0 entry seam left on the stock path (use_mega_mhc="
                        f"{getattr(self, 'use_mega_mhc', None)}, mono={getattr(self, 'mono', None) is not None})"
                    )
        return orig(self, x, *args, **kwargs)

    forward._vpd_mhc_l0 = True
    forward._vpd_orig = orig
    forward._vpd_stats = _st
    cls.forward = forward
    _log(f"patched {_TARGET}.DeepseekV4DecoderLayer.forward (expand={_EXPAND}, pid {os.getpid()})")


if _ON:
    if _EXPAND not in ("expand", "cat"):
        raise ValueError(f"VPD_MHC_L0_EXPAND={_EXPAND!r}: expected expand|cat")
    if _TARGET in sys.modules:
        _patch(sys.modules[_TARGET])
    else:
        import importlib.abc

        class _Finder(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                if fullname != _TARGET:
                    return None
                for finder in sys.meta_path:
                    if finder is self or not hasattr(finder, "find_spec"):
                        continue
                    spec = finder.find_spec(fullname, path, target)
                    if spec is not None:
                        break
                else:
                    return None
                loader = spec.loader
                orig_exec_module = loader.exec_module

                def exec_module(module):
                    orig_exec_module(module)
                    try:
                        _patch(module)
                    except Exception as e:  # noqa: BLE001
                        _log(f"patch of {fullname} failed: {e!r}")

                loader.exec_module = exec_module
                return spec

        sys.meta_path.insert(0, _Finder())
