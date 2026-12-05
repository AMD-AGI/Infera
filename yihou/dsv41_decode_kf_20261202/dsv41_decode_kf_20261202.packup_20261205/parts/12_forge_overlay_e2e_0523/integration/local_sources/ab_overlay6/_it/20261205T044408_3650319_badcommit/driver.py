import json, os, sys
mode = sys.argv[1]
import sitecustomize as S
if mode == "reorder":
    S._ORDER = ("smla", "mhc", "indexer", "gemm", "moe", "topk")
import aiter                      # before sglang: the topk site must be patched at activation
import sglang                     # activation
import sglang.srt.layers.attention.hip_flash_mla as hm
import sglang.kernels.ops.gemm.mxfp8_aiter_gfx95 as g
import sglang.srt.layers.attention.deepseek_v4_backend_hip_radix as rx
import sglang.srt.layers.attention.dsv4.low_ratio_backend_hip as lr
import sglang.srt.models.deepseek_common.amd.deepseek_v4_fused_mhc as fm
import sglang.srt.models.deepseek_common.amd.deepseek_v4_gfx95_dense as dn
hb = sys.modules["sglang.kernels.ops.layernorm.mhc_boundary_hip"]
import aiter.fused_moe
fmo = sys.modules["aiter.fused_moe"]
out = {
  "ops": S._OPS, "order": S._INFO["order"], "iso": S._INFO["isolation"], "hits": dict(S._HITS),
  "gemm": hasattr(g, "_kfov_orig_gemm"), "smla": hasattr(hm, "_kfov_smla_orig"),
  "mhc": hasattr(hb, "_kfov_orig") and fm.hc_boundary_fused_deferred is hb.hc_boundary_fused_deferred
         and dn.rmsnorm_with_sinkhorn is hb.rmsnorm_with_sinkhorn,
  "mhc_side": hb.SIDE,
  "moe": getattr(fmo, "_kfov_moe_patched", False), "moe_img_default": fmo.SIDE,
  "moe_ck": (sys.modules["_ov_moe"]._STATE["ck"]["aiter.fused_moe"].SIDE if "_ov_moe" in sys.modules
             and "ck" in sys.modules["_ov_moe"]._STATE else None),
  "idx": hasattr(lr, "_kfov_idx_orig") and rx.low_ratio_index_topk_hip_decode is lr.low_ratio_index_topk_hip_decode,
  "topk": getattr(aiter.topk_gating, "_kfov_main", False),
  "fp4_side": sys.modules["sglang.kernels.ops.attention.dsv4.fp4_indexer_hip"].SIDE,
  "pds_side": getattr(sys.modules.get("aiter.ops.triton.attention.pa_decode_sparse"), "SIDE", None),
  "gemm_side": sys.modules["aiter.ops.triton.gemm.basic.gemm_afp8wfp8"].SIDE
               if "aiter.ops.triton.gemm.basic.gemm_afp8wfp8" in sys.modules else None,
  "finders": sum(type(f).__name__ == "_CheckoutModules" for f in sys.meta_path),
  "overlay_finder": any(type(f).__module__ == "sitecustomize" for f in sys.meta_path),
}
print("RESULT " + json.dumps(out, default=str))
