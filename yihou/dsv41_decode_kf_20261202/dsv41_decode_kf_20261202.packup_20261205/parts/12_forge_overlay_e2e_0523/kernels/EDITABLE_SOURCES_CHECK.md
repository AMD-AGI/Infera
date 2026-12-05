# EDITABLE_SOURCES.json sha256 vs the file shipped in the overlay (computed 2026-12-05 for packup part 12)

| run | rel | json sha256 (16) | file sha256 (16) | equal | note |
|---|---|---|---|---|---|
| dsv41_indexer_decode | aiter/ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4_common_kf.py | df74b272ba2663a2 | df74b272ba2663a2 | True | 0.5.23 port: aiter 581579ab common, private name |
| dsv41_indexer_decode | aiter/ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4.py | b21251833a4320ab | 93c393fdeb87f48e | False |  |
| dsv41_indexer_decode | aiter/ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4_rowgroup.py | 987b2a2db14ca429 | 0127ff2829ec6803 | False |  |
| dsv41_indexer_decode | sglang/kernels/ops/attention/dsv4/fp4_indexer_hip.py | a7ee98f8a05e9beb | 7bb219a5ff0b2b7d | False |  |
| dsv41_indexer_decode | sglang/kernels/ops/attention/dsv4/candidate_blocks_hip.py | d0e625363e7f0052 | 018a3eacf92ba9d4 | False |  |
| dsv41_mhc_boundary_decode | sglang/kernels/ops/layernorm/mhc_boundary_hip.py | 54ddf23747a117d1 | a70bbcab9772b58e | False |  |
| dsv41_mhc_boundary_decode | sglang/kernels/ops/layernorm/rmsnorm_fake_quant_amd_gfx95.py | 1e48338802740908 | 1e48338802740908 | True |  |
| dsv41_moe_experts_decode | aiter/fused_moe.py | c47e9b1b92bce136 | 2352578c60aa4c0e | False |  |
| dsv41_moe_experts_decode | aiter/ops/flydsl/kernels/mixed_moe_gemm_2stage_common.py | c317226daa89dddc | 1dc56061ee6326ff | False |  |
| dsv41_moe_experts_decode | aiter/ops/flydsl/kernels/mixed_moe_gemm_2stage.py | 2e4c6d2b17811710 | 710c2c90ff254acc | False |  |
| dsv41_moe_experts_decode | aiter/ops/flydsl/kernels/mxfp4_gemm2.py | 006ae4be0ba65198 | 7e37dade7329a07c | False |  |
| dsv41_mxfp8_gemm_decode | aiter/ops/triton/gemm/basic/gemm_afp8wfp8.py | 63098ab27129c928 | 9d77b48973b9748e | False |  |
| dsv41_mxfp8_gemm_decode | aiter/ops/triton/_triton_kernels/gemm/basic/gemm_afp8wfp8.py | 4db064c68a15bb56 | 0c06783992a5cec9 | False |  |
| dsv41_sparse_mla_decode | aiter/ops/triton/attention/pa_decode_sparse.py | 596f21f1351bf257 | 2b4bbcc0027b5b40 | False |  |
| dsv41_sparse_mla_decode | aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla.py | d7c7e731d5a03738 | b895aa4425d066d4 | False |  |
| dsv41_sparse_mla_decode | sglang/kernels/ops/attention/sparse_decode_reduce_hip.py | eabada0e6c45b6af | eabada0e6c45b6af | True |  |

## git blob of each shipped file vs root/rebuild_report.json (expected blob at the Forge HEAD)

JSON sha256 above = consistent with the pre-patch base file: the three files with equal sha256 are the ones no Forge patch touches (rebuild_report lists only patched files). Not verified further.

| run | HEAD | file | patches | expected blob | shipped blob | equal |
|---|---|---|---|---|---|---|
| dsv41_mhc_boundary_decode | 3391e7d | mhc_decode.py | 11 | 351465f | 351465f0f58b | True |
| dsv41_mhc_boundary_decode | 3391e7d | sglang/kernels/ops/layernorm/mhc_boundary_hip.py | 15 | d0a7a2e | d0a7a2e998f2 | True |
| dsv41_sparse_mla_decode | 5385992 | aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla.py | 7 | 39fab09 | 39fab09be4c4 | True |
| dsv41_sparse_mla_decode | 5385992 | aiter/ops/triton/attention/pa_decode_sparse.py | 4 | f8cdd29 | f8cdd294998c | True |
| dsv41_sparse_mla_decode | 5385992 | sparse_mla_decode.py | 3 | 9f772fd | 9f772fdf949b | True |
| dsv41_mxfp8_gemm_decode | 02f7f9d | aiter/ops/triton/_triton_kernels/gemm/basic/gemm_afp8wfp8.py | 5 | 717322c | 717322cdb410 | True |
| dsv41_mxfp8_gemm_decode | 02f7f9d | aiter/ops/triton/gemm/basic/gemm_afp8wfp8.py | 5 | d05b51b | d05b51bf9db1 | True |
| dsv41_mxfp8_gemm_decode | 02f7f9d | gemm_decode.py | 7 | 3862d8f | 3862d8f36ada | True |
| dsv41_moe_experts_decode | 43cfc93 | aiter/fused_moe.py | 2 | 6b693c5 | 6b693c50387c | True |
| dsv41_moe_experts_decode | 43cfc93 | aiter/ops/flydsl/kernels/mixed_moe_gemm_2stage.py | 1 | 51a239a | 51a239ae3bfb | True |
| dsv41_moe_experts_decode | 43cfc93 | aiter/ops/flydsl/kernels/mixed_moe_gemm_2stage_common.py | 1 | 9e96e57 | 9e96e57bfb27 | True |
| dsv41_moe_experts_decode | 43cfc93 | aiter/ops/flydsl/kernels/mxfp4_gemm2.py | 1 | 88746cb | 88746cb5b98b | True |
| dsv41_moe_experts_decode | 43cfc93 | moe_decode.py | 1 | a515048 | a515048d57ad | True |
| dsv41_indexer_decode | 7a52496 | aiter/ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4_rowgroup.py | 1 | 9b7411b | 14252de75dac | False |
| dsv41_indexer_decode | 7a52496 | indexer_decode.py | 3 | cb7f0bb | 3e9a44ba7ce3 | False |
| dsv41_indexer_decode | 7a52496 | sglang/kernels/ops/attention/dsv4/candidate_blocks_hip.py | 6 | 92f4291 | eedc50ca3933 | False |
| dsv41_indexer_decode | 7a52496 | sglang/kernels/ops/attention/dsv4/fp4_indexer_hip.py | 1 | e06dbc1 | e06dbc113ceb | True |
