# Round-2 Forge heads: file blob IDs

The round-2 patch series is not shipped: 53 patches with 16,016 lines, of which 14,515 belong to the five campaigns
below and 1,501 to the abandoned first indexer start. This table identifies the exact editable sources of the five
round-2 heads in overlay5. Check a rebuilt or separately obtained copy with `git hash-object <file>`.

Derived on 2026-12-30 from the run packup at Infera 626535bab. Each series was applied in order with
`git apply --index` onto `stage/engine_<engine>` of the dsv41-decode-worksets-kfcap Handoff's kit. Those 25 stage
files are byte-identical to the round-2 kit at 626535bab. Every base blob equals the first pre-image in its series and
every rebuilt file equals the last post-image. All 25 rebuilt files equal the overlay5 `root_r2/src` copies in that
packup. The remaining eight editable files are unchanged from the stage engine: the five `EDITABLE_SOURCES.json`,
indexer `pa_mqa_logits_fp4.py`, mHC `rmsnorm_fake_quant_amd_gfx95.py` and sparse MLA `sparse_decode_reduce_hip.py`.

| engine (head) | file | base blob | head blob | patches | lines +/- |
|---|---|---|---|---:|---|
| dsv41_indexer_decode (607d64c) | `aiter/ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4_rowgroup.py` | `4e953ccf94a8ea4c878981fcb100b96afb33057c` | `9b7411bac9f9f430896583286bd1d9189c036a8f` | 4 | +487/-62 |
| dsv41_indexer_decode (607d64c) | `indexer_decode.py` | `aad48cfcd316393d2b279a86ff7b0aaea203b619` | `c4e7a37015b07c3f9314886aa842d3bb183821f5` | 1 | +66/-3 |
| dsv41_indexer_decode (607d64c) | `sglang/kernels/ops/attention/dsv4/candidate_blocks_hip.py` | `8f16f38466c91f91920bef9784ac05ae85b1042b` | `eddd756604a6e865632f93155589210cb5ef9c05` | 1 | +327/-32 |
| dsv41_indexer_decode (607d64c) | `sglang/kernels/ops/attention/dsv4/fp4_indexer_hip.py` | `bbf046489576ef9b6c6950e6775034dbfd8a5469` | `e06dbc113ceb799afb56c0174e824e4941f3288a` | 2 | +202/-8 |
| dsv41_mhc_boundary_decode (9c51a1a) | `mhc_decode.py` | `3413b93e6d3e0642aecf32ec03527645ab0395e4` | `50884648ac9d4b633a1288e4f9ca3f6a9b6c50ba` | 12 | +414/-10 |
| dsv41_mhc_boundary_decode (9c51a1a) | `sglang/kernels/ops/layernorm/mhc_boundary_hip.py` | `bdef622eee3c3678b061fa315492d3c2ab0f2c17` | `6513f67f8943474c864e2834c3eeb2b1f76193c0` | 9 | +1889/-128 |
| dsv41_moe_experts_decode (97b6aa9) | `aiter/fused_moe.py` | `d486b33678e501da6b94ffc55fd7f9635756e3cc` | `4429858da46b1802955e434a0428f1779aa4e3ac` | 8 | +452/-19 |
| dsv41_moe_experts_decode (97b6aa9) | `aiter/ops/flydsl/kernels/mixed_moe_gemm_2stage.py` | `97567674fb7132e4e9832c06190dd3045f0273a1` | `51a239ae3bfb7a433e67c254442a37a84f55e693` | 2 | +31/-0 |
| dsv41_moe_experts_decode (97b6aa9) | `aiter/ops/flydsl/kernels/mixed_moe_gemm_2stage_common.py` | `7fb340c05c4c191bdfb356dd414cf1df7eff42f2` | `9e96e57bfb27f4ffa84fb7fd1f01da595756d5fb` | 8 | +1003/-35 |
| dsv41_moe_experts_decode (97b6aa9) | `aiter/ops/flydsl/kernels/mxfp4_gemm2.py` | `70008b8226385247e4542cfc38db59cb5aa6baf7` | `88746cb5b98b8aa7dffb87fc600163fb57785782` | 1 | +161/-0 |
| dsv41_moe_experts_decode (97b6aa9) | `moe_decode.py` | `5d638cb53bb9ee8a6e139304922ec21c8a2cf5ee` | `a515048d57adcdcb56e149128d89742239a620b2` | 1 | +5/-4 |
| dsv41_mxfp8_gemm_decode (950c607) | `aiter/ops/triton/_triton_kernels/gemm/basic/gemm_afp8wfp8.py` | `498457f69ab49f34a166c03a6fec1c29fa8fb166` | `5a935a155303ee7c3aebfe06ee727b827ffaf3d2` | 6 | +443/-7 |
| dsv41_mxfp8_gemm_decode (950c607) | `aiter/ops/triton/gemm/basic/gemm_afp8wfp8.py` | `10c1b8bbb356a01bbf8f36fcd2b3341da4327c6b` | `3411c505b2beea33c252f58c2cd2877539918172` | 6 | +101/-0 |
| dsv41_mxfp8_gemm_decode (950c607) | `gemm_decode.py` | `3b9a00fbbc27a0ffa879c0433cdfe92a89be9c1b` | `02320e6d22c6529f11e1541e22f9ea31408e3d3c` | 15 | +159/-2 |
| dsv41_sparse_mla_decode (7c59eef) | `aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla.py` | `0372c172ea49b2f2c4572a5975b1ffbe878a55a5` | `1c41b9fd11bb7efc38400b4ec6da9fa8864881aa` | 5 | +1079/-361 |
| dsv41_sparse_mla_decode (7c59eef) | `aiter/ops/triton/attention/pa_decode_sparse.py` | `1208c79bc4e499144537056ed96dfdb6fda89498` | `89bed6638b2efb73cae0cdbf716571fda50997b8` | 4 | +223/-7 |
| dsv41_sparse_mla_decode (7c59eef) | `sparse_mla_decode.py` | `29de2349245b512a3190c14f9ea20a2a917289ad` | `fadf820e769d2c8e29b6d07e09d7d37a49312de2` | 5 | +61/-3 |

Squashed base-to-head size, from `git diff` with 3 and 0 context lines:

| engine | files | lines +/- | diff lines | diff lines, -U0 |
|---|---:|---|---:|---:|
| dsv41_indexer_decode | 4 | +1,082/-105 | 1,828 | 1,317 |
| dsv41_mhc_boundary_decode | 2 | +2,303/-138 | 2,736 | 2,523 |
| dsv41_moe_experts_decode | 5 | +1,652/-58 | 2,138 | 1,799 |
| dsv41_mxfp8_gemm_decode | 3 | +703/-9 | 827 | 744 |
| dsv41_sparse_mla_decode | 3 | +1,363/-371 | 2,033 | 1,810 |
| total | 17 | +7,103/-681 | 9,562 | 8,193 |
