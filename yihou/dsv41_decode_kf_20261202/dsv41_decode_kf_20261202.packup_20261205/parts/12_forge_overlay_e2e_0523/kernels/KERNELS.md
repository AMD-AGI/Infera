# Kernels that ran in the Forge overlay arms alk11 / alk12 (v3-158, 2026-12-05)

Three forms are kept, from most to least direct:
1. `src_as_overlaid/<run>/` - the exact Python/Triton/Gluon/FlyDSL/HIP-JIT sources mounted into D (`/kfov6/root/src/<run>/`),
   copied from NFS `/shared_nfs/yihou/aklr_node_20261204/overlay6_0523_idx/ab_overlay6/root/src/` (identical tree in
   overlay6_0523_notopk for the 3 ops alk11 used; md5 table `../integration/OVERLAY_FILES.md`). Each run dir has `COMMIT`
   (HEAD + how it was rebuilt) and `EDITABLE_SOURCES.json` (module list the overlay installs under the image names).
2. `r3_final_pack/` - Forge round-3 final pack (`/shared_nfs/yihou/dsv41_decode_kf/forge_status_r3/final_r3_20261204/`,
   minus `forge_results.tgz` 27.9 MB, see `../LARGE_FILES.md`): `patches/<run>/*.patch` (git format-patch base..HEAD,
   primary) + `bundles/<run>.bundle` (secondary) + README with the base commit/tree per run.
3. `topk/aiter_main_826369e9a_topk/` - the aiter main 826369e9a source subset (csrc/kernels/topk_gating_kernels.cu,
   csrc/pybind/moe_topk_pybind.cu, csrc/include/*, 3rdparty/ck_helper) that `build_topk_0523.sh` compiles into
   `module_moe_topk_kfmain.so` inside the arm image. Manifest of the expected files:
   `../integration/nfs_overlays/overlay6_0523_idx/ab_overlay6/topk_main_manifest.sha256`.
Full sha256 of every file: `SHA256SUMS`. Build artefacts (.so, wheels, JIT caches) are not kept (references in LARGE_FILES.md).

## Per kernel
| op | Forge run | HEAD (full where known) | sealed r3 speedup S / M (vs production, part 10 / mission 20:03Z) | used in | origin / how rebuilt | main source files (sha256 first 16) |
|---|---|---|---|---|---|---|
| mHC boundary | dsv41_mhc_boundary_decode | 3391e7d (3391e7dbca) | 2.043 / 2.031 | alk11, alk12 | Forge round 3 on crusoe v3-194 (12-04); rebuilt from kit_stage engine + 22 patches by `ab_overlay6/tools/rebuild_src.py`, blob chain OK | mhc_decode.py 144c5828ba77dd54; sglang/kernels/ops/layernorm/mhc_boundary_hip.py a70bbcab9772b58e; rmsnorm_fake_quant_amd_gfx95.py 1e48338802740908 (unpatched) |
| sparse MLA decode | dsv41_sparse_mla_decode | 5385992 (538599273f) | 1.522 / 1.652 | alk11, alk12 | same, 8 patches | sparse_mla_decode.py f6577d097bc98676; aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla.py b895aa4425d066d4; aiter/ops/triton/attention/pa_decode_sparse.py 2b4bbcc0027b5b40; sglang/kernels/ops/attention/sparse_decode_reduce_hip.py eabada0e6c45b6af (unpatched) |
| MXFP8 dense GEMM | dsv41_mxfp8_gemm_decode | 02f7f9d | 1.169 / 1.182 | alk11, alk12 | same, 7 patches | gemm_decode.py 720fd0b2aaa3fcc2; aiter/ops/triton/gemm/basic/gemm_afp8wfp8.py 9d77b48973b9748e; aiter/ops/triton/_triton_kernels/gemm/basic/gemm_afp8wfp8.py 0c06783992a5cec9 |
| DSA indexer | dsv41_indexer_decode | 7a52496 (7a52496dc6), **0.5.23 port** | 1.341 / 1.407 (on the 1.0 image) | alk12 only | Forge r3 HEAD + 8 patches, then ported to the 0.5.23 image by `../integration/local_sources/port0523/idx_port/port_idx_checkout.py` (private 1.0 top-k stack, private aiter 581579ab mqa common) | indexer_decode.py c5f8fec67a9a1f02; aiter/ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4.py 93c393fdeb87f48e, _rowgroup.py 0127ff2829ec6803, _common_kf.py df74b272ba2663a2; sglang/kernels/ops/attention/dsv4/candidate_blocks_hip.py 018a3eacf92ba9d4, fp4_indexer_hip.py 7bb219a5ff0b2b7d; + vendored 1.0 headers `../integration/nfs_overlays/overlay6_0523_idx/ab_overlay6/kf10_vendor/` |
| MoE router top-k | (not a Forge run) aiter main | 826369e9a | 317 -> 203 us/step in the 1.0-image tool3 arm C (`_ov_topk.py` header; previous kit) | alk12 only | upstream ROCm/aiter main 826369e9a, built as module_moe_topk_kfmain against the image's aiter 285579b6 JIT | csrc/kernels/topk_gating_kernels.cu 11205c1106fd9ef9; csrc/pybind/moe_topk_pybind.cu 0ecbd01c86d6522a; csrc/include/topk_gating_kernels.cuh (SHA256SUMS) |
| routed MoE experts | dsv41_moe_experts_decode | 43cfc93 (43cfc9367e) | 1.152 / 1.147 | **not used** (not portable to aiter 285579b6) | kept because it is in the overlay tree | moe_decode.py 5d894875473cedb3 etc. |

Verification done for this packup (`EDITABLE_SOURCES_CHECK.md`): `git hash-object` of every shipped file equals the
expected blob in `root/rebuild_report.json` for mhc, smla, gemm, moe (13/13). For the indexer, 3 of 4 patched files differ
from the Forge-HEAD blob (rowgroup, indexer_decode.py, candidate_blocks_hip.py) - consistent with the COMMIT file's statement
that the checkout was ported to 0.5.23 after the rebuild; the port diff itself was not regenerated here (it can be: apply
`r3_final_pack/patches/dsv41_indexer_decode/*.patch` onto the base tree, then run `port_idx_checkout.py`, then diff).
EDITABLE_SOURCES.json sha256 values equal the shipped file only for files no patch touched (3 cases); for patched files the
json holds another hash (consistent with the pre-patch base; not verified further).

Sealed-speedup numbers are the round-3 per-op re-measure on the 1.0 nightly image (packup_20261204b part 10 + mission
2026-12-04T20:03Z); there is no per-op measurement of these HEADs on the 0.5.23 image.
