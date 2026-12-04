# Round-2 Forge patch series (KEY ASSET)

Copied verbatim from `forge/final_r2_20261203/forge_status_consolidated/final_r2_20261203/` (local workspace); sha256 of
every patch/bundle/README checked IDENTICAL to the crusoe NFS pack
`/shared_nfs/yihou/dsv41_decode_kf/forge_status_consolidated/final_r2_20261203/` on 2026-12-04.
`FORGE_PACK_README.md` = the pack's own README (renamed here).

## What / why / how / context
- What: for each Forge engine repo, `git format-patch base..HEAD` of the round-2 campaign. Patch 0001 of every series
  is the "round-2 start" commit = the round-1 best patches of that op squashed (applied by `ctr_role.sh apply_best`
  from `BEST_FROM=/shared_nfs/yihou/dsv41_decode_kf/forge_status_campaigns/final_20261203`, workset paths excluded).
  Each later patch is one Forge KEEP (iteration). LOG.txt = `git log --oneline` newest first.
- Why: these are the only portable form of the optimized kernels (engine repos lived on node-local disk, deleted at
  clean-up 23:47Z). The tool3 overlays (overlay4 here, overlay5 in part 5) were built from these commits.
- How to apply: rebuild the engine base (kit `build/make_ws.py build` + `node/prep_engine.sh`, see REPRODUCE.md), check
  `git rev-parse HEAD^{tree}` equals the base tree below, then `git am patches/<engine>/*.patch`. To get an
  intermediate commit apply the first N patches (patch file header `From <sha>` names the commit).
  Bundles (`bundles/<engine>.bundle`, heads verified with `git bundle list-heads`) only unbundle onto the exact base SHA.
- Context: speedups per commit in `results/all_remeasures_r2.csv` (cumulative vs production incumbent).

## Base tree table (from the pack README; BASE.txt in NFS live/<op>/ agrees for the five main engines)

| engine | base commit | base tree | patches | HEAD |
|---|---|---|---|---|
| dsv41_indexer_decode | f5275471d44fffdcd277c1c51aded743380d767f | 519df3320d3732f93f8237411728a29e743dde19 | 4 | 607d64cd71a28f8e64b8a4daf938cf6cb47c310e |
| dsv41_indexer_decode.r2a_gitdata_1725 (abandoned first indexer run, see notes N3) | 9661d13704132f6ae18372446300a37ef714b1be | cec604f16acc57dfa16ff4ef26af04b6e670ca68 | 1 | 426a60fdc8d850afe096110f4c6d90552ea2cdb8 |
| dsv41_mhc_boundary_decode | ddbf2ccfe3436bd738169f015538ad36aeb79f8f | a742818b912ffa17aab4541505a510da73c8b211 | 17 | 9c51a1a83b3cffadfd27d81690638df2540019cd |
| dsv41_moe_experts_decode | 2625fce410f7a8930d845edb3c2a7a9e9014df0c | 3b62c03cfb5bdfeabe063361c50afd9f6a1afb18 | 9 | 97b6aa9d0fc77f32b4fca929a0109577949c9457 |
| dsv41_mxfp8_gemm_decode | 85d75fc47da693d2f43b2fe9b8b816016621b0a1 | 3222b14248184c8f654fd9b8b3a245c5c0e438cf | 15 | 950c607faf5114e67f31062b795355188d5de11f |
| dsv41_sparse_mla_decode | 2e29cc5e6ad92b3e408f98ddd3072bda09532884 | 1f2e3010554db6065f054b4c79e696a9d1d67bc2 | 7 | 7c59eef27065776c35e14a0da638915865c48df8 |

Note: only the smla base tree equals the round-1 base tree (1f2e3010...); the other four round-2 base trees differ
from round 1 (part 3 table). Whether a kit rebuild at KIT_VERSION 02a3ff5f8 reproduces these exact trees was not
verified in this pack-up [GAP].

## Commit index (patch number -> commit, from each patch's `From` line)
- indexer: 0001 6b6e908 (r2 start) | 0002 e07b5bd | 0003 6a40c05 | 0004 607d64c (final)
- mHC: 0001 3093123 (r2 start) | 0002 bfe88b5 | 0003 cb20e9b | 0004 e5763ef | 0005 2c9e395 | 0006 8ddff47 | 0007 2341a20 |
  0008 84ea1c0 | 0009 2a866e1 | 0010 d661643 | 0011 c790892 | 0012 c921e63 | 0013 cc75c34 | 0014 0b7b7ff |
  0015 e1e5921 (M-best, used in overlay4) | 0016 d472ea3 | 0017 9c51a1a (HEAD, final re-measure)
- MoE: 0001 2c098fa (r2 start) | 0002 ab959ed | 0003 2e9af7b | 0004 a2191e2 | 0005 7bd1e42 | 0006 4f8c95a | 0007 8854e13 |
  0008 8edb015 | 0009 97b6aa9 (HEAD)
- GEMM: 0001 edbc087 (r2 start) | 0002 beb5d72 | 0003 80a1c28 | 0004 702fe56 | 0005 c211cd8 | 0006 a98d5cc | 0007 c178189 |
  0008 2ccd53e | 0009 812f667 | 0010 dada034 | 0011 5931cbf | 0012 2893918 | 0013 4b8bcf3 | 0014 a2e19a0 |
  0015 950c607 (HEAD, used in overlay4)
- smla: 0001 a7c002f (r2 start) | 0002 5f7c73f | 0003 192fcc7 | 0004 50e98d4 | 0005 7b5c3b4 | 0006 c1ecc27 |
  0007 7c59eef (HEAD, used in overlay4)

## Files touched (union over each series)
- indexer: `indexer_decode.py`, `aiter/ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4_rowgroup.py`,
  `sglang/kernels/ops/attention/dsv4/{candidate_blocks_hip,fp4_indexer_hip}.py`
- mHC: `mhc_decode.py`, `sglang/kernels/ops/layernorm/mhc_boundary_hip.py`
- MoE: `moe_decode.py`, `aiter/fused_moe.py`, `aiter/ops/flydsl/kernels/{mixed_moe_gemm_2stage,mixed_moe_gemm_2stage_common,mxfp4_gemm2}.py`
- GEMM: `gemm_decode.py`, `aiter/ops/triton/{_triton_kernels/,}gemm/basic/gemm_afp8wfp8.py`
- smla: `sparse_mla_decode.py`, `aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla.py`,
  `aiter/ops/triton/attention/pa_decode_sparse.py`

## Exact overlay4 sources
`results/t3_r2_ab/overlay4_src/<engine>/` = `git archive <commit>` of the three overlay commits (COMMIT files:
mHC e1e5921, GEMM 950c607, smla 7c59eef), copied from NFS `t3_abc_20261203/r2_ab/overlay4_src` (without `__pycache__`).
