# Patches (both applied only to writable copies inside the tuning containers; the image is untouched)

## tuning_kernels_w32x32.py.txt
- What: appends a `@kernel("GEMM-AFP8WFP8_A32_W32X32")` entry to aiter's sweep tool registry
  (`aiter/ops/triton/utils/_triton/tuning/kernels.py`, aiter 581579ab). Copy of the W1X32 entry with a 32x32 E8M0 weight scale.
- Why: at 581579ab the sweep tool registers W1X32 but not W32X32, which is the family the DSv4.1 decode dense MXFP8 GEMMs use
  (GEMM_TUNE_LIST.v2.md finding 1).
- How: `cat patch >> /w/kernels.py` (copy), mounted over the image path (g0_setup.sh / g0b.sh). Patched result as run:
  `results/nfs_node_v3200_final/kernels.py`.
- Context / validation: written untested in prep; checked on the node by comparing the sweep's re-timed installed tile with the
  verify_configs before-table: wo_b M144 24.58 us (sweep) vs 24.77 us (verify) (RESULT.md "Patch check"). Caveat: the family
  DEFAULT.json has no `packed` sub-config, so `packed` (K_PACK) variants of shipped buckets are not in the sweep space (patch header).

## space_dsv41.py.patch
- What: `SEARCH_SPACE.update({...})` appended to a copy of `tuning/space.py`: BLOCK_M {16,32,64}, BLOCK_N {32,64}, BLOCK_K
  {256,512}, warps {2,4}, stages 2, waves 0, cache {None,.cg}, NUM_KSPLIT {1,3,4,5,8}, FUSED_SPLITK, N_FIRST.
- Why: time budget on one node; full space is ~10^5 tiles/M (tool README per RESULT.md). Patch comment says ~400 candidates/M after
  pruning; RESULT.md says ~480 tiles/M. Not reconciled here.
- How: g2_ctr2.sh builds `/w/space_dsv41.py`, mounted `:ro` over `tuning/space.py` in both tuning containers (g2_ctr2.sh, g3_sweep1.sh).
  Copy as run: `results/nfs_node_v3200_final/space_dsv41.py`.
- Context: result is conditional on this reduced space (no tiles with BLOCK_N >= 128 or BLOCK_M >= 128 were swept, while some
  shipped buckets use them, e.g. 32768x1280 BLOCK 256x128).

## add_exact_m_bounds.py (script, in scripts/prep/)
- Inserts the exact decode Ms into `M_BOUNDS` of the copied family JSONs so the installer writes one bucket per exact M; creates
  a seed file for N=1280,K=5120 (no shipped file). Input `inputs/tune_inputs/triton_w32x32_exact_m.json` (graph Ms only; eager Ms
  not used: no `--with-eager` in g0_setup.sh/g0b.sh).
