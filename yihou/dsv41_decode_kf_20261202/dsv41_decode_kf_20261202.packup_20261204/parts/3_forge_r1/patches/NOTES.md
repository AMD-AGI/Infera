# patches/: round-1 Forge output (what / why / how / context)

- What: `patches/<engine>/*.patch` = `git format-patch base..HEAD` of each Forge engine checkout (one commit per KEEP;
  commit subjects "iter-N: lane L of a fan-out round"); `patches/<engine>/LOG.txt` = commit list; `bundles/<engine>.bundle`
  = git bundle base..HEAD; `README.final_pack.md` = base commit + base TREE per engine; `big_files_not_copied.txt` =
  node files ctr_pack.sh did not copy (node-local, deleted at node cleanup 14:34Z).
- Why: these are the round-1 kernel changes (editable aiter / sglang sources inside each engine: e.g. mHC
  `sglang/kernels/ops/layernorm/mhc_boundary_hip.py`, smla `aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla.py`,
  GEMM `aiter/ops/triton/_triton_kernels/gemm/basic/gemm_afp8wfp8.py`; see `scripts/overlays/ab_overlay/src/*/EDITABLE_SOURCES.json`).
- How to apply: rebuild the engine base with the kit (`make_ws.py build` + `node/prep_engine.sh`, data from NFS
  kfcap_v3121); check `git rev-parse HEAD^{tree}` == base tree; `git am patches/<engine>/*.patch`. Bundles need the
  exact base commit SHA. MoE dirs `.v1_prefillleak_0655`, `.v2_guard60_0705`, `.v3_noattr_0712` are aborted runs (0
  commits) kept for provenance (notes N5).
- Context: verdicts per HEAD in `results/remeasure_final/FINAL.log`. Round 2 started from these patches (BEST_FROM =
  NFS `forge_status_campaigns/final_20261203`). Not upstreamed; not integrated into serving in round 1.
- Integrity: sha256 of every file here equals the NFS copy (`large_manifest/local_patches_sha256.txt` vs
  `nfs_final_pack_patches_sha256.txt`, checked 2026-12-04).
