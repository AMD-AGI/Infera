# LARGE_FILES - not copied (> 4 MB, logs > 1 MB, or not part of this part)

| abs path | size | sha256 | why not copied |
|---|---|---|---|
| crusoe:/shared_nfs/yihou/dsv41_decode_kf/kfcap_v3121/idx/ (63 idx.*.pt) | 53 GB (du) | not computed | indexer capture chains (round-1 capture on v3-121); input of r3_node_prep.sh |
| crusoe:/shared_nfs/yihou/dsv41_decode_kf/kfcap_v3121/routing.pt | 391,589 B | 1c6a1330c91cb3df63eda99698416af7abad11490769604c5518e25ca1c4d47d | data, referenced (prev kit / KB PR #20 ship it by sha256) |
| crusoe:/shared_nfs/yihou/dsv41_decode_kf/forge_kit_r3/src/ | 242 MB (du) | not computed | staged hyperloom/aklr/engine sources (launch_all.sh stage step) |
| crusoe:/shared_nfs/yihou/dsv41_decode_kf/round3/aiter_main_826369e9a_topk.tar | 2,785,280 B | 8f6cc01c2bd916ddfa8930f9ded284251462be223dbeca1e2e02a4a6773276e2 | COPIED by the verify pass 16:01Z into `scripts/t3ab_inputs/` (< 4 MB; sha256 equal) - kept here for the record |
| crusoe:/shared_nfs/yihou/dsv41_decode_kf/round2/kit_t3.tgz | 239,816 B | cacdbdea962f3dd10a636f92cac4cb4e991c4b0bff27211d8058efe95a0a1085 | tool3 kit, covered by the previous packup |
| crusoe:/shared_nfs/yihou/dsv41_decode_kf/forge_status_r3/live/<op>/state/engine/forge_experiments/ | mHC 7.4 MB, GEMM 9.7 MB, smla 3.6 MB (du) | n/a | live; the root-0600 files are unreadable as yihou; readable small files copied |
| crusoe:/shared_nfs/yihou/dsv41_decode_kf/forge_status_consolidated/final_r2_20261203/ | 28 MB (du) | n/a | round-2 final pack (BEST_FROM input); covered by the previous packup part 4 |
| /home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/research/round3_refs/r2_forge_results/ | 117 MB (du) | n/a | round-2 Forge results used to write the briefs; not copied by instruction, referenced |
| /home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/forge/kit_r3/local_test/ | 6.5 MB (du) | n/a | local dry-run / CPU-test outputs; excluded by instruction |
