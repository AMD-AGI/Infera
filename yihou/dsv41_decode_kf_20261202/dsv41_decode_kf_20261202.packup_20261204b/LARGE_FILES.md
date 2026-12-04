# LARGE_FILES: not copied (top level)

Rule: files > 4 MB and logs > 1 MB are not copied. Each part lists its own items with abs path, size, sha256 and reason:
- `parts/7_kb_handoffs/LARGE_FILES.md`: the handoff store (21.9 MB), content dirs, and `routing.pt` (391,589 B, sha256 `1c6a1330...4d47d`).
- `parts/8_aklr_submission/LARGE_FILES.md`: AKLR clones (`/var/tmp/yihou/aklr_pr/`, 18 GB), bundle 151243
  (56,141,637 B, sha256 `de7c3ce87fc86b7e07c2443da1fe5175a57157de6e4b5c5ba7e38729e04202f4`), and the v3-136 measured schemas.
- `parts/9_aklr_node_validation/LARGE_FILES.md`: the 7 AKLR bundles (55.5-56.1 MB each, all sha256 listed), plus
  `stages.txt` of nax2 (5,007,758 B) and nax3 (4,818,028 B). The nax3 hash was taken while that file was still being written.
- `parts/10_forge_r3/LARGE_FILES.md`: indexer capture chains (53 GB), `forge_kit_r3/src` (242 MB), the topk tar
  (2,785,280 B, sha256 `8f6cc01c2bd916ddfa8930f9ded284251462be223dbeca1e2e02a4a6773276e2`; copied after all into `scripts/t3ab_inputs/`), the round-2 final pack, and
  `r2_forge_results` (117 MB).
- `parts/11_ops_incidents/LARGE_FILES.md`: the assets backup (2.9 GB), the NFS packup backup (101 MB), the pool events
  log, and the leader transcript.

Top-level items not copied:

| abs path | size | sha256 | why |
|---|---|---|---|
| `/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/dsv41_decode_kf_20261202.packup_20261204/` | ~101 MB full (31 MB slim in git) | per its own files | the previous kit; linked, not duplicated |

Largest file kept in this kit: `parts/9_aklr_node_validation/patches/aklr_local-dsv41-all_c5d8d2ae.vs_main_43c6b8b4.diff`
(1,641,145 B; a diff, not a log, under 4 MB). Since the verify pass (16:01Z) also `parts/10_forge_r3/scripts/t3ab_inputs/aiter_main_826369e9a_topk.tar` (2,785,280 B, a source
tar). No other file is larger than 1 MB; no file is larger than 4 MB (checked 16:05Z).
