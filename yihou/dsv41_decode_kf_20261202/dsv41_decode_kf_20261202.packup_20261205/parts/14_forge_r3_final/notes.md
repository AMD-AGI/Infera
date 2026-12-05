# notes - Forge round 3 final (what / why / how / context; observations, no diagnosis)

- **Two re-measures per HEAD.** In-run re-measures on GPU 3 (REMEASURE.log) and a final pass on one GPU per op
  (FINAL.log). They differ by up to ~0.007 on the same HEAD (e.g. mHC 3391e7d S 2.0467 vs 2.0432). The table uses FINAL.log.
- **mHC 2x**: 3391e7d is the only HEAD with both bins >= 2x in the final pass; earlier HEADs d16c2b7, 9961502, c486bbc,
  1bbb067 also had both bins >= 2.02x in-run. min case S 1.8713 (FINAL.log): the 2x is a bin mean, not every case.
- **GEMM min case < 1** in bin M (0.9956 final, 0.9945 in-run) at 02f7f9d; noise column 1.38-1.45 for GEMM re-measures.
- **Early FORGE_EXIT**: GEMM exited 19:19:35Z, smla 19:31:05Z, mHC 19:37:53Z (start ~09:37Z, 10 h budget). Whether GEMM /
  smla stopped on budget or on another stop condition is not known from the copied files (forge.log is in the live dir,
  not copied; NFS `forge_status_r3/live/<op>/state/logs/forge.log`).
- **MoE / indexer stopped** by r3_end.sh at 19:56-19:57Z with budget left (they started 16:06/16:08Z after the WAIT_DATA fix).
- **Anchors**: indexer `PASS-UNANCHORED gate 20.0` (STATUS.md); MoE PASS gate 30.0 S 1.0212 / M 1.0465 (anchor.json).
- **Briefs**: posted 16:05-16:13Z, consumed by all five campaigns 16:07-16:39Z (brief_say.log); so mHC/smla/GEMM ran the
  first ~6.5 h without them.
- **Root-owned files**: final pack files are owned by root (container writes) but readable (0644); `forge_results.tgz` holds
  0600 members (orchestration context.json etc.); they were not extracted.
- **Packup process**: the HEAD source tree was streamed as a tar to `/var/tmp/yihou/r3final_src_3548397.tar` (local, yihou dir,
  2.4 MB, left in place) and extracted into this part. Nothing was deleted locally or on NFS.
- **Duplicate**: part 12 `kernels/r3_final_pack/` == `results/final_r3_20261204/` here (diff -rq clean at 11:2xZ 12-05).
