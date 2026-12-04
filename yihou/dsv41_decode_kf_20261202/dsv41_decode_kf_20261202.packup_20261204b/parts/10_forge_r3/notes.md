# notes - Forge round 3 (observations only; no diagnosis)

- Start state reproduced: the r3-start commits re-measured at 09:47-09:50Z equal the round-2 finals within noise
  (mHC 9046a06 S 1.782 / M 1.749 vs prev-kit 9c51a1a 1.784 / 1.756; smla c6cbc1b 1.450 / 1.539 vs 1.448 / 1.534;
  GEMM fad269a 1.140 / 1.167 vs 1.145 / 1.166).
- Anchors (sealed gate vs in-model): mHC PASS gate 28.402 dB S 0.8184 / M 0.8768; GEMM PASS 45.0 dB S 0.8981 / M 0.8291;
  smla PASS 25.0 dB S 1.015 / M 1.0187 (`results/nfs_forge_status_r3/*/anchor.json`). GEMM/mHC pass under
  `ANCHOR_RELAX_OPS` (kit.env comment: misses accepted since round 1, kernels identical to in-model).
- Forge search score vs sealed re-measure: mHC Forge 1.113x vs sealed vs-r3-start 1.121 / 1.102; GEMM 1.011x vs 1.020 / 1.010;
  smla 1.016x vs 1.020 / 1.020.
- GEMM campaign: 19 rounds, 3 KEEPs, most REVERTs within +-0.35 % of best; events show 4 relay_blockage_detected +
  supervisor rulings and 2 merge attempts (1 kept). smla: 8 rounds, 3 KEEPs, 1 relay_blockage.
- MoE / indexer: WAIT_DATA since 09:36:03Z (see STATUS.md); `r3_node_prep.log` absent on NFS.
- Briefs: no brief_say.log and no operator_message event in the synced events.jsonl (see STATUS.md).
- `forge_experiments/` files written by the root containers are mode 0600 (best_result.json, run_state.json, experience.jsonl,
  llm_usage.json, optimization_*.md, program.md, <id>.json): not readable over NFS as yihou; readable ones were copied.
- Packup process: the NFS pull wrote a transient file list `/tmp/.yl<pid>` on the spur login node and removed it in the same
  command, and staged the tar stream in `/var/tmp/yihou/r3pull*.b64|.tgz` (local, outside this part, left in place).
