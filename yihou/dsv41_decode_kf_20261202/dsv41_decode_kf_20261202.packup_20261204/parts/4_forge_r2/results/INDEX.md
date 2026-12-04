# results/ index
- final_remeasure_r2.csv: final sealed re-measure of each campaign HEAD (from remeasure_final/FINAL.log).
- all_remeasures_r2.csv: every per-commit sealed re-measure during round 2 (52 rows, from REMEASURE.log).
- remeasure_final/: FINAL.log + per-op json (per-case base/cand us, snr_db, weights, bins).
- nfs_forge_status_consolidated/: NFS status dir copy (STATUS.md 23:42Z, remeasure/ json, per-op anchor.json/phase.txt,
  MoE routing_stats.md, brief_say.log, live/SYNC.log + BASE.txt + remeasure.log, pack's big_files_not_copied.txt).
- ab_table_abr2.md, r2_end.log, exit_stop.log: end-of-round driver outputs.
- t3_r2_ab/: tool3 A/B round 2 (per-run config/result/steps/kfov, overlay4_src, sitecustomize, table).
- r2_profile_redo/: VALID A-vs-C kernel profile (tables + full per-arm dirs incl. rank traces); a_vs_c_families_r2.md derived.
- r2_profile_first_invalid/: first A-vs-C attempt, arm C INVALID (notes N2).
- launch_logs_r2/: local launch_all logs of 2026-12-03 14:48-17:18Z (round-2 stage/setup/launch, indexer relaunch).
