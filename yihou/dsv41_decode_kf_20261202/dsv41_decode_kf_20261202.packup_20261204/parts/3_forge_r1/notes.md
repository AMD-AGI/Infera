# Notes: Forge round 1 (what / why / how / context)

Sources: `spec/mission.md.copy_20261204` (log 12-02 .. 12-03), `spec/forge_RESULT.md.full_copy` lines 1-137,
`coordination/team-polls.md` of the task workspace (copy: `../../spec/team-polls.md`), kit `CHECKLIST.md` sec. 6-7. Only what files/logs show.

N1. The kit copy here is not byte-identical to what round 1 ran.
- What: `scripts/kit/` = workspace `forge/kit` at pack time, KIT_VERSION 2026-12-03T15:07:14Z (round-2 staging; adds
  `round2/`, BEST_FROM, REFS_DIR, ANCHOR_RELAX_OPS). Round 1 was staged many times between 05:29Z and 09:30Z (each
  `scripts/kit_local_logs/launch_all_*.log` first line records the kit tar sha256, which changes per stage).
- Why it matters: exact round-1 bytes are not preserved separately; NFS `forge_kit/` was re-staged at 15:07Z for round 2.
- How: round-2 additions are gated by env (empty BEST_FROM = fresh start as in round 1); per-run kit hashes are in each
  tool3 iteration (`kit_hashes.sha256`) but not for the campaign containers. Gap, not reconstructable from files here.

N2. Capture runs 1-2 produced no routing (lost ~35 min + ~20 min).
- What/why: run 1 hook waited for a fixed row count (eager row counts change every step) and duplicated indexer
  chains over the 4 DP ranks (967 GB, deleted 06:36Z on the leader's order); run 2 skipped `aiter.fused_moe.fused_moe`
  because aiter wraps it with functools (`@drop_presort_on_error`). Fixed in `capture/sitecustomize.py`; run 3 used
  trimmed waves 8192:160, 131072:96, 307200:24.
- Context: DSPARK accept 5.97-6.00 on the AgentX text under greedy decoding during capture (near-deterministic
  continuation); routing on such text may differ from serving - not investigated.

N3. Capture-node incident 06:33:58Z: a new `capture_only` role with empty OPS was refilled by `${OPS:-<all 5>}` and
started 5 campaign containers + re-measure on v3-121 for ~30-40 s (anchor stage only). Fix: role sets OPS=" ".
Lesson: `${VAR:-default}` refills an intentionally empty value; use `${VAR-default}` or a sentinel.

N4. GEMM and mHC anchors FAILED and were overridden (leader, 05:50Z; actual 05:43Z).
- What: per-bin geomean workset/in-model ratio GEMM M bin 0.83, mHC 0.82-0.88 vs ANCHOR_TOL 10% (workset faster than
  tool2 per-op). Kernel-level check at bucket 40 vs calibrated e2e medians: mHC equals calib (1.00), wq_b/wo_b within
  5%, wqkv_a/gate_up/down 16-22% faster in the workset (same kernel+tile; cause not measured).
- Evidence: `results/nfs_status/forge_status_campaigns/live_small/<op>/state/ANCHOR_FAIL.overridden_0550`,
  `ANCHOR_OVERRIDE`, anchor json. smla anchor PASS (S 1.017, M 1.020); MoE v4 PASS 1.002/1.008; indexer PASS-UNANCHORED.

N5. Invalid MoE bandwidth table (07:07Z) - rolled cold copies lost aiter's `is_shuffled` attribute, so copies >= 1 ran
another kernel variant. v4 copies keep it; v4 numbers within 3% of the invalid ones. Prefill-leak routing v1 (512-row
calls = prefill chunk tails) kept as `routing_v1_prefillleak.pt`; route_convert drops calls within 120 calls of any
> 960-row call. MoE run dirs v1_prefillleak / v2_guard60 / v3_noattr are kept in the final pack (0 commits each).

N6. Real-routing MoE finding (first-hand, v4): with captured AgentX routing the incumbent touches 5-44 local experts
(uniform 27-96) and reaches 49-61% of 8 TB/s (27% at B1) vs 71-79% uniform. Table in spec/forge_RESULT lines 45-83,
`results/kfcap/routing_stats.md`. This withdrew the earlier "MoE weight-bound, cannot 2x" claim pending re-check.

N7. MoE graph guard = sealed gate 30 dB (leader-approved ~09:50Z).
- Why: stage 2 is an atomic kernel; eager-vs-eager SNR 41-68 dB; the 40 dB guard failed the incumbent's own copy 0.
- How: `op_moe.GUARD_EQUALS_GATE = True` (`scripts/kit/build/ops/op_moe.py`); failed commits requeued.

N8. Indexer perf crashes missed twice (GPU5 idle 07:14-07:55 and 07:56-08:35). Second fix: unordered top-k rows.
Forge ran from 08:40Z; only 9 iterations in round 1.

N9. MoE campaign driver was rewritten by the Forge prepass (CHECKLIST N17: byte-rolled mispaired copies) -> campaign
scores untrusted; only the sealed re-measure (expert-rotated copies) counts. smla stalled ~10:28-11:34 (no iteration);
diagnosis not recorded in the files read.

N10. GEMM steering 08:56Z via forge-say (incumbent bandwidth falls with M: wo_b 3.9 TB/s @M6 -> 1.3 TB/s @M240): 4
iterations, all reverted; GEMM final 1.05/1.09x. Follow-up not done in round 1: activation-quant fusion needs a
workset whose inputs are bf16 activations.

N11. tool3 A/B/C first pass (13:40Z) failed: `--max-running-requests 32` left a 28,160-token SWA pool ("Prefill out of
memory"), and '+' in the arm label was refused. Rerun as abc2 with MR 1024 and '-' labels (`ab_seq.sh`).

N12. Arm B covered less than its name: smla's split plan has no row count above 120, so at B32/B40 B = GEMM + mHC
only (hit counts in `results/t3_abc/ab_table_abc2.md`); smla commit was 84a287a (not the final 711a545); MoE and
indexer have no in-model shim in round 1 (indexer gain needs the low_ratio_backend call chain changed).

N13. Arm C validity: RESULT.md records 71 aiter_main imports for the abc2 C runs; counted at pack time in the copied
runtime.log files: 78-83 lines mention aiter_main, 0 lines mention /sgl-workspace/aiter (4 C runs). In round 2 the same arm silently
fell back to the image aiter when /cache/aiter_main was missing (PYTHONPATH to a missing dir) - check import paths
in `runtime.log` for every C run (`results/t3_abc/iterations_nfs_full/*/runtime.log`).

N14. Workset assumptions not checked (CHECKLIST sec. 7, [I]): sparse MLA top-512 overlap 3/4 + 8192-slot regions;
mHC first-layer stats-only boundary and smla SWA-only layers 0-1 not modelled; GEMM activations warm, weights cold;
indexer reference = engine's own outputs (not independent), timing unanchored.

N15. Hyperloom `--gpu N` pins HIP_VISIBLE_DEVICES=N for every child (code read 04:00Z); the kit passes the physical
card. Possible cause of N10 of the 11-20 task (all campaigns slow together) - not HW-verified.

N16. Anchor runs and the overlay node copy are named differently: local `forge/ab_overlay` (12:32Z) vs node
`/kit/ab_overlay2` (NFS `t3_abc_20261203/ab_overlay2_kit`). The NFS copy is what ran; this part has both. Same sitecustomize.py,
different src commits: local mHC e2964cf / smla 3c7b36c / indexer 268ce51 vs node mHC bd6b9b8 / smla 84a287a (GEMM 264bf67 both). There is no
`forge/ab_overlay2` directory in the workspace. `ab_overlay3` (20:37Z) is round-2 era (mHC K2 API) - included only
because it was listed for this part.

N17. Machine accounting (from mission/polls): v3-121 job 379260 05:33Z -> released ~07:15Z (capture only);
v3-233 job 379261 05:26Z -> cancelled 14:40Z. gpu-burn on GPUs 6-7 for the idle rule.

N18. Empty dir `results/nfs_status/forge_status_capture/remeasure/` is empty at its source too (NFS `forge_status_capture/remeasure/`, copied as is, mtime 2026-12-03 05:36Z); kept on purpose to mirror the NFS layout. Nothing is missing from it.
