# Cross-cutting notes: traps, incidents, wrong turns (what / why / how / context)

Sources: `spec/mission.md`, `spec/team-polls.md` (copies; originals EXTERNAL `/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/mission.md`, `/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/coordination/team-polls.md`) and the parts' notes.md. Each part's notes.md has the part-local details.
This file collects only what matters beyond one part. "Unknown" means no file shows the cause.

## T1. Overlay never activated in the D engine: `sglang` is a namespace package under cwd /sgl-workspace
- **What:** e2e X1 k5x182 (2026-12-04 04:02-04:48Z) ran with the overlay mounted but not active in the D scheduler ranks.
  - topk `.so` was not in the maps of the rank pids, and there was no kfov dump.
  - Its numbers equal native A within about 1%.
- **Why** (forge2, first-hand, ~05:58Z):
  - The D container cwd is `/sgl-workspace`, so `sys.path[0]=''` and `sglang` resolves to the repo root as a NAMESPACE package
    (loader None).
  - The overlay's top-level `sglang` import hook never fires. Submodules still resolve via the editable finder.
  - tool3 ran from another cwd, so offline A/B was unaffected.
- **How fixed:**
  - `ab_overlay5q/sitecustomize.py` activates on the first `sglang.*` submodule import when `sglang` is a namespace.
  - Proven by dbg4 (06:10Z: all 6 ops hit in every D rank) before X2.
  - Rule: never trust an X e2e number without per-rank hit dumps (part 6 REPRODUCE B3).
- **Context:** the fix file exists on the local disk only (see ASSETS.md). Details: part 6 notes N1.

## T2. SGLang 1.0 spawns rank processes with a stripped environment
- **What:** calibprof e2e v200cp (2026-12-02 16:33Z) wasted about 35 min x 8 GPUs.
  - The D scheduler ranks had no PYTHONPATH and no CALIB_* or ROCP_TOOL_LIBRARIES in `/proc/<pid>/environ`.
  - The PYTHONPATH-based sitecustomize hook therefore never loaded.
  - The trigger dir was also root-owned.
- **How:**
  - Boot hooks from a `.pth` file mounted into site-packages, gated by a file that exists only in the D container.
  - Make the trigger dir world-writable.
  - Add a MANDATORY pre-client gate: every D rank must show its hook log before the client starts.
  - The e2e overlay uses the same `.pth` route (`zz_kfov5.pth`).
- Part 1 notes 7.

## T3. FlyDSL disk cache shared between A and X arms
- **What:** both arms would have read and written one FlyDSL runtime cache, so arm A could pick up overlay-compiled kernels.
  The overlay5 reviewers raised this as D1/F1.
- **How:** overlay runs set `FLYDSL_RUNTIME_CACHE_DIR=/cache/flydsl_kfov5` (`KFOV_FLYDSL_CACHE_DIR`); arm A keeps the default.
  The isolation scan reads `vars(mod)["__file__"]` with realpath on both sides (D2).
- Part 5 notes N3.

## T4. Never replace a running script
- **What (2026-12-03 15:28Z):**
  - The A-vs-C profile script died with "Stale file handle" because its NFS file was re-staged while bash was reading it.
  - GPUs 4-7 sat idle about 24 min.
  - `ctr_role.sh` was also overwritten while running (15:03/15:07Z).
- **How:**
  - Run from a node-local copy.
  - Stage new versions under a new name.
  - Wrap-up stops containers at FORGE_EXIT.
- Part 4 notes N1; user memory "never replace a running script".

## T5. Idle-GPU auto-release and the burn policy
- **What:** the pool auto-releases a held crusoe node after about 20-30 min of low utilisation. Several idle gaps were sighted
  (team-polls 12-02 13:50Z, 17:14Z, 17:52Z, 21:11Z; 12-03 14:57Z; 12-04 02:09-03:09Z).
  - v3-200 job 378285 was released unused after 40 min.
  - A 1800 s burn expiry once left GPUs idle (12-03 15:22Z).
- **Policy (user, 2026-12-02):**
  - Burning is approved on otherwise idle GPUs of held crusoe nodes, but only on the last two GPUs (6,7), because gpu-burn uses CPU.
  - GPU 5 may be burned only if the pool manager says utilisation is insufficient.
  - Set burn durations to cover the whole hold (e.g. 9 h).
  - Queue work back-to-back.
  - Hold the minimum number of nodes, and release as soon as the real work ends (monthly quota, user 12-03).

## T6. `--max-running-requests 32` makes the SWA pool too small (OOM)
- **What (2026-12-03 13:40-13:52Z):** the tool3 A/B/C first pass with MR 32 left a 28,160-token SWA pool, which produced
  "Prefill out of memory". About 10-15 min were lost. A '+' in an arm label also broke the runner.
- **How:** use MR 1024, as in the e2e. Part 3 notes N11.
- **Related:** in part 1 notes 2, tool3's KV-capacity check needed the hybrid-SWA `full_available_size` port fix (PORTING item 15).

## T7. The accept length is simulated
- Baseline D accept 3.51 comes from `SGLANG_SIMULATE_ACC_LEN=3.51` (`s3_pd_lib8.sh:107`), not from a measurement.
- TPOT is therefore proportional to the D step time, and interactivity +50% == step -33%.
- Keep the same env in every A/B. tool3 uses `--accept-length 3.51`; the realized accept was 3.569 in r5 and 3.509-3.510 in the e2e.

## T8. Arms that silently fall back to the image's code
- **What (2026-12-03 15:47Z):** the first A-vs-C profile's arm C ran the image aiter, because the aiter_main copy was not mounted
  and PYTHONPATH fell back. That arm is INVALID.
- **How:**
  - Count the imports per arm. The valid redo had 39 aiter_main imports in C and 0 image aiter imports.
  - Guard every overlay arm with hit/import evidence (T1 is the same class of bug).
- Part 4 notes N2.

## T9. KernelForge practicalities
- **Lanes are full `cp -a` copies.** An engine repo that tracked 53 GB of indexer chain data made `git diff` time out
  (12-03 17:14Z). Keep the data out of git and symlink it (part 4 N3).
- **`hyperloom --gpu N` pins `HIP_VISIBLE_DEVICES=N` for every child process** (part 3 N15).
- **Hung rocprofv3 preflight children recur** (part 4 N5).
- **The Forge prepass can rewrite the campaign driver.** The MoE driver was rewritten to byte-rolled mispaired copies.
  - Campaign scores are untrusted; only sealed independent re-measures count (part 3 N9, part 4 N7).
  - A Forge search score is not a claim.
- **MoE rolled cold copies lost aiter's `is_shuffled` attribute.** Copies >= 1 then ran a different kernel variant, which
  invalidated the 12-03 07:08Z bandwidth table (part 3 N5).
- **Anchors failed for GEMM and mHC** (the workset was faster than tool2 per-op). The leader accepted overrides
  (part 3 N4, part 4 N4).
- **Sync Forge KEEPs to NFS continuously** (user 12-03). Node-local dirs vanish at cleanup; the forge_results.tgz files are the
  only copies of the per-iteration logs.

## T10. Capture hooks
Capture runs 1 and 2 on v3-121 produced no routing.
- Run 1: the hook waited for a fixed row count, and 4 ranks duplicated the indexer chains (967 GB, deleted).
- Run 2: the hook skipped the functools-wrapped aiter `fused_moe`.
- Also: a default `${OPS:-<all 5>}` started campaign containers on the capture node for about 30 s.

Part 3 notes N2-N3.

## T11. Hit counters are Python-call counts
- kfov hit counters count eager and graph-capture calls, never CUDA-graph replays. They prove routing, not frequency.
- The r5 gemm count is 1464 vs 1338 expected; the difference fits OSL 256 vs 32 by arithmetic only.
- Part 5 N4, part 6 N2.

## T12. Leave-one-out is not additive; offline vs serving gap
- The LOO savings at B32 sum to 2.54 ms against a measured total of 1.90 ms.
- The serving step gain (-9.1% / -11.1%) exceeds tool3's (-5.2% to -7.7%). The cause is unknown.
- Do not extrapolate per-op shares to e2e without measurement.

## T13. Topk build script bugs (`build_topk_main.sh`; not fixed in the script)
1. `AITER_JIT_DIR` is set for the whole python call, so `import aiter` tries to JIT-build `module_aiter_core`.
   Workaround: seed the jit dir with the image `.so` files.
2. `nm | grep -q` under pipefail gives a false "no PyInit" exit 6. Workaround: `grep -c`.

Part 5 N1-N2.

## T14. ROCm 10 TheRock wheels and the calibrated profiler
- The wheels refuse a foreign `ROCPROFILER_REGISTER_LIBRARY` (glog FATAL).
- **How:** bind-mount the fork's `librocprofiler-sdk.so` read-only over the wheel SDK in `_rocm_sdk_core/lib` and
  `_rocm_sdk_devel/lib`, and leave the variable unset.
- Part 1 notes 8.

## T15. Agent-team failure modes (process)
- **Stalled agents:** the watchdog agent stalled 3 times on 12-02, and forge was silent for about 75 min. Both were replaced:
  a script monitor took the watchdog's place, and forge2 replaced forge with a 30-min status contract.
- **Hidden permission prompts** probably stalled forge2 (12-02 23:50Z).
- **Teammate status was not verified on the node** (12-02 17:14Z, 17:52Z), so idle GPUs went unnoticed.
- **Same-day handover failure:** n06-33 was released against the handover instruction, and the stop order for n633ab arrived late.
- **Rule used:** first sighting = record only; intervene at the next poll.

## T16. Docker quoting in the D-only debug launch
dbg2 (2026-12-04 ~05:30Z) failed because the `--engram-config` JSON quotes were lost; argv was fixed via `dbg_args.nul`.
Part 6 scripts.

## T17. Scratch files left outside this packup by the pack-up agents
None of these were deleted, per the no-delete rule. The user may remove them by literal name:
- `/tmp/yihou_m1_list.txt`, `/tmp/yihou_m1_local.md5`, `/tmp/yihou_m1_nfs.md5`, `/tmp/yihou_m1_cp_local.md5`,
  `/tmp/yihou_m1_cp_nfs.md5`, `/var/tmp/yihou/m1patchtest.JvZc/` (part 1)
- `/tmp/yihou_p3_idx_list.txt` (part 3). (The empty dir `parts/3_forge_r1/notes_src/` was removed with rmdir on 2026-12-04, fix F14.)
- `/tmp/yihou_p4_nfs.sha` (part 4)
- `/var/tmp/yihou/p456_assets.txt` (top-level assembly; a concatenation of the parts 4-6 ASSETS/LARGE_FILES)
- Earlier, from the overlay5 workflow (mission 12-04 02:50Z): `/tmp/yihou_ov5_test_ov_*.log`, `/tmp/yihou_gd.diff`
