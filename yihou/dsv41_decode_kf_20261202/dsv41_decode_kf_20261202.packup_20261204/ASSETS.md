# ASSETS (merged from parts/*/ASSETS.md, 2026-12-04)

## Locations
| key | location | notes |
|---|---|---|
| W | `/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/` | local task workspace on host a16-19; UNTRACKED in git at HEAD 02a3ff5f8 |
| PK | this packup (`W/dsv41_decode_kf_20261202.packup_20261204/`, about 101 MB) | on the SAME disk as W, so a PK copy is NOT an independent copy |
| N | crusoe NFS `/shared_nfs/yihou/dsv41_decode_kf/` | |
| NR | crusoe NFS `/shared_nfs/yihou/dsv41_vllm_pd_20261119/` | |

- **Node-local dirs are gone.** The dirs on v3-200, v3-121, v3-233 and v3-182 were deleted at cleanup. Anything not
  checkpointed before that is lost.
- **Recommended action that covers every "local disk only" row at once:** put PK on an independent medium. Options:
  - stream PK to N (e.g. `tar -C W -cf - dsv41_decode_kf_20261202.packup_20261204 | spur_remote.sh 'tar -C /shared_nfs/yihou/dsv41_decode_kf -xf -'`);
  - commit it on `dev/yihou/dsv41` (`git commit -s`, user's call; mind the 101 MB size).
  This step was not performed here.

## Single-copy and lost assets
| # | asset | lives now | single copy? | why it matters | recommended backup action (not performed) |
|---|---|---|---|---|---|
| S1 | `forge/ab_overlay5q/sitecustomize.py` (the X2 activation fix, md5 0888e31f...) | W + PK (part 6 `scripts/overlay5q/`) | YES, one local disk | without it the overlay does not activate in the D engine (notes T1); X2 cannot be reproduced | copy to N `round2/` + commit |
| S2 | REVIEW_1.md, REVIEW_2.md, HITS_EXPECTED.md (overlay5) | W `forge/ab_overlay5/` + PK part 5 `source_docs/` | YES, one local disk | review record + expected hit counts used by check_hits | sync PK to N / commit |
| S3 | measure docs: HOT_OPS.md, PORTING.md, decode_op_shapes.md, t3_grid_steptime.md, t3_grid_families.md, t2_perop_l4k.md, calib_families.md, calib_top_kernels.md, aiter_shapes_summary.md, ws_baseline/ | W `measure/`, `research/` + PK part 1 | YES, one local disk | op selection, port record (18 port items), shapes, calibrated family shares | sync PK to N / commit |
| S4 | GEMM tables sweep_table.md, vs_before.md, ab_table.md, RESULT.md | W `measure/gemm_tune/` + PK part 2 | YES, one local disk | the evidence for rejecting the GEMM retune | sync PK to N / commit |
| S5 | `dbg_d4_kfov5q.sh` (D-only activation check) | W `e2e_kfov5/` + PK part 6 | YES, one local disk | the activation-proof launcher | copy to N `e2e_kfov5/` |
| S6 | `mission.md`, `PLAN.md`, `coordination/team-polls.md`, `research/`, `prep/` (task log + decisions) | W (copies of mission/PLAN/team-polls/watchdog in PK `spec/`; mission/PLAN also in PK part 3 `spec/`) | YES, one local disk | only record of user decisions and of the D step-bin numbers' provenance | commit W or sync to N |
| S7 | kfcap_v3121/ (MoE routing.pt + 63 indexer chains, 56.45 GB; kfcap.log 1.16 MB) | N only (routing.pt + stats also in PK part 3) | YES, NFS only (idx + log) | the only real-AgentX indexer inputs; recapture costs a node + ~1.5 h | user decides: second NFS-independent store, or accept recapture cost |
| S8 | round-1 `forge_results.tgz` (36,958,124 B, sha256 57d786bd...) | N `forge_status_campaigns/final_20261203/` | YES, NFS only | round-1 Forge configs/events/round notes; node originals deleted | stream to W (outside PK) or another store |
| S9 | round-2 `forge_results.tgz` (27,380,019 B, sha256 f47a1980...) | N `forge_status_consolidated/final_r2_20261203/` | YES, NFS only | only copy of round-2 per-iteration Forge logs and sealed worksets | stream to W or another store |
| S10 | live KEEP state dirs, round 1 (`forge_status_campaigns/live/*/state`, 39.8 MB) and round 2 (`forge_status_consolidated/live/*/state`, 5 dirs, about 42 MB) | N only (small files in PK parts 3, 4) | YES, NFS only (engine/ws snapshots) | campaign state snapshots; overlap with the tgz not verified | stream to W if they are needed beyond the tgz |
| S11 | calibrated traces `node_v3200_final/calib_traces/trace-3132{6..9}.json` (4 x ~76 MB, sha256 in part 1) | N only | YES, NFS only | raw evidence for every calibrated table (HOT_OPS) | stream to W or another store |
| S12 | e2e run large files: v200mp / v200c2 (part 1), k5x182 / k5a182 / k5q182 (part 6): engine logs, router.log, stages.txt, aiperf exports | NR `runs/` only (small files in PK) | YES, NFS only | D logs are the source of the step-bin numbers (decode_steps*.py) | at least the D `server.log` files (~3.6 MB each) into PK-adjacent storage; aiperf exports per user decision |
| S13 | `node/n182_topk_build2.out` (2.8 MB) | N only | YES, NFS only | full log of the topk build that worked | optional copy |
| S15 | client venv `NR/venv-agentx` (agentx-harness 1.0.14), InferenceX harness `NR/stage/inferencex-e2e` (source commit unknown), HF offline cache `NR/hf_home` (dataset cc-traces-weka-062126 @ 23f152f6, tokenizer snapshot 314113f8) | NR only (venv `freeze.txt` + build recipe copied: PK part 6 `results/client_env/`, `scripts/nightly_base/client_selftest.sh`) | YES, NFS only (no second copy known; not checked elsewhere) | every e2e client (environment.md "Client side") | dataset/tokenizer re-downloadable; venv rebuildable from freeze.txt; inferencex-e2e: none |
| S16 | GEM allocator `NR/ws/gem_main_r10` (libhip_gem_alloc.so sha256 6caaba89..., overlay/new/{conn.py,utils.py}) | NR; sources in 12-01 packup `patches/hip_gem_alloc` + `overlays_nightly/g2_gem_main/merged` and PK part 6 `scripts/nightly_base/gem_main_r10_src/` | built .so: YES, NFS only (sources: local disk copies) | allocator of every e2e engine | rebuildable from the .c (BUILD_CMD.txt) |
| S14 | AKLR wheel (15 MB) and `aklr_trace_p0/p1.txt` (~4 MB each) | W `aklr_e2e/` (the wheel probably also on openai `/perf_apps`, not re-checked) | traces: YES, one local disk | 12-02 null-result evidence; AKLR returns for the final submission | copy to N or openai NFS |
| L1 | built topk `module_moe_topk_kfmain.so` | none | LOST (v3-182 cleanup) | needed by X2 / overlay5 topk | rebuild: part 5 REPRODUCE step 4 (with notes T13 fixes) |
| L2 | node-local X2 kit `kit_t3/ab_overlay5q` | none | LOST | reconstructable from S1 + the ab_overlay5 stage on N | - |
| L3 | GEMM sweep raw records `tri_runs/` (v3-200) | none | LOST | only final_rounds + logs survive | rerun the sweep if needed |
| L4 | calibprof fork BUILD dir (v3-200) | none | LOST | sha256 lines in BUILD_OK; source tarball on W + N | rebuild |
| L5 | round-1 exact kit bytes; arm-C `/cache/aiter_main` tree of round 1 | none verified | LOST / GAP | the kit copy is the 15:07Z round-2 version; aiter main 826369e9a is re-clonable | - |
| L6 | runtime.log of the round-2 tool3 A/B runs | none | LOST (not synced by r2_clean) | - | - |

## Assets with two or more independent copies (OK)
| asset | copies |
|---|---|
| ported tool3/tool2/common/capture/presets sources | W `measure/` + N `measure_src/` (md5-identical) + PK part 1 |
| original tools | git 02a3ff5f8 `yihou/inproc_bench_20261125/` |
| tool3 grid, tool2 reports, calib_v200c2 raw tables | W + N (`results_t3`, `results_t2`, `results_calib`) + PK |
| calibprof kit + fork source tarball + wheels | W + N `calib_profiler/` + GitHub |
| tuned GEMM family `tri_w32x32_final/`, shipped `tri_w32x32_orig/`, A/B json, sweep logs/final_rounds, patched kernels.py | N + PK (+ W for some) |
| round-1 patches/bundles, FINAL.log, REMEASURE.log/json | N + W + PK (sha256-equal) |
| round-2 patch series + 6 bundles + README, FINAL.log, 52 re-measure json | N + W + PK (sha256-identical) |
| tool3 A/B/C iteration dirs, round-2 A/B (overlay4), A-vs-C redo + traces | N + PK |
| overlay4, overlay5 code + root_r2 sources + topk build kit | W + N (`round2/ab_overlay5_stage`, `ab_overlay5_topk`; sha256-identical) + PK |
| r5 results (`t3_abc_20261203/v3182_r5`) | N + PK |
| e2e kit scripts (except dbg_d4) | W `e2e_kfov5/` + N `e2e_kfov5/` (md5-identical) + PK |
| dbg activation evidence (probe_find_spec.py, dbg_0536/0541/dbg4_0555, launch logs) | N + PK |
| node tools (decode_steps*.py, ixr*.py) | N `node/` + PK |
| ledger rows | NR `results/ledger.csv` + PK |
| round-2 briefs | W + N `refs/round2_refs` + PK |
| reference clones (aiter main, AKLR, DeepSelect, amd-kernels) | N `refs/`, W `research/`; all re-clonable at the recorded SHAs |
| launch chain (incl. run_point.sh, cru_env.sh), Engram overlay | NR + 12-01 SGLang-PD packup + PK |
| model weights | shared NFS `/shared_nfs/huggingface_models/...` |
| Forge gateway secret file | crusoe NFS home + local `.secrets/` (never copied; see secrets.md) |
