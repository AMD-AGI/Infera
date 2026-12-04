# notes: part 1 "measure" (what / why / how / context)

Sources: mission.md log 2026-12-02, coordination/team-polls.md (copy: `../../spec/team-polls.md`), measure/PORTING.md, measure/HOT_OPS.md, node logs.

1. Accept length is SIMULATED, not measured.
   What: baseline D accept 3.51 comes from `SGLANG_SIMULATE_ACC_LEN=3.51` (match-expected) in s3_pd_lib8.sh:107.
   Why it matters: TPOT is then proportional to D step time; "interactivity +50%" == step -33%. How: keep the same env in every
   A/B; tool3 uses `--accept-length 3.51`, tool2 gets SIM env via EXTRA_ENV (run_t2_grid.sh).

2. tool3 KV-capacity check (t3s2 died 13:19Z, "KV capacity insufficient", profile_decode.py:625).
   Why: on 5d521f0d2a the hybrid-SWA allocator `available_size` = min(full, swa) when SWA is not a per-request ring
   (28160 SWA vs 67584 needed). How: PORTING item 15 (full_available_size, context allocated one request at a time,
   SWA peers freed with free_swa). Context: GPUs 0-3 sat idle ~30 min before the leader noticed (team-polls 13:50Z).

3. tool3 sampling rows (t3s3): sampling_info.temperatures None (dspark_accept_split.py:240) -> PORTING item 16
   (Scheduler._set_sampling_step_state before each forward).

4. Synthetic prefix SWA cursor (t3p_b32_l128k swa.py:696 assert) -> PORTING item 17 (set evicted-seqlen cursor to prefix length).

5. tool2 SWA check blocked CONC >= 64 at ISL 32k (t2m_l32k) -> PORTING 18. At L 32k the MTP real-prefill bootstrap still ran
   out of SWA (t2m2/t2m3 logs), so tool2 numbers are at ISL 4096 (L only moves the indexer).

6. torch-profiler window of e2e v200mp was missed (14:13-14:33Z window passed unprofiled).
   How: auto trigger `scripts/node/auto_dprof.sh`; then v200m2 (torch profiler rerun) was STOPPED by user decision
   (~15:00Z): e2e D profiling must use jiejing's calibrated rocprofiler fork; no low-priority e2e.

7. v200cp calibprof e2e wasted ~35 min x 8 GPUs (16:33Z incident).
   What: SGLang 1.0 spawns D scheduler ranks with a reduced env (no PYTHONPATH / CALIB_* / ROCP_TOOL_LIBRARIES in
   /proc/<rank>/environ), so the PYTHONPATH sitecustomize hook never loaded; also the start_window trigger dir was root-owned.
   How: boot the hook from a `.pth` file mounted into site-packages (`scripts/calibprof/hook_pth/zz_calib_boot.pth` ->
   `calib_boot.py` -> `calib_site.py`), gated by `/tmp/calib/ENABLE` that exists only in the D container; driver creates the
   trigger dir chmod 777; MANDATORY pre-client gate (every D rank has calib-<pid>.log). v200c2 then passed.

8. ROCm 10 TheRock wheels refuse a foreign ROCPROFILER_REGISTER_LIBRARY (glog FATAL registration.cpp:233).
   How: bind-mount the fork's `librocprofiler-sdk.so.1.5.0` read-only over the wheel SDK in `_rocm_sdk_core/lib` and
   `_rocm_sdk_devel/lib`, leave ROCPROFILER_REGISTER_LIBRARY unset (calibprof/node/env.sh, step2_profile_pd.sh EXTRA_VOLS).
   Note: `config/calibprof-dsv41-d-c320.json` still lists ROCPROFILER_REGISTER_LIBRARY/PYTHONPATH; the .pth path with
   `hook_pth/calib_env.json` is what v200c2 used.

9. Branch choice: ae7c95f4 (`diag/rocm72-capture-node-map-v35`) is a superset of 8bc27cb0, the commit the team validated on
   ROCm 10 (STUDY.md 2.1). Mode `window` (no tracing during graph capture). Smoke window+capture PASS, causality 0/170.

10. calib selftest.log shows `AssertionError` at selftest.py:36 (`assert "yihou" in out.parts`) when run from the container
    path `/k/analysis`; the summary gates (summary.json) are separate and passed. Whether selftest was re-run elsewhere is not recorded.

11. tool3 vs e2e kernel variants depend on the graph bucket (B32 bucket vs calib bs 36-38 -> bucket 40): compare at equal
    buckets (HOT_OPS s4). t3p_b32_l128k (34.96 ms) ran while the fork compiled with 48 jobs on the host; t3g (33.33) did not.

12. MoE at small B: tool2 forces balanced routing (all 96 local experts read), tool3 uses model routing on random ids ->
    B8 11.05 vs 7.94 ms. Unresolved in this part.

13. Result JSON label: e2e_v200mp/inferencex_result.json says `hw: mi355x-openai, tp 8, ep 2`; the run was crusoe v3-200 with
    D TP4 EP4 (s3.log, cmd.txt). The label fields come from the harness recipe; do not use them as run facts.

14. Ops discipline lessons recorded in team-polls (12-02): GPU idle gaps between hand-started runs (15:10-15:32, 17:03, 17:45,
    18:20) -> chain runs back-to-back; watchdog agent stalled 3x -> replaced by a script monitor
    (coordination/watch_v3200_*_yihou.sh, not copied here); unverified status reports (17:14Z) -> verify on the node.

15. Not copied on purpose: `measure/gemm_tune/` (step-3 GEMM retune, own part) except what node_v3200_final already contains;
    `measure/calibprof/repo/` (613 MB fork clone, re-clonable at ae7c95f4) and `stage/` tarball + wheels (LARGE_FILES.md).
