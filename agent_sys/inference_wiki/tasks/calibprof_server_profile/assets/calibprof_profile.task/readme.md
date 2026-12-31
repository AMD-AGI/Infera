# calibprof_profile — a per-step kernel table of a live SGLang server from the calibrated rocprofiler fork

## What you are given

- The [calibrated profiler kit](kit/README.md) retains the public ROCm SDK source pin,
  build and smoke bodies, server hook and trace/summary analysis tools.
- Supply a pinned serving harness with launch/health/load/drain/finalize operations in
  `MUSE_HARNESS`. The historical scheduling wrapper, host configuration files and
  shared data locations are site dependencies. Use the adapter boundary in the kit.
- Provide an allocated accelerator set, a configuration of the target TP and DP ranks,
  a unique capture tag and a reserved idle smoke GPU. Confirm that the host runner
  reaches those resources through its authorized scheduler.
- Qualify the physical worker topology before launching. The portable collector
  supports PP=1 with independent DP replicas. Use the
  [live capture topology preflight](kit/live-profiling.md#live-capture-with-the-calibrated-fork)
  for the distinction between physical replicas and attention partitioning.

## Success, stated so it can fail

Proposed bar (the 2026-11-13 run met it): smoke mode `window` verdict PASS (G1-G5); every TP rank of the
server closed a window of >= 20 VERIFY steps; causality violations 0; unattributed + outside-forward share
<= 5% of VERIFY kernel time (RUNPLAN S3); `calib_summary.py` reports `provisional: false`. Reference result:
4 ranks, ~797 ms window, 26,672 dispatches/rank, 0 unattributed, VERIFY bs median 20, GPU span
36.17 ms/step, buckets moe_mxfp4 11.97 / dense 7.20 / attn_full 7.17 / allreduce 4.64 ms/step.

## STEPS

0. Preflight — node granted; `docker ps` shows no foreign container on your GPUs; no other workload containers on the assigned devices; `rocm-smi` VRAM ~0 on 0-3 and on `$SMOKE_GPU`. Accept when: all true.
1. Source (workstation, has GitHub): set `BRANCH=$FORK_BRANCH`, run `kit/prep_source.sh` (blobless clone in
   `kit/repo` first: `git clone --filter=blob:none --no-checkout https://github.com/jiejingzhangamd/rocm-systems repo`).
   Accept when: `stage/rocprof-sdk-src.tar.gz` and `stage/SHA256` exist; `stage.HEAD.txt` records the commit.
2. Stage the kit without `repo/` on the campaign artifact mount and copy the exact serving
   configuration into the run directory. Point `CALIB_TRACE_DIR` to a fresh tag. See the
   [portable harness boundary](kit/README.md). Accept when the kit, source archive and resolved
   configuration are visible in the designated containers.
3. Build: run `kit/node/in_container_build.sh` in the pinned serving image. Poll its build log within the deadline.
   Accept when: `LCP/build/BUILD_OK` holds two sha256 lines and build.log shows the four `json_tool_*`
   symbols. (2026-11-13: ~10 min; libdw-dev was missing and apt-installed in the build container.)
4. Smoke: run `kit/node/in_container_smoke.sh` with one idle visible GPU; set `OUT` to the mounted
   artifact directory. Accept when the captured smoke log says
   `window PASS` (gating) — `capture`, native probes and stock rocprofv3 are informative.
5. Profile: enable the kit hook and window mode in the worker using the
   [live capture procedure](kit/live-profiling.md#live-capture-with-the-calibrated-fork).
   Require each scheduler's startup acknowledgement before replaying the agreed AgentX operating point.
   Start the bounded window on a stable occupancy trigger.
   Drain work before signaling finalization. Capture mode adds graph attribution and
   `kit/analysis/capture_attrib.py`, and is a distinct diagnostic arm.
   Accept when the driver log shows `start_window`, `steps files: >= 4`, `finalized N of N`, and
   `done`. Check every scheduler rank's `calib-<pid>.log` for `window closed reason=steps ... verify=20`.
6. Table (CPU): copy the 4 rank traces + steps files off NFS (or run on the node host), then
   `python3 -I kit/analysis/calib_table.py <trace_dir> --out <dir>/table` and
   `python3 -I kit/analysis/calib_summary.py <dir>/table.json <smoke>/validate-window.json --config <server config>.json --out <dir>/summary.json`;
   `python3 kit/analysis/selftest.py <scratch>` must print `selftest OK`. Accept when: summary gates hold.
7. sha256 every rank trace (`sha256sum trace-*.json`), record sizes; leave traces on NFS (each ~108 MB).

## Traps (each one cost time in the history)

- **Trigger never fires** — at C40 `num_running_reqs` hovers near 20; `running >= 20` for 3 samples may
  not hold. Touch `<trace_dir>/start_window` by hand once running >= 20 (2026-11-13: manual at 23).
- **Missing rank** — a rank that never closed its window simply has no row; the summary compares the row
  count with tensor-parallel-size of the config. Re-run; never publish a partial rank set.
- **`calib_table.py` TypeError on `w1 - w0`** — non-forward processes leave steps files with no window;
  the shipped version skips them. Do not count them as ranks.
- **Many small trace-*.json** — every Python process (compile workers, client helpers) loads the hook; only
  files whose steps file has a closed window are server ranks (4 at TP4).
- **Capture mode crashes at finalize (SIGSEGV in json-tool write_perfetto)** — some window dispatches have no
  kernel symbol because CODE_OBJECT tracing was stopped between capture and the window. The kit's hook pauses
  with `json_tool_pause_until_graph()` (dispatch + HIP API only) and the capture config sets
  `ROCPROFILER_TOOL_DISABLE_PERFETTO=1`; the table counts `missing_symbol_in_window` (must be 0).
- **Lease gate refuses step2** — `server_launch.py` budgets startup 1800 + warmup 900 + score 900 + 300 + 1800 s;
  on a short lease set `CALIB_SB_S` / `CALIB_WB_S` / `CALIB_SCORE_S` (the window needs ~25 min of node time).
- **Graph-capture hang** — keep `CALIB_MODE=window` (nothing traced during capture), 20 steps (50-60-step
  torch-profiler captures hung on 1106), finalize only after drain, strict window and
  `ROCPROFILER_EXPERIMENTAL_EVENT_*` diagnostics OFF (a strict violation is `ROCP_FATAL` = rank abort).
- **Wrong SDK loaded** — `calib-<pid>.log` `sdk_maps` must list only `LCP/build/lib`; `-e LD_LIBRARY_PATH`
  replaces the image value, so the config sets `<sdk>/lib:/opt/rocm/lib` explicitly.
- **Root disk / quota** — container runtime dirs on node disk, not NFS (exit 139 at first GPU alloc);
  `--ulimit core=0` on every container.
- **Not a tool A/B** — the reference torch table was bs 26 on another node; this window is bs ~20. Do not
  read bucket differences as profiler error without matching bs and node.

## What you must write

Into `$AGENT_SYS_OUTPUT_CALIBPROF_SERVER_PROFILE`:

    README.md        ## Purpose / How to run / Result / Environment / Watch out
    items/result/    summary.json (calib_summary.py --config output), table.md, table.json, smoke/ (smoke.log,
                     validate-*.json, sidecar-*.json), steps/ (steps-<pid>.json + calib-<pid>.log of the
                     server ranks), driver.log, traces.sha256 (+ NFS path of the traces)
    items/env/       environment.md (node, job, image digest, ROCm, fork branch + commit, BUILD_OK sha256s,
                     build.log), no secret values
    items/kit/       the kit as run (scripts, hook, config, analysis)
    items/command    executable bash script that reproduces items/result from scratch (steps 1-7)

## What is checked

- check_calibprof_server_profile: items result/env/kit/command present; `command` +x and parses; the evidence
  files exist (table.json/.md, smoke/validate-window.json, steps/steps-*.json, traces.sha256, driver.log);
  `result/summary.json` gates as below; README >= 15 lines; no placeholders; no secret values.
- check_calibprof_evidence: table.json identifies a distinct measured process for each TP × DP worker of the
  config named in summary.config (copy that config into items/kit/config/). Per-process table and summary
  identities match the closed-window steps files and trace SHA-256 entries. Counts and durations are
  checked against the recorded in-window events. All configured TP labels must be represented if recorded.
  The smoke window must pass. Each process must record at least CALIB_STEPS VERIFY steps, carry at most 5%
  unattributed and outside-forward time relative to VERIFY kernel time, and have zero causality violations
  and missing kernel symbols. The summary must agree with the evidence and report `provisional: false`.

## Do not

- Delete anything outside the task-owned artifact directory. Honor the site-specific deletion guard and resolve the absolute target before cleanup.
- Touch containers, GPUs or files of other users/sessions; GPUs 0-3 belong to the server, the smoke GPU must
  be idle.
- Use this run for a throughput score (the profiler is loaded; overhead is not measured).
- Put secret values in the handoff (record scheduler, registry and code-host credential names only).
